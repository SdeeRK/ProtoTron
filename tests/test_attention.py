import os
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
import random
from einops import rearrange

# 导入你的核心模块
from prototron.core.mesh import ProtoMesh
from prototron.layers.nn import ParallelAttention, repeat_kv
from prototron.layers.rotary import RotaryEmbedding, apply_rotary_pos_emb

# =============================================================================
# 1. Reference Model (基准参考模型)
#    这是一个普通的单卡实现，用于验证分布式版本的正确性。
#    逻辑必须与 ParallelAttention 完全一致。
# =============================================================================
class ReferenceAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.n_rep = num_heads // num_kv_heads
        
        # 1. QKV (标准 Linear)
        total_dim = (num_heads + 2 * num_kv_heads) * self.head_dim
        self.qkv_linear = nn.Linear(hidden_size, total_dim, bias=False)
        
        # 2. Output (标准 Linear)
        self.proj_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # 3. RoPE (复用同样的实现)
        self.rotary_emb = RotaryEmbedding(dim=self.head_dim)

    def forward(self, x, is_causal=False):
        # x: [B, S, H]
        qkv = self.qkv_linear(x)
        
        # Split Q, K, V
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
        
        # Reshape: [B, S, H*D] -> [B, H, S, D]
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_kv_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_kv_heads)
        
        # RoPE
        seq_len = q.shape[2]
        cos, sin = self.rotary_emb(q, seq_len=seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # GQA Repeat
        if self.n_rep > 1:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            
        # Attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        
        # Reshape Back: [B, H, S, D] -> [B, S, H*D]
        out = rearrange(out, "b h s d -> b s (h d)")
        
        return self.proj_linear(out)

# =============================================================================
# 2. 分布式测试主逻辑
# =============================================================================
def run_test_attention(rank, world_size, config):
    # --- A. 环境初始化 ---
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(config['port'])
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    torch.cuda.set_device(rank)
    
    try:
        # Mesh 初始化 (含 dist.init_process_group)
        mesh = ProtoMesh(tensor_parallel_size=world_size, device_type='cuda')
        torch.manual_seed(42 + rank)

        # --- B. 参数配置 ---
        B, S, H = 2, 16, 128
        Heads = 8
        KV_Heads = config['kv_heads']
        SP = config['sp']
        
        # --- C. 模型实例化 ---
        # 1. Test Model (分布式)
        test_model = ParallelAttention(
            hidden_size=H,
            num_attention_heads=Heads,
            mesh=mesh,
            num_kv_heads=KV_Heads,
            sequence_parallel=SP,
            use_flash_attn=True # 测试时用 SDPA 做精确对比
        ).cuda()
        
        # 2. Ref Model (单卡基准)
        # 仅在 Rank 0 创建即可，但为了方便同步权重，每张卡都创建一个副本也没事
        torch.manual_seed(42) 
        ref_model = ReferenceAttention(H, Heads, KV_Heads).cuda()
        
        # --- D. 权重同步 (Weight Surgery) ---
        with torch.no_grad():
            # 1. QKV 权重同步 (这是最关键的修正！！！)
            # Ref 权重形状: [Total_Dim, Hidden]
            # 我们先按 Q, K, V 的维度把它拆开
            ref_qkv_weight = ref_model.qkv_linear.weight  # [Total, H]
            
            # 计算 Ref 模型中 Q, K, V 各自的总维度
            q_total_dim = Heads * (H // Heads)
            k_total_dim = KV_Heads * (H // Heads)
            v_total_dim = KV_Heads * (H // Heads)
            
            # 1.1 拆分 Ref 权重为 Q_all, K_all, V_all
            q_weight, k_weight, v_weight = torch.split(
                ref_qkv_weight, 
                [q_total_dim, k_total_dim, v_total_dim], 
                dim=0
            )
            
            # 1.2 对每个部分进行 TP 切分 (Chunk)
            # 例如 Q_all -> [Q_rank0, Q_rank1]
            q_weight_local = q_weight.chunk(world_size, dim=0)[rank]
            k_weight_local = k_weight.chunk(world_size, dim=0)[rank]
            v_weight_local = v_weight.chunk(world_size, dim=0)[rank]
            
            # 1.3 拼接成 Rank 期望的 [Q_local, K_local, V_local] 格式
            target_weight = torch.cat(
                [q_weight_local, k_weight_local, v_weight_local], 
                dim=0
            )
            
            # 1.4 赋值
            test_model.query_key_value.weight.data.copy_(target_weight)
            
            # ----------------------------------------------------
            
            # 2. Output 权重同步 (这个比较简单，线性切分就行)
            # Ref: [H, H] -> Split dim 1 (Input Dim)
            # RowLinear 内部是转置存储的，所以形状是对得上的
            h_chunk = H // world_size
            h_start = rank * h_chunk
            h_end = h_start + h_chunk
            
            test_model.project.weight.data.copy_(
                ref_model.proj_linear.weight.data[:, h_start:h_end]
            )

        # --- E. 输入数据准备 ---
        torch.manual_seed(100)
        x_full = torch.randn(B, S, H).cuda()
        x_full.requires_grad = True
        
        # 根据 SP 配置切分输入
        if SP:
            # SP 模式: 输入是 [B, S/TP, H]
            s_chunk = S // world_size
            s_start = rank * s_chunk
            s_end = s_start + s_chunk
            x_test = x_full[:, s_start:s_end, :].clone().detach()
        else:
            # TP 模式: 输入是 [B, S, H] (复制一份)
            x_test = x_full.clone().detach()
            
        x_test.requires_grad = True

        # --- F. Forward 测试 ---
        # 1. Ref Forward
        ref_out = ref_model(x_full)
        
        # 2. Test Forward
        test_out_part = test_model(x_test)
        
        # 3. 结果聚合 (如果是 SP，输出是切分的，需要 Gather)
        if SP:
            # [B, S/TP, H] -> Gather -> [B, S, H]
            gather_list = [torch.empty_like(test_out_part) for _ in range(world_size)]
            dist.all_gather(gather_list, test_out_part)
            # 沿着 Sequence 维度拼接
            test_out = torch.cat(gather_list, dim=1)
        else:
            test_out = test_out_part
            
        # 4. 误差对比
        fwd_err = (test_out - ref_out).abs().max()
        print(f"Rank {rank} | Forward Error: {fwd_err.item()}")
        assert fwd_err < 1e-4, f"Forward Mismatch: {fwd_err}"

        # --- G. Backward 测试 ---
        # 构造 Loss (Sum)
        (ref_out.sum()).backward()
        (test_out_part.sum()).backward()
        
        # 验证输入梯度
        if SP:
            # Ref 的梯度也要切片对比
            ref_grad_part = x_full.grad[:, s_start:s_end, :]
            grad_err = (x_test.grad - ref_grad_part).abs().max()
        else:
            grad_err = (x_test.grad - x_full.grad).abs().max()
            
        print(f"Rank {rank} | Input Grad Error: {grad_err.item()}")
        assert grad_err < 1e-4, f"Gradient Mismatch: {grad_err}"

    except Exception as e:
        print(f"Rank {rank} FAILED with error: {e}")
        raise e
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

# =============================================================================
# 3. Pytest 入口
# =============================================================================
@pytest.mark.parametrize("config", [
    # Case 1: MHA (32 heads), TP=2, SP=False
    {"world_size": 2, "kv_heads": 8, "sp": False}, 
    # Case 2: GQA (32 heads, 8 kv), TP=2, SP=False
    {"world_size": 2, "kv_heads": 2, "sp": False},
    # Case 3: MHA + Sequence Parallel
    {"world_size": 2, "kv_heads": 8, "sp": True},
    # Case 4: GQA + Sequence Parallel (最复杂情况)
    {"world_size": 2, "kv_heads": 2, "sp": True},
])
def test_parallel_attention(config):
    world_size = config["world_size"]
    if torch.cuda.device_count() < world_size:
        pytest.skip("Not enough GPUs")
        
    # 随机端口防止冲突
    config['port'] = 20000 + random.randint(0, 1000)
    
    mp.spawn(
        run_test_attention,
        args=(world_size, config),
        nprocs=world_size,
        join=True
    )