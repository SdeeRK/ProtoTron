import os
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
import random

from prototron.core.mesh import ProtoMesh
from prototron.layers.nn import SwiGLU

# =============================================================================
# 1. Reference MLP (单卡基准)
# =============================================================================
class ReferenceMLP(nn.Module):
    def __init__(self, hidden_size, ffn_hidden_size):
        super().__init__()
        # Llama 风格: Gate 和 Up 是独立的 Linear，或者合并成一个
        # 这里为了模拟方便，我们定义两个独立的，方便权重赋值
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

# =============================================================================
# 2. 测试逻辑
# =============================================================================
def run_test_mlp(rank, world_size, config):
    # --- 环境 ---
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(config['port'])
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    torch.cuda.set_device(rank)
    
    mesh = ProtoMesh(tensor_parallel_size=world_size, device_type='cuda')
    torch.manual_seed(42 + rank)

    # --- 参数 ---
    B, S, H = 2, 16, 64
    FFN_H = 4 * H # 256
    SP = config['sp']

    # --- 模型 ---
    # 1. Test Model
    test_model = SwiGLU(
        hidden_size=H,
        ffn_hidden_size=FFN_H,
        mesh=mesh,
        bias=False,
        sequence_parallel=SP
    ).cuda()

    # 2. Ref Model
    torch.manual_seed(42)
    ref_model = ReferenceMLP(H, FFN_H).cuda()

    # --- 🔥 关键: 权重同步 (Weight Surgery) ---
    # 这是最容易晕的地方。我们要构造出 [Gate_local, Up_local] 的结构。
    with torch.no_grad():
        # A. Gate + Up Proj (Column Parallel)
        # Test 模型里的 gate_up_proj 形状是 [2*FFN_H/TP, H]
        # 我们需要把 Ref 的 Gate 和 Up 权重分别切分，然后拼起来
        
        # 1. 获取 Ref 完整权重
        w_gate = ref_model.gate_proj.weight # [FFN_H, H]
        w_up = ref_model.up_proj.weight     # [FFN_H, H]
        
        # 2. 按 TP 切分 (Row-wise split for Output Dim)
        chunk_size = FFN_H // world_size
        start = rank * chunk_size
        end = start + chunk_size
        
        w_gate_local = w_gate[start:end, :] # [FFN_H/TP, H]
        w_up_local = w_up[start:end, :]     # [FFN_H/TP, H]
        
        # 3. 拼接: Test 模型期望的是 cat([Gate_local, Up_local], dim=0)
        # 这样 forward 里的 chunk(2) 才能正确分出 gate 和 up
        w_fused_local = torch.cat([w_gate_local, w_up_local], dim=0)
        
        test_model.gate_up_proj.weight.data.copy_(w_fused_local)
        
        # B. Down Proj (Row Parallel)
        # Ref: [H, FFN_H] (Out, In)
        # RowLinear 切分的是 Input Dim (dim 1)
        w_down = ref_model.down_proj.weight # [H, FFN_H]
        w_down_local = w_down[:, start:end] # [H, FFN_H/TP]
        
        test_model.down_proj.weight.data.copy_(w_down_local)

    # --- 输入 ---
    torch.manual_seed(100)
    x_full = torch.randn(B, S, H).cuda().requires_grad_(True)
    
    if SP:
        # SP: Input is [B, S/TP, H]
        s_chunk = S // world_size
        x_test = x_full[:, rank*s_chunk : (rank+1)*s_chunk, :].clone().detach().requires_grad_(True)
    else:
        # TP: Input is [B, S, H]
        x_test = x_full.clone().detach().requires_grad_(True)

    # --- Forward ---
    ref_out = ref_model(x_full)
    test_out_part = test_model(x_test)

    # Gather Result
    if SP:
        gather_list = [torch.empty_like(test_out_part) for _ in range(world_size)]
        dist.all_gather(gather_list, test_out_part)
        test_out = torch.cat(gather_list, dim=1)
    else:
        test_out = test_out_part

    fwd_err = (test_out - ref_out).abs().max()
    print(f"Rank {rank} | Fwd Error: {fwd_err.item()}")
    assert fwd_err < 1e-4, f"Fwd mismatch: {fwd_err}"

    # --- Backward ---
    ref_out.sum().backward()
    test_out_part.sum().backward()

    if SP:
        ref_grad = x_full.grad[:, rank*s_chunk : (rank+1)*s_chunk, :]
        grad_err = (x_test.grad - ref_grad).abs().max()
    else:
        grad_err = (x_test.grad - x_full.grad).abs().max()

    print(f"Rank {rank} | Grad Error: {grad_err.item()}")
    assert grad_err < 1e-4, f"Grad mismatch: {grad_err}"
    
    dist.destroy_process_group()

@pytest.mark.parametrize("config", [
    {"world_size": 2, "sp": False},
    {"world_size": 2, "sp": True},
])
def test_mlp(config):
    world_size = config['world_size']
    if torch.cuda.device_count() < world_size:
        pytest.skip()
    config['port'] = 20000 + random.randint(0, 1000)
    mp.spawn(run_test_mlp, args=(world_size, config), nprocs=world_size, join=True)