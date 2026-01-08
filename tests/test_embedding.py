import os
import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp

# 假设你的项目结构是这样的，根据实际情况调整 import
from prototron.core.mesh import ProtoMesh
from prototron.layers.nn import VocabParallelEmbedding

def run_test_embedding(rank, world_size, sequence_parallel):
    # --- 1. 环境初始化 ---
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356' # 换个端口避免冲突
    
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    torch.cuda.set_device(rank)
    
    # ProtoMesh 内部会调用 dist.init_process_group
    # 我们创建一个 TP=world_size 的 Mesh
    mesh = ProtoMesh(
        tensor_parallel_size=world_size,
        device_type='cuda'
    )
    
    torch.cuda.set_device(rank)
    torch.manual_seed(42 + rank) # 让不同卡有不同随机性，但这里我们需要数据一致，下面会处理

    # --- 2. 参数设置 ---
    batch_size = 4
    seq_len = 8
    vocab_size = 32 # 必须能被 TP=2 整除
    hidden_size = 16
    
    # --- 3. 准备模型 ---
    
    # A. 你的 VocabParallel 模型
    test_model = VocabParallelEmbedding(
        num_embeddings=vocab_size,
        embedding_dim=hidden_size,
        mesh=mesh,
        sequence_parallel=sequence_parallel
    ).cuda()
    
    # B. PyTorch 原生基准模型 (Reference)
    # 为了对比，必须保证基准模型在每张卡上是完全一样的
    torch.manual_seed(42) # 强制种子一致
    ref_model = nn.Embedding(vocab_size, hidden_size).cuda()
    
    # --- 4. 权重同步 (手术级操作) ---
    # VocabParallel 是按 vocab 维度切分的 (Row Split)
    # Rank 0 负责 [0, 16), Rank 1 负责 [16, 32)
    with torch.no_grad():
        vocab_per_rank = vocab_size // world_size
        start_idx = rank * vocab_per_rank
        end_idx = start_idx + vocab_per_rank
        
        # 把 Ref 模型的对应切片 复制给 Test 模型
        test_model.weight.data.copy_(
            ref_model.weight.data[start_idx:end_idx]
        )

    # --- 5. 准备输入 ---
    # 生成随机输入 ID
    torch.manual_seed(123)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len)).cuda()
    
    # 注意: Embedding 的输入不需要切分！大家看到的输入是一样的 (SP 也是拿到一样的输入)
    # 只有输出才会被切分
    
    # --- 6. Forward 测试 ---
    
    # A. 跑基准
    ref_output = ref_model(input_ids) # [B, S, H]
    
    # B. 跑你的模型
    # 记得: VocabEmbedding 的输入是完整的 [B, S]
    test_output = test_model(input_ids)
    
    # C. 验证结果
    if sequence_parallel:
        # SP 模式下，输出是 [B, S/TP, H] (Batch First)
        # 我们需要 Gather 起来对比
        # 注意: 这里的 Gather 逻辑是 "Concat Dim 1" (Sequence)
        
        # 1. 强制连续 (Test Output 可能是 View)
        test_output = test_output.contiguous()
        
        # 2. 收集所有卡的结果
        gather_list = [torch.empty_like(test_output) for _ in range(world_size)]
        dist.all_gather(gather_list, test_output)
        
        # 3. 拼接: PyTorch all_gather 是堆叠 list，我们需要在 dim 1 拼接
        # 此时 gather_list[0] 是 [B, S/TP, H]
        test_output_full = torch.cat(gather_list, dim=1) 
        
    else:
        # TP 模式下，输出已经是 All-Reduce 后的完整结果 [B, S, H]
        test_output_full = test_output

    # 误差对比
    fwd_error = torch.max(torch.abs(ref_output - test_output_full))
    print(f"Rank {rank} | Forward Error: {fwd_error.item()}")
    assert fwd_error < 1e-5, "Forward mismatched!"

    # --- 7. Backward 测试 ---
    
    # 使用 Sum Loss 避免缩放问题
    ref_loss = ref_output.sum()
    test_loss = test_output.sum() # SP 模式下局部 sum 等于全局 sum
    
    ref_loss.backward()
    test_loss.backward()
    
    # 验证梯度
    # Test 模型的梯度应该是 Ref 模型梯度的对应切片
    ref_grad_slice = ref_model.weight.grad[start_idx:end_idx]
    grad_error = torch.max(torch.abs(test_model.weight.grad - ref_grad_slice))
    
    print(f"Rank {rank} | Grad Error: {grad_error.item()}")
    assert grad_error < 1e-5, "Gradient mismatched!"
    
    dist.destroy_process_group()

# --- Pytest 入口 ---
@pytest.mark.parametrize("test_config", [
    {"world_size": 1, "sp": False}, # Case 1: 单卡基准
    {"world_size": 1, "sp": True},  # Case 2: 单卡 + SP (你的核心问题，测 bypass 逻辑)
    {"world_size": 2, "sp": False}, # Case 3: 多卡 TP
    {"world_size": 2, "sp": True},  # Case 4: 多卡 TP + SP
])
def test_vocab_embedding(test_config):
    world_size = test_config["world_size"]
    sequence_parallel = test_config["sp"]
    
    # 检查显卡够不够
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Skipping test with world_size={world_size} due to lack of GPUs")
        
    mp.spawn(
        run_test_embedding,
        args=(world_size, sequence_parallel),
        nprocs=world_size, # 启动对应数量的进程
        join=True
    )
    
if __name__ == "__main__":
    # 调试用
    test_vocab_embedding(True)