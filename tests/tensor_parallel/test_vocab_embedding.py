import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
from prototron.tensor_parallel.nn import VocabParallelEmbedding
# 假设你有 gather helper
from prototron.tensor_parallel.mappings import gather_from_sequence_parallel_region

@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize("num_embeddings", [1024])
@pytest.mark.parametrize("embedding_dim", [64])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
@pytest.mark.parametrize('sequence_parallel', [True, False])
def test_vocab_embedding(
    dist_env,
    mesh,
    batch_size, 
    seq_len, 
    num_embeddings, 
    embedding_dim, 
    dtype,
    sequence_parallel
):
    rank = mesh.get_rank()
    world_size = mesh.get_world_size()
    device = torch.device(f"cuda:{rank}")
    
    # 校验
    if num_embeddings % world_size != 0:
        pytest.skip("Vocab size must be divisible by TP size")
    if sequence_parallel and seq_len % world_size != 0:
        # 如果 SP 切的是 Seq 维，Seq 必须能被整除
        # 如果 SP 切的是 Batch 维 (看你 reduce_scatter 实现)，Batch 必须能被整除
        # 这里暂且假设它切的是 dim 0
        pass

    # 精度宽容度
    if dtype == torch.bfloat16:
        rtol, atol = 5e-2, 5e-2
    else:
        rtol, atol = 1e-7, 1e-7

    # ==========================================
    # 1. 初始化模型
    # ==========================================
    torch.manual_seed(1234)
    # 标准 Embedding
    ref_model = nn.Embedding(num_embeddings, embedding_dim).to(device).to(dtype)
    
    # TP Embedding
    tp_model = VocabParallelEmbedding(
        num_embeddings, 
        embedding_dim, 
        mesh, 
        sequence_parallel=sequence_parallel
    ).to(device).to(dtype)
    
    # ==========================================
    # 2. 权重同步 (Weight Sync)
    # ==========================================
    # VocabParallel 切分的是 dim 0 (Vocab Size)
    vocab_per_rank = num_embeddings // world_size
    start_idx = rank * vocab_per_rank
    end_idx = start_idx + vocab_per_rank
    
    with torch.no_grad():
        # TP 只拿属于自己那一段 vocab 的权重
        tp_model.weight.data.copy_(ref_model.weight.data[start_idx:end_idx, :])

    # ==========================================
    # 3. 构造输入 (Input Setup)
    # ==========================================
    torch.manual_seed(999)
    # 生成 [0, num_embeddings) 的随机整数
    input_data = torch.randint(0, num_embeddings, (batch_size, seq_len)).to(device)
    
    # Embedding 的输入通常不需要 requires_grad (它是 int 索引)
    # 但我们需要 requires_grad=False 的输入去跑 Forward
    
    # ==========================================
    # 4. Forward Check
    # ==========================================
    tp_output = tp_model(input_data)
    ref_output = ref_model(input_data)
    
    if sequence_parallel:
        # [关键路径]
        # SP 模式下，TP 输出经过 Reduce-Scatter，维度变小了
        # 你的 reduce_scatter_to_sequence_parallel_region 如果切的是 dim 0
        # 那么我们需要 Gather dim 0 回来对比
        
        # 假设你的 gather helper 能处理反向操作 (All-Gather)
        # 注意：这里需要根据你的 reduce_scatter 具体实现来定 group
        tp_output_gathered = gather_from_sequence_parallel_region(
            tp_output, mesh.get_tp_group()
        )
        
        # 还有一个坑：reduce_scatter 可能会把 Tensor 变成 [S, B, H] 或者 [B, S, H]
        # 假设 gather 完形状恢复成了 ref_output 的形状
        # 如果维度还是对不上，可能需要 view/transpose
        
        # 简单判定：不管中间形状咋变，元素总数和数值应该对得上
        # 严格判定：对比 gather 后的结果
        
        # 尝试对比（假设 Gather 完美还原了形状）
        torch.testing.assert_close(
            tp_output_gathered, 
            ref_output, 
            rtol=rtol, atol=atol, 
            msg="Forward Output Mismatch (SP=True)"
        )
    else:
        # SP=False (All-Reduce 模式)，输出应该是完整的
        torch.testing.assert_close(
            tp_output, 
            ref_output, 
            rtol=rtol, atol=atol, 
            msg="Forward Output Mismatch (SP=False)"
        )

    # ==========================================
    # 5. Backward Check
    # ==========================================
    # 同样的逻辑：分布式 Loss = Local Loss Sum
    loss = tp_output.sum()
    ref_loss = ref_output.sum()
    
    loss.backward()
    ref_loss.backward()
    
    # 检查 Weight Grad
    # TP 的 weight.grad 是 Ref weight.grad 的一个切片 (Dim 0)
    ref_grad_slice = ref_model.weight.grad[start_idx:end_idx, :]
    
    # 注意：Embedding 的梯度是稀疏的，如果某个 rank 的 vocab 没被用到，梯度全 0
    # 但 assert_close 会处理这种情况
    
    torch.testing.assert_close(
        tp_model.weight.grad,
        ref_grad_slice,
        rtol=rtol, atol=atol,
        msg=f"Weight Grad Mismatch (SP={sequence_parallel})"
    )