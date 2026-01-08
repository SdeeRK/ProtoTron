import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from einops import rearrange
import os

# 假设你的代码封装在这个函数里
from prototron.layers.cross_entropy import vocab_parallel_cross_entropy
# ------------------------------------------------------------------------

def run_dist_test(rank, world_size, port):
    # 1. 初始化分布式环境
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    # 创建 TP 通信组 (这里用全局组做测试)
    tp_group = dist.new_group(list(range(world_size)))
    
    # 参数设置
    B, S = 2, 128
    V = 1024 # 总词表大小
    H = 64
    
    # 2. 构造 Ground Truth 数据 (在 Rank 0 生成，然后广播，确保大家数据一致)
    if rank == 0:
        logits_full = torch.randn(B, S, V, device='cuda', dtype=torch.float32)
        target = torch.randint(0, V, (B, S), device='cuda')
    else:
        logits_full = torch.empty(B, S, V, device='cuda', dtype=torch.float32)
        target = torch.empty(B, S, device='cuda', dtype=torch.long)
        
    dist.broadcast(logits_full, src=0)
    dist.broadcast(target, src=0)
    
    # 开启梯度记录
    logits_full.requires_grad = True

    # -------------------------------------------------------
    # 3. 计算 Reference (标准 PyTorch)
    # -------------------------------------------------------
    # PyTorch CrossEntropyLoss 需要 [B, V, S] 或 [N, V]
    # 我们展平计算最稳: [B*S, V] vs [B*S]
    loss_fn_ref = nn.CrossEntropyLoss(reduction='mean')
    loss_ref = loss_fn_ref(
        rearrange(logits_full, 'b s v -> (b s) v'), 
        rearrange(target, 'b s -> (b s)')
    )
    
    # 反向传播算 ref 梯度
    loss_ref.backward()
    grad_ref = logits_full.grad.clone()
    
    # -------------------------------------------------------
    # 4. 计算 Your Implementation (分布式切分)
    # -------------------------------------------------------
    # A. 手动切分 Logits (模拟 ColumnLinear 的输出)
    chunk_size = V // world_size
    start_idx = rank * chunk_size
    end_idx = start_idx + chunk_size
    
    # 提取属于当前卡的 logits 片段
    # 注意：必须 detach 出来创建一个新的叶子节点，否则梯度会混在一起
    logits_local = logits_full.detach()[:, :, start_idx:end_idx].clone()
    logits_local.requires_grad = True
    
    # B. 运行你的 Loss 函数
    # 注意：target 是全局的 [B, S]，不需要切分，你的函数内部会处理 mask
    loss_tp = vocab_parallel_cross_entropy(logits_local, target, tp_group)
    
    # C. 聚合 Loss (因为你的 forward 返回的是每个 token 的 loss 矩阵的 sum/mean 还是什么？)
    # 你的代码最后是: loss = torch.log(sum_exp) - predicted_logits
    # 这时候 loss 是 [B, S] 形状的 Tensor
    # 我们通常需要对其求 mean 来做反向传播
    loss_tp_scalar = loss_tp.mean()
    
    # D. 反向传播
    loss_tp_scalar.backward()
    grad_tp = logits_local.grad
    
    # -------------------------------------------------------
    # 5. 验证对比 (Assert)
    # -------------------------------------------------------
    
    # A. 验证 Forward Loss 值
    # 误差容忍度：float32 下 1e-4 是合理的
    loss_diff = abs(loss_ref.item() - loss_tp_scalar.item())
    print(f"[Rank {rank}] Loss Diff: {loss_diff:.6f}")
    assert loss_diff < 1e-4, f"Loss mismatch! Ref: {loss_ref.item()}, TP: {loss_tp_scalar.item()}"
    
    # B. 验证 Backward Gradient
    # 取出 Reference 梯度中对应当前卡的那部分
    grad_ref_part = grad_ref[:, :, start_idx:end_idx]
    
    # 计算梯度最大误差
    grad_diff = (grad_tp - grad_ref_part).abs().max().item()
    print(f"[Rank {rank}] Max Grad Diff: {grad_diff:.6f}")
    
    # 梯度误差通常会比 Loss 误差大一点点，因为涉及 exp 的累积
    assert grad_diff < 1e-3, f"Gradient mismatch! Max Diff: {grad_diff}"
    
    dist.destroy_process_group()
    print(f"[Rank {rank}] ✅ Test Passed!")

@pytest.mark.parametrize("world_size", [2])
def test_vocab_parallel_loss(world_size):
    """
    使用 Pytest 启动多进程测试
    """
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Need {world_size} GPUs")
        
    port = 29500
    mp.spawn(run_dist_test, args=(world_size, port), nprocs=world_size, join=True)

if __name__ == "__main__":
    # 也可以直接运行脚本 python test_vocab_parallel_loss.py
    test_vocab_parallel_loss(2)