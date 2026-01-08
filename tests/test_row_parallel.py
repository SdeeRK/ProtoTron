import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import pytest

# 引入你的模块 (假设你的项目路径设置正确)
from prototron.layers.nn import RowParallelLinear
from prototron.layers.mappings import reduce_scatter_to_sequence_parallel_region
# 为了测试脚本能直接跑，这里假设你已经把 RowParallelLinear 定义在某个地方
# 这里直接引用你刚才写的 Class 或者 import 进来

# --- 1. Mock Mesh (模拟器) ---
class MockMesh:
    def __init__(self, rank, world_size):
        self.rank = rank
        self.world_size = world_size
        self.tp_size = world_size

    def get_tp_group(self):
        # 返回全局 group 作为 TP group
        return dist.group.WORLD

    def get_local_rank(self, dim):
        return self.rank

# --- 2. 核心测试逻辑 (在每个 GPU 进程里跑) ---
def run_test_row_parallel(rank, world_size, sequence_parallel):
    # A. 环境初始化
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    # 设定随机种子，保证生成的数据一致，方便对比
    torch.manual_seed(42)
    
    # B. 参数设定
    batch_size = 4
    seq_len = 8
    hidden_size = 16 # 输入维度
    out_features = 32 # 输出维度
    
    # C. 创建 "标准答案" (Vanilla PyTorch Linear)
    # 单卡基准模型：输入 [B, S, H], 输出 [B, S, Out]
    ref_model = nn.Linear(hidden_size, out_features, bias=True).cuda()
    
    # D. 创建 "你的模型" (RowParallelLinear)
    mesh = MockMesh(rank, world_size)
    # RowParallel 接收的是已经切分过的输入 [B, S, H/TP]
    # 如果 SP=True，它的输出会被切分 [B, S/TP, Out]
    test_model = RowParallelLinear(
        in_features=hidden_size,
        out_features=out_features,
        mesh=mesh,
        bias=True,
        input_is_parallel=True,  # RowLinear 通常接在 ColLinear 后，输入是切好的
        sequence_parallel=sequence_parallel,
        init_method=None
    ).cuda()

    # --- E. 权重同步 (这是最关键的一步！) ---
    # 我们必须强行把 ref_model 的权重塞给 test_model，才能对比
    # RowParallel 切分的是 输入维度 (dim 1)
    # Ref Weight Shape: [Out, In]
    # Test Weight Shape: [Out, In/TP]
    
    with torch.no_grad():
        # 1. 计算切分范围
        input_size_per_partition = hidden_size // world_size
        start_index = rank * input_size_per_partition
        end_index = (rank + 1) * input_size_per_partition
        
        # 2. 拷贝权重 (注意切分 dim=1)
        test_model.weight.data.copy_(
            ref_model.weight.data[:, start_index:end_index]
        )
        
        # 3. 拷贝 Bias (RowParallel Bias 是完整的，大家都有)
        test_model.bias.data.copy_(ref_model.bias.data)

    # --- F. 输入数据准备 ---
    # 生成一个完整的输入 [B, S, H]
    x_input = torch.randn(batch_size, seq_len, hidden_size, device='cuda', requires_grad=True)
    
    # 构建 RowParallel 需要的局部输入
    # 输入必须切分 Dim 2 (Hidden)
    # Shape: [B, S, H/TP]
    x_parallel = x_input.detach().clone()
    # 提取属于当前 Rank 的那一部分特征
    x_parallel = x_parallel[:, :, start_index:end_index].contiguous()
    x_parallel.requires_grad = True

    # --- G. Forward 对比 ---
    
    # 1. 跑标准模型
    ref_output = ref_model(x_input)
    
    # 2. 跑你的模型
    test_output = test_model(x_parallel)
    
    # 3. 验证 Forward 结果
    # 如果 SP=True，输出是 [B, S/TP, Out]，我们需要 Gather 起来才能对比
    if sequence_parallel:
        # 这里的 Gather 逻辑需要和你 mappings 里的 ReduceScatter 互逆
        # 为了测试简单，我们用 torch 原生 gather
        # 假设你的 mappings 处理好了 B-First，这里的 output 是 [B, S/TP, Out]
        # 我们按照 dim 1 (Seq) gather
        test_output = test_output.contiguous()
        gathered_output = [torch.empty_like(test_output) for _ in range(world_size)]
        dist.all_gather(gathered_output, test_output)
        # 此时 gathered_output 是 List[[B, S/TP, Out]...]
        # 需要按照 Sequence 维拼接
        test_output_full = torch.cat(gathered_output, dim=1)
    else:
        # 如果 SP=False，输出本来就是完整的 [B, S, Out] (ReduceFromTensorParallel)
        test_output_full = test_output

    # 断言 Forward 误差 < 1e-5
    error = torch.max(torch.abs(ref_output - test_output_full))
    print(f"Rank {rank} | Forward Max Error: {error.item()}")
    assert error < 1e-5, f"Forward pass mismatched! Error: {error}"

    # --- H. Backward 对比 ---
    
    # 1. 定义 Loss (简单的 sum 或 mean)
    # 为了保证梯度传播一致，我们在同样的 Loss 上反向传播
    ref_loss = ref_output.sum()
    test_loss = test_output.sum() # SP 模式下，局部 mean 等于全局 mean (如果长度整除)
    
    ref_loss.backward()
    test_loss.backward()
    
    # 2. 验证 Weight Gradient
    # test_model.weight.grad 应该是 ref_model.weight.grad 的切片
    ref_weight_grad_part = ref_model.weight.grad[:, start_index:end_index]
    weight_grad_error = torch.max(torch.abs(test_model.weight.grad - ref_weight_grad_part))
    print(f"Rank {rank} | Weight Grad Error: {weight_grad_error.item()}")
    assert weight_grad_error < 1e-5, f"Weight gradient mismatched!"

    # 3. 验证 Bias Gradient (这是你最担心的 SP 问题)
    # test_model.bias.grad 应该是完整的，且与 ref 完全一致
    bias_grad_error = torch.max(torch.abs(test_model.bias.grad - ref_model.bias.grad))
    print(f"Rank {rank} | Bias Grad Error: {bias_grad_error.item()}")
    assert bias_grad_error < 1e-5, f"Bias gradient mismatched! Check your hook!"

    # 4. 验证 Input Gradient
    # test Input 的梯度应该是 ref Input 梯度的切片
    ref_input_grad_part = x_input.grad[:, :, start_index:end_index]
    input_grad_error = torch.max(torch.abs(x_parallel.grad - ref_input_grad_part))
    print(f"Rank {rank} | Input Grad Error: {input_grad_error.item()}")
    assert input_grad_error < 1e-5, f"Input gradient mismatched!"

    dist.destroy_process_group()

# --- 3. Pytest 入口 ---
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_row_parallel_linear(sequence_parallel):
    world_size = 2 # 使用 2 张卡测试 (或者 2 个进程)
    if torch.cuda.device_count() < world_size:
        pytest.skip("Not enough GPUs for test")
    
    mp.spawn(
        run_test_row_parallel,
        args=(world_size, sequence_parallel),
        nprocs=world_size,
        join=True
    )

if __name__ == "__main__":
    # 手动运行调试
    test_row_parallel_linear(True)