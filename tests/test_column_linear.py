import os
import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import random
from datetime import timedelta # 引入超时控制

from prototron.core.mesh import ProtoMesh
from prototron.layers.nn import ColumnParallelLinear

def run_test_column_linear(rank, world_size, sequence_parallel):
    # --- 0. 端口与环境设置 ---
    os.environ['MASTER_ADDR'] = 'localhost'
    
    # 扩大端口范围，大大降低碰撞概率
    # if rank == 0:
    port = 20000
    os.environ['MASTER_PORT'] = str(port)
    
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    torch.cuda.set_device(rank)
    
    # ⚠️ 核心修改：把整个测试逻辑包在 try...finally 里
    try:
        # --- 1. 初始化 (带超时，防止死锁卡死) ---
        # 这里的 Mesh 初始化内部调用 dist.init，我们无法直接传 timeout，
        # 但通常 NCCL 默认超时够用。如果是手动 init，建议加上 timeout=timedelta(seconds=10)
        mesh = ProtoMesh(tensor_parallel_size=world_size, device_type='cuda')
        
        torch.manual_seed(42 + rank) 

        # --- 2. 参数设置 ---
        B, S, H_in, H_out = 2, 8, 16, 32
        
        # --- 3. 模型构建 ---
        test_model = ColumnParallelLinear(
            in_features=H_in,
            out_features=H_out,
            mesh=mesh,
            sequence_parallel=sequence_parallel,
            gather_output=False 
        ).cuda()
        
        torch.manual_seed(42)
        ref_model = nn.Linear(H_in, H_out).cuda()
        
        # --- 4. 权重同步 ---
        with torch.no_grad():
            out_per_part = H_out // world_size
            start = rank * out_per_part
            end = start + out_per_part
            
            test_model.weight.data.copy_(ref_model.weight.data[start:end, :])
            test_model.bias.data.copy_(ref_model.bias.data[start:end])

        # --- 5. 输入准备 ---
        torch.manual_seed(123)
        input_full = torch.randn(B, S, H_in).cuda()
        input_full.requires_grad = True
        
        if sequence_parallel:
            s_per_rank = S // world_size
            s_start = rank * s_per_rank
            s_end = s_start + s_per_rank
            input_test = input_full[:, s_start:s_end, :].clone().detach()
        else:
            input_test = input_full.clone().detach()
            
        input_test.requires_grad = True

        # --- 6. Forward 测试 ---
        ref_output = ref_model(input_full) 
        test_output_parallel = test_model(input_test)
        
        # Gather 结果进行对比
        gather_list = [torch.empty_like(test_output_parallel) for _ in range(world_size)]
        dist.all_gather(gather_list, test_output_parallel)
        test_output_full = torch.cat(gather_list, dim=-1)
        
        fwd_err = (test_output_full - ref_output).abs().max()
        print(f"Rank {rank} | Forward Error: {fwd_err.item()}")
        assert fwd_err < 1e-4, f"Forward Mismatch: {fwd_err}"

        # --- 7. Backward 测试 ---
        (ref_output.sum()).backward()
        (test_output_parallel.sum()).backward()
        
        # 验证权重梯度
        ref_weight_grad_slice = ref_model.weight.grad[start:end, :]
        w_grad_err = (test_model.weight.grad - ref_weight_grad_slice).abs().max()
        print(f"Rank {rank} | Weight Grad Error: {w_grad_err.item()}")
        assert w_grad_err < 1e-4, "Weight Gradient Mismatch"

        # 验证输入梯度
        if sequence_parallel:
            ref_input_grad_slice = input_full.grad[:, s_start:s_end, :]
            in_grad_err = (input_test.grad - ref_input_grad_slice).abs().max()
        else:
            in_grad_err = (input_test.grad - input_full.grad).abs().max()

        print(f"Rank {rank} | Input Grad Error: {in_grad_err.item()}")
        assert in_grad_err < 1e-4, "Input Gradient Mismatch"

    except Exception as e:
        # 捕获任何报错，打印日志，然后抛出让外层知道
        print(f"Rank {rank} FAILED with error: {e}")
        raise e
        
    finally:
        # 🔥 救命稻草：无论 Assert 成功还是失败，都会执行这里
        # 强制清理 NCCL 进程组
        if dist.is_initialized():
            print(f"Rank {rank} destroying process group...")
            dist.destroy_process_group()
            # 这一步对于清理显存至关重要
            torch.cuda.empty_cache() 

# --- Pytest 入口 ---
@pytest.mark.parametrize("config", [
    {"world_size": 1, "sp": False},
    {"world_size": 2, "sp": False},
    {"world_size": 2, "sp": True}, 
])
def test_column_linear(config):
    world_size = config["world_size"]
    sp = config["sp"]
    
    if torch.cuda.device_count() < world_size:
        pytest.skip("Not enough GPUs")
        
    mp.spawn(
        run_test_column_linear,
        args=(world_size, sp),
        nprocs=world_size,
        join=True
    )