import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
from prototron.tensor_parallel.nn import ColumnParallelLinear

@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize("hidden_size", [64])
@pytest.mark.parametrize("vocab_size", [128])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize('bias', [True, False])
@pytest.mark.parametrize('gather_output', [True, False])
@pytest.mark.parametrize('sequence_parallel', [True, False])
def test_column_linear(
    dist_env,
    mesh,
    batch_size, 
    seq_len, 
    hidden_size, 
    vocab_size, 
    dtype,
    bias,
    gather_output,
    sequence_parallel
):
    rank = mesh.get_rank()
    world_size = mesh.get_world_size()
    device = torch.device(f"cuda:{rank}")
    
    if vocab_size % world_size != 0:
        pytest.skip("Vocab size not divisible by TP size")
        
# 顶级程序员的容忍度设置表
    if dtype == torch.bfloat16:
        rtol, atol = 2e-2, 2e-2  
    elif dtype == torch.float32:
        rtol, atol = 1e-3, 1e-3  
    elif dtype == torch.float64:
        rtol, atol = 1e-7, 1e-7
        
    torch.manual_seed(1234) 
    ref_model = nn.Linear(hidden_size, vocab_size, bias=bias, dtype=dtype).to(device)
    tp_model = ColumnParallelLinear(
        hidden_size,
        vocab_size,
        mesh,
        bias=bias,
        gather_output=gather_output,
        sequence_parallel=sequence_parallel
    ).to(device).to(dtype)
    
    output_per_partition = vocab_size // world_size
    start_index = rank * output_per_partition
    end_index = start_index + output_per_partition
    
    seqlen_per_partition = seq_len // world_size
    start_seq_index = rank * seqlen_per_partition
    end_seq_index = start_seq_index + seqlen_per_partition
    
    with torch.no_grad():
        tp_model.weight.data.copy_(
            ref_model.weight.data[start_index:end_index, :]
        )

        if bias:
            tp_model.bias.data.copy_(
                ref_model.bias.data[start_index:end_index]
            )

    torch.manual_seed(999)
    input_cpu = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype)
    input_tensor = input_cpu.to(device)
    input_tensor.requires_grad = True

    ref_input = input_cpu.to(device)
    ref_input.requires_grad = True
    
    if sequence_parallel:
        tp_output = tp_model(input_tensor[:, start_seq_index: end_seq_index, ...])
    else:
        tp_output = tp_model(input_tensor)
    
    ref_output = ref_model(ref_input)
    
    if gather_output:
        torch.testing.assert_close(
            tp_output, 
            ref_output, 
            rtol=rtol, atol=atol, 
            msg="Forward pass mismatch with gather_output=True"
        )
    else:
        ref_output_slice = ref_output[..., start_index:end_index]
        torch.testing.assert_close(
            tp_output, 
            ref_output_slice, 
            rtol=rtol, atol=atol, 
            msg="Forward pass mismatch with gather_output=False (Sliced Check)"
        )
    
    loss = 0.0
    ref_loss = 0.0
    if gather_output:
        loss = tp_output.mean()
        loss.backward()
        
        ref_loss = ref_output.mean()
        ref_loss.backward()
        
    else:
        loss = tp_output.mean()
        loss.backward()

        ref_output_slice = ref_output[..., start_index:end_index]
        ref_loss = ref_output_slice.mean()
        ref_loss.backward()
        
        dist.all_reduce(ref_input.grad, op=dist.ReduceOp.SUM)
        
    torch.testing.assert_close(
        loss,
        ref_loss,
        rtol=rtol, atol=atol,
        msg='loss mismatch'
    )
    
    
    
    if sequence_parallel:
        torch.testing.assert_close(
            input_tensor.grad[:, start_seq_index: end_seq_index, ...], 
            ref_input.grad[:, start_seq_index: end_seq_index, ...], 
            rtol=rtol, atol=atol, 
            msg="Input gradient mismatch"
        )
    else:
        torch.testing.assert_close(
            input_tensor.grad, 
            ref_input.grad, 
            rtol=rtol, atol=atol, 
            msg="Input gradient mismatch"
        )
    
    ref_weight_grad_slice = ref_model.weight.grad[start_index:end_index, :]
    torch.testing.assert_close(
        tp_model.weight.grad, 
        ref_weight_grad_slice, 
        rtol=rtol, atol=atol, 
        msg="Weight gradient mismatch"
    )
    
    if bias:
        ref_bias_grad_slice = ref_model.bias.grad[start_index:end_index]
        torch.testing.assert_close(
            tp_model.bias.grad, 
            ref_bias_grad_slice, 
            rtol=rtol, atol=atol,
            msg="Bias gradient mismatch"
        )
    
    