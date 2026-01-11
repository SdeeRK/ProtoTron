import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
from prototron.tensor_parallel.nn import RowParallelLinear
from prototron.tensor_parallel.mappings import gather_from_sequence_parallel_region

@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize("hidden_size", [128])
@pytest.mark.parametrize("out_features", [64])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
@pytest.mark.parametrize('bias', [True, False])
@pytest.mark.parametrize('input_is_parallel', [True])
@pytest.mark.parametrize('sequence_parallel', [True, False])
def test_row_linear(
    dist_env,
    mesh,
    batch_size, 
    seq_len, 
    hidden_size, 
    out_features, 
    dtype,
    bias,
    input_is_parallel,
    sequence_parallel
):
    rank = mesh.get_rank()
    world_size = mesh.get_world_size()
    device = torch.device(f"cuda:{rank}")
    
    if hidden_size % world_size != 0:
        pytest.skip("Hidden size must be divisible by TP size")
    if sequence_parallel and seq_len % world_size != 0:
        pytest.skip("Seq len must be divisible by TP size for SP")
    
    if dtype == torch.bfloat16:
        rtol, atol = 5e-2, 5e-2
    else:
        rtol, atol = 1e-7, 1e-7

    torch.manual_seed(1234)
    ref_model = nn.Linear(hidden_size, out_features, bias=bias, dtype=dtype).to(device)
    
    tp_model = RowParallelLinear(
        hidden_size, out_features, mesh,
        bias=bias, 
        input_is_parallel=input_is_parallel,
        sequence_parallel=sequence_parallel
    ).to(device).to(dtype)
    

    input_per_partition = hidden_size // world_size
    hidden_start = rank * input_per_partition
    hidden_end = hidden_start + input_per_partition
    
    seq_per_partition = seq_len // world_size
    seq_start = rank * seq_per_partition
    seq_end = seq_start + seq_per_partition

    with torch.no_grad():
        tp_model.weight.data.copy_(ref_model.weight.data[:, hidden_start:hidden_end])
        if bias:
            tp_model.bias.data.copy_(ref_model.bias.data)

    torch.manual_seed(999)
    input_cpu = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype)
    ref_input = input_cpu.to(device)
    ref_input.requires_grad = True
    
    if input_is_parallel:
        tp_input = input_cpu[..., hidden_start:hidden_end].to(device)
    else:
        tp_input = input_cpu.to(device)
    tp_input.requires_grad = True

    tp_output = tp_model(tp_input)
    ref_output = ref_model(ref_input)
    
    if sequence_parallel:
        torch.testing.assert_close(
            tp_output, 
            ref_output[:, seq_start:seq_end, :],
            rtol=rtol, atol=atol, 
            msg="Forward Output mismatch (SP=True)"
        )
    else:
        torch.testing.assert_close(
            tp_output, 
            ref_output, 
            rtol=rtol, atol=atol, 
            msg="Forward Output mismatch (SP=False)"
        )

    loss = tp_output.sum()
    ref_loss = ref_output.sum()
    
    loss.backward()
    ref_loss.backward()
    
    if input_is_parallel:
        ref_grad_slice = ref_input.grad[..., hidden_start:hidden_end]
    else:
        ref_grad_slice = ref_input.grad
    
    torch.testing.assert_close(
        tp_input.grad,
        ref_grad_slice,
        rtol=rtol, atol=atol,
        msg=f"Input Grad mismatch (SP={sequence_parallel})"
    )
    
    ref_weight_grad_slice = ref_model.weight.grad[:, hidden_start:hidden_end]
    
    print(f"{tp_model.weight.grad=}, {ref_weight_grad_slice=}")
    torch.testing.assert_close(
        tp_model.weight.grad,
        ref_weight_grad_slice,
        rtol=rtol, atol=atol,
        msg=f"Weight Grad mismatch (SP={sequence_parallel})"
    )
    
    if bias:
        torch.testing.assert_close(
            tp_model.bias.grad,
            ref_model.bias.grad,
            rtol=rtol, atol=atol,
            msg="Bias Grad mismatch"
        )