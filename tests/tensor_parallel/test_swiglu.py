import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from prototron.tensor_parallel.nn import ParallelSwiGLU

# 假设你有 gather/reduce helper


# 1. 定义一个标准的 Reference SwiGLU (单机版)
class RefSwiGLU(nn.Module):
    def __init__(self, hidden_size, ffn_hidden_size, bias=False):
        super().__init__()
        # 这里的输出维度是 2 * ffn_hidden
        self.gate_up_proj = nn.Linear(hidden_size, ffn_hidden_size * 2, bias=bias)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=bias)

    def forward(self, x):
        # 标准 SwiGLU 逻辑
        gate_up = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        intermediate = F.silu(gate) * up
        output = self.down_proj(intermediate)
        return output


@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize("hidden_size", [64])
@pytest.mark.parametrize("ffn_hidden_size", [128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])  # 建议先跑 fp64
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("sequence_parallel", [True, False])
def test_swiglu(
    dist_env,
    mesh,
    batch_size,
    seq_len,
    hidden_size,
    ffn_hidden_size,
    dtype,
    bias,
    sequence_parallel,
):
    rank = mesh.get_rank()
    world_size = mesh.get_world_size()
    device = torch.device(f"cuda:{rank}")

    # 校验
    if ffn_hidden_size % world_size != 0:
        pytest.skip("FFN Hidden size must be divisible by TP size")
    if sequence_parallel and seq_len % world_size != 0:
        pytest.skip("Seq len must be divisible by TP size for SP")

    # 精度宽容度
    if dtype == torch.bfloat16:
        rtol, atol = 5e-2, 5e-2
    else:
        rtol, atol = 1e-7, 1e-7

    # ==========================================
    # 1. 初始化模型
    # ==========================================
    torch.manual_seed(1234)
    ref_model = RefSwiGLU(hidden_size, ffn_hidden_size, bias=bias).to(device).to(dtype)

    tp_model = (
        ParallelSwiGLU(
            hidden_size,
            ffn_hidden_size,
            mesh,
            bias=bias,
            sequence_parallel=sequence_parallel,
        )
        .to(device)
        .to(dtype)
    )

    # ==========================================
    # 2. 权重同步 (The Hardest Part!)
    # ==========================================
    with torch.no_grad():
        # --- 同步 Gate_Up Proj ---
        # Ref Weight Shape: [2 * FFN, Hidden]
        # 逻辑上是 [Gate (FFN) | Up (FFN)] 在 dim 0 上的堆叠

        # 1. 先把 Ref 权重拆成 Gate 和 Up
        ref_gate_up_w = ref_model.gate_up_proj.weight.data  # [2*FFN, H]
        ref_w_gate, ref_w_up = ref_gate_up_w.chunk(2, dim=0)  # [FFN, H], [FFN, H]

        # 2. 计算当前 Rank 负责的切片范围
        ffn_per_rank = ffn_hidden_size // world_size
        start = rank * ffn_per_rank
        end = start + ffn_per_rank

        # 3. 取出 Gate 的局部切片 和 Up 的局部切片
        w_gate_local = ref_w_gate[start:end, :]
        w_up_local = ref_w_up[start:end, :]

        # 4. [关键] 重新拼起来赋值给 TP 模型
        # TP 模型期望: [Gate_Local | Up_Local] -> shape [2 * FFN/N, H]
        # 这样它的 .chunk(2) 才能正确切开 Gate 和 Up
        tp_model.gate_up_proj.weight.data.copy_(
            torch.cat([w_gate_local, w_up_local], dim=0)
        )

        if bias:
            ref_bias = ref_model.gate_up_proj.bias.data  # [2*FFN]
            b_gate, b_up = ref_bias.chunk(2, dim=0)
            b_gate_local = b_gate[start:end]
            b_up_local = b_up[start:end]
            tp_model.gate_up_proj.bias.data.copy_(
                torch.cat([b_gate_local, b_up_local], dim=0)
            )

        # --- 同步 Down Proj ---
        # Ref Weight Shape: [Hidden, FFN]
        # RowParallel 切分的是 Input Dim (dim 1) -> 对应 FFN 维度
        tp_model.down_proj.weight.data.copy_(
            ref_model.down_proj.weight.data[:, start:end]
        )
        if bias:
            # RowLinear 的 bias 是完整的 (Output Dim 没有切)
            tp_model.down_proj.bias.data.copy_(ref_model.down_proj.bias.data)

    # ==========================================
    # 3. 构造输入
    # ==========================================
    torch.manual_seed(999)
    input_full = torch.randn(
        batch_size, seq_len, hidden_size, dtype=dtype, device=device
    )
    ref_input = input_full.clone().requires_grad_(True)

    if sequence_parallel:
        # SP 模式下，SwiGLU 接收的是 LayerNorm 出来的结果
        # LayerNorm 在 SP 下通常是输出切分后的序列 [S/N, B, H]
        # 所以我们要切分 Input 喂给 TP 模型
        seq_per_rank = seq_len // world_size
        seq_start = rank * seq_per_rank
        seq_end = seq_start + seq_per_rank

        # 注意：这里假设 dim 1 是 seq_len
        tp_input = (
            input_full[:, seq_start:seq_end, :].detach().clone().requires_grad_(True)
        )
    else:
        # SP=False，输入是完整的 (Replicated)
        tp_input = input_full.clone().requires_grad_(True)

    # ==========================================
    # 4. Forward Check
    # ==========================================
    tp_output = tp_model(tp_input)
    ref_output = ref_model(ref_input)

    if sequence_parallel:
        # SwiGLU 里的 DownProj (RowLinear) 在 SP 下输出是切分的 [S/N, B, H]
        # Ref 输出是 [B, S, H]
        # 还是切 Ref 来对比
        ref_out_slice = ref_output[:, seq_start:seq_end, :]

        torch.testing.assert_close(
            tp_output,
            ref_out_slice,
            rtol=rtol,
            atol=atol,
            msg="Forward Output Mismatch",
        )
    else:
        torch.testing.assert_close(
            tp_output, ref_output, rtol=rtol, atol=atol, msg="Forward Output Mismatch"
        )

    # ==========================================
    # 5. Backward Check
    # ==========================================
    # 分布式 Loss 只要对 Local Sum 即可 (见上一个问题的结论)
    tp_output.sum().backward()
    ref_output.sum().backward()

    # 检查 Input Grad
    if sequence_parallel:
        ref_grad_slice = ref_input.grad[:, seq_start:seq_end, :]
        torch.testing.assert_close(
            tp_input.grad,
            ref_grad_slice,
            rtol=rtol,
            atol=atol,
            msg="Input Grad Mismatch",
        )
    else:
        torch.testing.assert_close(
            tp_input.grad,
            ref_input.grad,
            rtol=rtol,
            atol=atol,
            msg="Input Grad Mismatch",
        )

    # 检查 Weight Grad (Gate_Up)
    # 这也需要拼接 Ref 的梯度来对比
    # 把 Ref 的梯度按照我们切分权重的方式切开拼好，看是不是和 TP 算出来的一样
    with torch.no_grad():
        ref_dw = ref_model.gate_up_proj.weight.grad
        ref_dw_gate, ref_dw_up = ref_dw.chunk(2, dim=0)
        ref_dw_local = torch.cat([ref_dw_gate[start:end], ref_dw_up[start:end]], dim=0)

        torch.testing.assert_close(
            tp_model.gate_up_proj.weight.grad,
            ref_dw_local,
            rtol=rtol,
            atol=atol,
            msg="Gate_Up Weight Grad Mismatch",
        )
