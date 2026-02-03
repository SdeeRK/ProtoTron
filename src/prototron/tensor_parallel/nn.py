from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from ..core.mesh import ProtoMesh
from .flash_attn import flash_attn_scaled_dot_product_attention
from .mappings import (
    copy_to_tensor_parallel_region,
    gather_from_sequence_parallel_region,
    gather_from_tensor_parallel_region,
    reduce_from_tensor_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_tensor_parallel_region,
)
from .random import fork_rng_for_tensor_parallel
from .rotary import RotaryEmbedding, apply_rotary_pos_emb


class VocabParallelEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        mesh: ProtoMesh,
        sequence_parallel: bool = False,
        init_method=None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.mesh = mesh
        self.tp_group = mesh.get_tp_group()
        self.tp_size = mesh.tp_size
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.sequence_parallel = sequence_parallel

        assert self.num_embeddings % self.tp_size == 0, (
            "num embedding must be devided by tp size"
        )

        self.tp_rank = mesh.get_local_rank("tp")
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_index = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_index = (
            self.vocab_start_index + self.num_embeddings_per_partition
        )

        self.weight = nn.Parameter(
            torch.empty(
                self.num_embeddings_per_partition,
                self.embedding_dim,
                dtype=dtype,
            )
        )

        self.reset_parameter(init_method)

    def reset_parameter(self, init_method):
        with fork_rng_for_tensor_parallel(self.mesh):
            if init_method:
                init_method(self.weight)
            else:
                nn.init.normal_(self.weight, 0, 0.02)

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return F.embedding(input_, self.weight)
        else:
            input_mask = (input_ < self.vocab_start_index) | (
                input_ >= self.vocab_end_index
            )
            mask_input = input_.clone() - self.vocab_start_index
            mask_input[input_mask] = 0

            output_parallel = F.embedding(mask_input, self.weight)
            output_parallel[input_mask, :] = 0.0

            if self.sequence_parallel:
                output = reduce_scatter_to_sequence_parallel_region(
                    output_parallel, self.tp_group
                )
            else:
                output = reduce_from_tensor_parallel_region(
                    output_parallel, self.tp_group
                )
            return output


class RowParallelLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        mesh: ProtoMesh,
        bias: bool = True,
        input_is_parallel: bool = True,
        sequence_parallel: bool = False,

        init_method=None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.mesh = mesh
        self.tp_group = mesh.get_tp_group()
        self.tp_size = mesh.tp_size
        self.input_is_parallel = input_is_parallel
        self.sequence_parallel = sequence_parallel

        assert in_features % self.tp_size == 0, "Input features 必须能被 TP 整除"
        self.input_size_per_partition = in_features // self.tp_size
        self.out_features = out_features

        # remember to transpose the weight to shape[out, in]
        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.input_size_per_partition, dtype=dtype)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, dtype=dtype))
            if self.sequence_parallel:
                self._register_bias_hook()
            setattr(self.bias, "is_tensor_parallel_duplicate", True)
        else:
            self.register_parameter("bias", None)

        self.reset_parameter(init_method)

    def reset_parameter(self, init_method):
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        with fork_rng_for_tensor_parallel(self.mesh):
            if init_method:
                init_method(self.weight)
            else:
                import math

                in_features = self.input_size_per_partition * self.tp_size
                std = math.sqrt(2.0 / in_features)
                nn.init.normal_(self.weight, mean=0.0, std=std)

    def _register_bias_hook(self):
        """sync bias grad when sequence_parallel is True"""

        def all_reduce_bias_hook(grad):
            dist.all_reduce(grad, group=self.tp_group)
            return grad

        self.bias.register_hook(all_reduce_bias_hook)

    def forward(self, input_: torch.Tensor):
        if self.input_is_parallel:
            input_parallel = input_
        else:
            # split the last dim and scatter input tensor
            input_parallel = scatter_to_tensor_parallel_region(input_, self.tp_group)

        output_parallel = F.linear(input_parallel, self.weight)

        if self.sequence_parallel:
            output = reduce_scatter_to_sequence_parallel_region(
                output_parallel, self.tp_group
            )
        else:
            output = reduce_from_tensor_parallel_region(output_parallel, self.tp_group)

        if self.bias is not None:
            output = output + self.bias

        return output


class ColumnParallelLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        mesh: ProtoMesh,
        bias: bool = True,
        gather_output: bool = False,
        sequence_parallel: bool = False,
        init_method=None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.mesh = mesh
        self.tp_group = mesh.get_tp_group()
        self.tp_size = mesh.tp_size
        self.gather_output = gather_output
        self.sequence_parallel = sequence_parallel

        assert out_features % self.tp_size == 0, "out_features must devided by tp size"

        self.output_size_per_partition = out_features // self.tp_size
        self.in_features = in_features

        self.weight = nn.Parameter(
            torch.empty(self.output_size_per_partition, self.in_features, dtype=dtype)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.output_size_per_partition, dtype=dtype))
        else:
            self.register_parameter("bias", None)

        self.reset_parameter(init_method)

    def reset_parameter(self, init_method):
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        with fork_rng_for_tensor_parallel(self.mesh):
            if init_method:
                init_method(self.weight)
            else:
                nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, input_: torch.Tensor):
        if self.sequence_parallel:
            input_parallel = gather_from_sequence_parallel_region(input_, self.tp_group)
        else:
            input_parallel = copy_to_tensor_parallel_region(input_, self.tp_group)

        output_parallel = F.linear(input_parallel, weight=self.weight, bias=self.bias)

        if self.gather_output:
            output = gather_from_tensor_parallel_region(output_parallel, self.tp_group)
        else:
            output = output_parallel

        return output


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mesh: ProtoMesh,
        eps: float = 1e-6,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.sequence_parallel = sequence_parallel
        self.tp_group = mesh.get_tp_group()

        setattr(self.weight, "is_tensor_parallel_duplicate", True)

        if self.sequence_parallel:
            self._register_grad_hook()

    def _register_grad_hook(self):
        def all_reduce_hook(grad):
            if self.tp_group.size() > 1:
                dist.all_reduce(grad, group=self.tp_group)
            return grad

        self.weight.register_hook(all_reduce_hook)

    def forward(self, input_: torch.Tensor):
        """input_ shape: [B, S, H]"""
        origin_dtype = input_.dtype
        x = input_.float()
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        output = output * self.weight.float()
        return output.to(dtype=origin_dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states

    return repeat(hidden_states, "b h s d -> b (h n) s d", n=n_rep)


class ParallelAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        max_position_embeddings: int,
        mesh: ProtoMesh,
        num_kv_heads: Optional[int] = None,
        sequence_parallel: bool = False,
        use_flash_attn: bool = False,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.mesh = mesh
        self.tp_size = mesh.tp_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.use_flash_attn = use_flash_attn

        self.num_kv_heads = (
            num_kv_heads if num_kv_heads is not None else num_attention_heads
        )
        self.n_rep = self.num_attention_heads // self.num_kv_heads
        self.head_dim = hidden_size // num_attention_heads

        assert self.num_attention_heads % self.tp_size == 0, (
            f"Query Heads ({num_attention_heads}) must be divisible by TP size ({self.tp_size})"
        )
        assert self.num_kv_heads % self.tp_size == 0, (
            f"KV Heads ({self.num_kv_heads}) must be divisible by TP size ({self.tp_size})"
        )

        self.num_heads_per_partition = self.num_attention_heads // self.tp_size
        self.num_kv_heads_per_partition = self.num_kv_heads // self.tp_size

        total_qkv_dim = (
            self.num_attention_heads + 2 * self.num_kv_heads
        ) * self.head_dim

        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=max_position_embeddings,
        )

        self.query_key_value = ColumnParallelLinear(
            hidden_size,
            total_qkv_dim,
            mesh,
            bias=False,
            gather_output=False,
            sequence_parallel=sequence_parallel,
            init_method=None,
            dtype=dtype,
        )

        self.project = RowParallelLinear(
            hidden_size,
            hidden_size,
            mesh=mesh,
            bias=False,
            input_is_parallel=True,
            sequence_parallel=sequence_parallel,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_causal: bool,
    ):
        qkv = self.query_key_value(hidden_states)

        q_dim = self.num_heads_per_partition * self.head_dim
        kv_dim = self.num_kv_heads_per_partition * self.head_dim

        query, key, value = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

        query = rearrange(query, "b s (h d) -> b h s d", h=self.num_heads_per_partition)
        key = rearrange(key, "b s (h d) -> b h s d", h=self.num_kv_heads_per_partition)
        value = rearrange(
            value, "b s (h d) -> b h s d", h=self.num_kv_heads_per_partition
        )

        seq_len = query.shape[2]
        cos, sin = self.rotary_emb(query, seq_len=seq_len)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        if self.n_rep > 1:
            key = repeat_kv(key, self.n_rep)
            value = repeat_kv(value, self.n_rep)

        if self.use_flash_attn:
            scaled_dot_product_attention = flash_attn_scaled_dot_product_attention
        else:
            scaled_dot_product_attention = F.scaled_dot_product_attention

        attn_output = scaled_dot_product_attention(
            query=query, key=key, value=value, is_causal=is_causal
        )

        attn_output = rearrange(attn_output, "b h s d -> b s (h d)")
        output = self.project(attn_output)
        return output


class ParallelSwiGLU(torch.nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        mesh: ProtoMesh,
        bias: bool = False,
        sequence_parallel: bool = False,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.ffn_hidden_size = ffn_hidden_size
        self.sequence_parallel = sequence_parallel

        self.gate_up_proj = ColumnParallelLinear(
            hidden_size,
            ffn_hidden_size * 2,
            mesh,
            bias=bias,
            gather_output=False,
            sequence_parallel=sequence_parallel,
            dtype=dtype,
        )

        self.down_proj = RowParallelLinear(
            ffn_hidden_size,
            hidden_size,
            mesh,
            bias=bias,
            input_is_parallel=True,
            sequence_parallel=sequence_parallel,
            dtype=dtype,
        )

    def forward(self, input_: torch.Tensor):
        gate_up = self.gate_up_proj(input_)
        gate, up = gate_up.chunk(2, dim=-1)

        intermediate = F.silu(gate) * up
        output = self.down_proj(intermediate)
        return output
