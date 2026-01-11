from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..core.mesh import ProtoMesh
from ..tensor_parallel import (
    ColumnParallelLinear,
    ParallelAttention,
    ParallelSwiGLU,
    RMSNorm,
    VocabParallelEmbedding,
    vocab_parallel_cross_entropy,
)


@dataclass
class ProtoDenseConfig:
    vocab_size: int = 10240
    hidden_size: int = 1536
    num_layers: int = 24
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 2048
    intermediate_size: int = 3840

    tp_size: int = 1
    sequence_parallel: bool = True
    params_dtype: torch.dtype = torch.bfloat16
    use_flash_attn: bool = False
    use_checkpoint: bool = False

    def __post_init__(self):
        self.head_dim = self.hidden_size // self.num_attention_heads

        assert self.num_attention_heads % self.tp_size == 0
        assert self.num_key_value_heads % self.tp_size == 0
        assert self.hidden_size % self.num_attention_heads == 0


class ProtoDenseBlock(nn.Module):
    def __init__(self, config: ProtoDenseConfig, mesh: ProtoMesh):
        super().__init__()
        self.config = config
        self.mesh = mesh

        self.attn_norm = RMSNorm(
            config.hidden_size, mesh, sequence_parallel=config.sequence_parallel
        )

        self.attention = ParallelAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.max_position_embeddings,
            mesh,
            config.num_key_value_heads,
            config.sequence_parallel,
            config.use_flash_attn,
        )

        self.mlp_norm = RMSNorm(
            config.hidden_size, mesh, sequence_parallel=config.sequence_parallel
        )

        self.mlp = ParallelSwiGLU(
            config.hidden_size,
            config.intermediate_size,
            mesh,
            False,
            config.sequence_parallel,
        )

    def forward(self, x: torch.Tensor, is_causal: bool = True):
        residual = x
        x = self.attn_norm(x)
        x = self.attention(x, is_causal)
        x = x + residual

        residual = x
        x = self.mlp_norm(x)
        x = self.mlp(x)
        x = x + residual
        return x


class ProtoDense(nn.Module):
    def __init__(self, config: ProtoDenseConfig, mesh: ProtoMesh):
        super().__init__()
        self.config = config
        self.mesh = mesh

        self.embedding = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, mesh, config.sequence_parallel
        )

        self.layers = nn.ModuleList(
            [ProtoDenseBlock(config, mesh) for _ in range(config.num_layers)]
        )

        self.final_norm = RMSNorm(
            config.hidden_size, mesh, sequence_parallel=config.sequence_parallel
        )

        self.lm_head = ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            mesh,
            gather_output=False,
            sequence_parallel=config.sequence_parallel,
        )

    def forward(self, x: torch.Tensor, label: torch.Tensor = None, is_causal: bool = True):
        x = self.embedding(x)

        for layer in self.layers:
            if self.config.use_checkpoint:
                x = checkpoint(layer, x, is_causal, use_reentrant=False)
            else:
                x = layer(x, is_causal)

        x = self.final_norm(x)
        logits_parallel = self.lm_head(x)

        loss = None
        if label is not None:
            loss = vocab_parallel_cross_entropy(
                logits_parallel, label, self.mesh.get_tp_group()
            )

        return logits_parallel, loss
