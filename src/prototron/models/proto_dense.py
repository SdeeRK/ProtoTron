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
from .checkpoint_mixin import ProtoCheckpointMixin
from .config import ProtoDenseConfig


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
            dtype=config.params_dtype,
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
            dtype=config.params_dtype,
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


class ProtoDense(nn.Module, ProtoCheckpointMixin):
    def __init__(self, config: ProtoDenseConfig, mesh: ProtoMesh):
        super().__init__()
        self.config = config
        self.mesh = mesh

        self.embedding = VocabParallelEmbedding(
            config.vocab_size, 
            config.hidden_size, 
            mesh, 
            config.sequence_parallel,
            dtype=config.params_dtype,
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
            dtype=config.params_dtype,
        )

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor = None, is_causal: bool = True
    ):
        input_ids = self.embedding(input_ids)

        for layer in self.layers:
            if self.config.use_checkpoint:
                input_ids = checkpoint(layer, input_ids, is_causal, use_reentrant=False)
            else:
                input_ids = layer(input_ids, is_causal)

        input_ids = self.final_norm(input_ids)
        logits_parallel = self.lm_head(input_ids)

        loss = None
        if labels is not None:
            loss = vocab_parallel_cross_entropy(
                logits_parallel, labels, self.mesh.get_tp_group()
            )
            loss = loss.mean()
        return logits_parallel, loss
