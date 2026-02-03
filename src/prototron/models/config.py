from dataclasses import dataclass
import torch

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