import json
import os
from dataclasses import asdict

import torch
import torch.distributed as dist

from ..core.mesh import ProtoMesh
from ..tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)


class ProtoCheckpointMixin:
    """
    基于 Module 类型判断切分规则的 Checkpoint Mixin。
    包含 Save/Load 分布式权重的逻辑。
    """

    mesh: ProtoMesh

    def _get_partition_rules(self):
        rules = {}
        for name, module in self.named_modules():
            if isinstance(module, ColumnParallelLinear):
                rules[f"{name}.weight"] = 0
                if module.bias is not None:
                    rules[f"{name}.bias"] = 0

            elif isinstance(module, RowParallelLinear):
                rules[f"{name}.weight"] = 1
                if module.bias is not None:
                    rules[f"{name}.bias"] = None

            elif isinstance(module, VocabParallelEmbedding):
                rules[f"{name}.weight"] = 0

        return rules

    @torch.no_grad()
    def save_pretrained(self, save_dir: str):
        rank = self.mesh.get_rank()

        if self.mesh.get_local_rank("dp") != 0:
            dist.barrier()
            return

        partition_rules = self._get_partition_rules()

        if rank == 0:
            os.makedirs(save_dir, exist_ok=True)
            print(f"Saving model to {save_dir}...")

        if rank == 0:
            config_path = os.path.join(save_dir, "config.json")
            config_dict = asdict(self.config)

            if "params_dtype" in config_dict:
                config_dict["params_dtype"] = str(config_dict["params_dtype"])

            with open(config_path, "w") as f:
                json.dump(config_dict, f, indent=2)

        local_state = self.state_dict()
        full_state = {}

        total_keys = len(local_state)

        for i, (name, param) in enumerate(local_state.items()):
            dim = partition_rules.get(name, None)

            if rank == 0:
                print(f"[Save] Processing {i}/{total_keys}: {name} (Merge Dim: {dim})")

            full_param = self._gather_parameter(param, dim)

            if rank == 0:
                if full_param is None:
                    raise ValueError("rank 0 param can not be None")
                full_state[name] = full_param.cpu()

        if rank == 0:
            weight_path = os.path.join(save_dir, "pytorch_model.bin")
            torch.save(full_state, weight_path)
            print(f"Model weights saved to {weight_path}")

        dist.barrier()

    @torch.no_grad()
    def from_pretrained(self, load_dir: str, strict: bool = True):
        """从目录加载权重（自动切分）"""
        # 0. 预先计算规则表
        partition_rules = self._get_partition_rules()

        weight_path = os.path.join(load_dir, "pytorch_model.bin")
        if self.mesh.get_rank() == 0:
            print(f"Loading model from {weight_path}...")
            if not os.path.exists(weight_path):
                raise FileNotFoundError(f"Checkpoint not found at {weight_path}")

        # 1. 加载完整权重
        # 所有 Rank 都加载到 CPU
        full_state = torch.load(weight_path, map_location="cpu", weights_only=True)
        local_state = self.state_dict()

        params_loaded = 0

        # 2. 切分并赋值
        for name, param in local_state.items():
            if name not in full_state:
                if strict:
                    raise KeyError(f"Key {name} missing in checkpoint")
                continue

            full_param = full_state[name]

            dim = partition_rules.get(name, None)

            sliced_param = self._slice_tensor(
                full_param, dim, self.mesh.tp_size, self.mesh.get_local_rank("tp")
            )

            if sliced_param.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: Expected {param.shape}, Got {sliced_param.shape}"
                )

            param.copy_(sliced_param)
            params_loaded += 1

        if self.mesh.get_rank() == 0:
            print(f"Successfully loaded {params_loaded} parameters.")

        dist.barrier()

    def _gather_parameter(self, param: torch.Tensor, dim: int):
        if dim is None or self.mesh.tp_size == 1:
            return param

        param = param.contiguous()

        tp_group = self.mesh.get_tp_group()
        tp_rank = self.mesh.get_local_rank("tp")

        gathered_list = None
        if tp_rank == 0:
            gathered_list = [torch.zeros_like(param) for _ in range(self.mesh.tp_size)]

        dist.gather(tensor=param, gather_list=gathered_list, dst=0, group=tp_group)

        if tp_rank == 0:
            return torch.cat(gathered_list, dim=dim)
        else:
            return None

    def _slice_tensor(
        self, full_tensor: torch.Tensor, dim: int, tp_size: int, tp_rank: int
    ):
        """
        切分完整的参数。
        """
        if dim is None or tp_size == 1:
            return full_tensor.to(self.mesh.device)

        full_dim_size = full_tensor.shape[dim]

        if full_dim_size % tp_size != 0:
            raise ValueError(
                f"Dimension {dim} size {full_dim_size} is not divisible by TP size {tp_size}"
            )

        chunk_size = full_dim_size // tp_size
        start = tp_rank * chunk_size
        end = start + chunk_size

        slices = [slice(None)] * full_tensor.ndim
        slices[dim] = slice(start, end)

        return full_tensor[tuple(slices)].to(self.mesh.device)
