import os
import atexit

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh


class ProtoMesh:
    def __init__(
        self,
        tensor_parallel_size: int = 1,
        data_parallel_size: int = 1,
        device_type: str = "cuda",
        backend: str = "nccl",
    ):
        self.tp_size = tensor_parallel_size
        self.dp_size = data_parallel_size
        self.device_type = device_type
        self.backend = backend

        self._set_device()
        self._init_process_group()

        total_world_size = self.tp_size * self.dp_size
        assert dist.get_world_size() == total_world_size, (
            f"world_size is error,expect {total_world_size}, "
            f"get {dist.get_world_size()}"
        )

        self.mesh_dim_names = ("dp", "tp")
        self.mesh_shape = (self.dp_size, self.tp_size)

        self.mesh = init_device_mesh(
            device_type=device_type,
            mesh_shape=self.mesh_shape,
            mesh_dim_names=self.mesh_dim_names,
        )

        self.rank = dist.get_rank()
        self.coords = self.mesh.get_coordinate()
        self.world_size = dist.get_world_size()
        
        atexit.register(self.cleanup)

    def _init_process_group(self):
        if dist.is_initialized():
            return

        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "localhost"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "29500"

        dist.init_process_group(backend=self.backend, rank=rank, world_size=world_size, device_id=self.device)

    def _set_device(self):
        if self.device_type == "cuda":
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
            self._device = torch.device(f"cuda:{local_rank}")
        else:
            self._device = torch.device("cpu")

    @property
    def device(self):
        return self._device

    def get_local_rank(self, dim: str):
        return self.mesh.get_local_rank(dim)

    def get_rank(self):
        return self.mesh.get_rank()

    def get_group(self, dim: str):
        return self.mesh.get_group(dim)

    def get_world_size(self):
        return self.world_size

    def get_tp_group(self):
        return self.get_group("tp")

    def get_dp_group(self):
        return self.get_group("dp")

    def __repr__(self):
        return (
            f"<ProtoMesh Rank={self.rank} "
            f"Coords(pp,dp,ep,tp)={self.coords} "
            f"Shape={self.mesh_shape}>"
        )

    def cleanup(self):
        if dist.is_initialized():
            dist.destroy_process_group()