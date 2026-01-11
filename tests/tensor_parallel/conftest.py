import os

import pytest
import torch
import torch.distributed as dist


@pytest.fixture(scope="session", autouse=True)
def dist_env():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        print("Warning: Not running via torchrun. Distributed tests might be skipped.")
        yield
        return

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if not dist.is_initialized():
        dist.init_process_group(
            "nccl", init_method="env://", rank=rank, world_size=world_size
        )

    torch.cuda.set_device(local_rank)

    print(f"[Rank {rank}] Distributed environment initialized.")

    yield

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


@pytest.fixture(scope="function")
def mesh():
    from prototron.core.mesh import ProtoMesh

    return ProtoMesh(tensor_parallel_size=dist.get_world_size(), device_type="cuda")
