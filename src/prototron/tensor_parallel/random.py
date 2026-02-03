import contextlib

import torch

from ..core.mesh import ProtoMesh


@contextlib.contextmanager
def fork_rng_for_tensor_parallel(mesh: ProtoMesh, base_seed: int = 1234):
    """
    为 Tensor Parallel 初始化权重的上下文管理器。
    确保:
    1. 同一个 TP 组内的不同 Rank (TP Rank不同)，初始化种子不同 -> 权重不重复
    2. 不同的 DP 组内的对应 Rank (TP Rank相同)，初始化种子相同 -> 权重即副本
    """
    # 保存当前的 RNG 状态
    cpu_rng_state = torch.get_rng_state()
    if torch.cuda.is_available():
        cuda_rng_state = torch.cuda.get_rng_state()

    tp_rank = mesh.get_local_rank("tp")

    partition_seed = base_seed + tp_rank

    torch.manual_seed(partition_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(partition_seed)

    try:
        yield
    finally:
        # 恢复之前的 RNG 状态
        torch.set_rng_state(cpu_rng_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(cuda_rng_state)
