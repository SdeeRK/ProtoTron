import torch
import contextlib
from .mesh import ProtoMesh

@contextlib.contextmanager
def fork_rng_for_tensor_parallel(mesh: ProtoMesh, base_seed: int = 1234):
    """
    为 Tensor Parallel 初始化权重的上下文管理器。
    确保:
    1. 同一个 TP 组内的不同 Rank (TP Rank不同)，初始化种子不同 -> 权重不重复
    2. 不同的 DP 组内的对应 Rank (TP Rank相同)，初始化种子相同 -> 权重即副本
    """
    # 1. 保存当前的 RNG 状态 (现场保护)
    cpu_rng_state = torch.get_rng_state()
    if torch.cuda.is_available():
        cuda_rng_state = torch.cuda.get_rng_state()
    
    # 2. 计算当前 Rank 专属的 Seed
    # 关键: 只偏移 TP Rank，忽略 DP Rank
    tp_rank = mesh.get_local_rank('tp')
    
    # 这里的 offset 必须足够大，防止不同 rank 的随机序列重叠(虽然概率很小)
    # 或者直接简单相加: base_seed + tp_rank
    partition_seed = base_seed + tp_rank
    
    # 3. 设置新的种子
    torch.manual_seed(partition_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(partition_seed)
        
    try:
        yield
    finally:
        # 4. 恢复之前的 RNG 状态 (现场还原)
        # 这一点极其重要！否则会影响 DataLoader、Dropout 等后续操作的随机性
        torch.set_rng_state(cpu_rng_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(cuda_rng_state)