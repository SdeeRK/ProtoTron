import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

class ProtoMesh:
    def __init__(
        self,
        tensor_parallel_size: int = 1,
        expert_parallel_size: int = 1,
        data_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        device_type: str = 'cuda',
        backend: str = 'nccl'
    ):
        self.tp_size = tensor_parallel_size
        self.ep_size = expert_parallel_size
        self.dp_size = data_parallel_size
        self.pp_size = pipeline_parallel_size
        self.device_type = device_type
        self.backend = backend
        
        self._init_process_group()
        
        total_world_size = self.tp_size * self.ep_size * self.dp_size  * self.pp_size
        assert dist.get_world_size() == total_world_size, (
            f"world_size is error,expect {total_world_size}, "
            f"get {dist.get_world_size()}"
        )
        
        self.mesh_dim_names = ("pp", "dp", "ep", "tp")
        self.mesh_shape = (
            self.pp_size, 
            self.dp_size, 
            self.ep_size, 
            self.tp_size
        )
        
        self.mesh = init_device_mesh(
            device_type=device_type,
            mesh_shape=self.mesh_shape,
            mesh_dim_names=self.mesh_dim_names
        )
        
        self.rank = dist.get_rank()
        self.coords = self.mesh.get_coordinate()
        self.world_size = dist.get_world_size()
    
    def _init_process_group(self):
        if not dist.is_initialized():
            dist.init_process_group(self.backend)
            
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
        
if __name__ == "__main__":
    # 使用方法：torchrun --nproc_per_node=4 src/prototron/core/mesh_manager.py
    
    # 即使有些维度是 1，代码也能完美工作
    mesh = ProtoMesh(
        tensor_parallel_size=2, 
        data_parallel_size=2,
        expert_parallel_size=1, 
        pipeline_parallel_size=1,
        device_type='cpu',
        backend='gloo'
    )
    
    print(mesh)
    
    # 验证获取 TP 组
    tp_rank = mesh.get_local_rank("tp")
    print(f"[Rank {dist.get_rank()}] 我在 TP 组里的排号是: {tp_rank}")
    
    dist.destroy_process_group()