import torch
from torch import Tensor
from torch.distributed import ProcessGroup
import torch.distributed as dist

from einops import rearrange

def _split_along_last_dim(input_: Tensor, group: ProcessGroup) -> Tensor:
    assert group is not None, "group should not be None"
    
    tp_size = group.size()
    tp_rank = group.rank()
    last_dim_size = input_.size(-1)
    assert last_dim_size % tp_size == 0, "tp dimension error, last dim can not devide by tp size"
    
    input_list = input_.chunk(tp_size, -1)
    output = input_list[tp_rank].contiguous()
    return output

def _gather_along_last_dim(input_: Tensor, group: ProcessGroup) -> Tensor:
    assert group is not None, "group should not be None"
    
    tp_size = group.size()
    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * tp_size

    output = input_.new_empty(dim_size)
    dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    output_list = output.chunk(tp_size, dim=0)
    output = torch.cat(output_list, dim=-1).contiguous()
    return output
    

class _ScatterToTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        if ctx.group.size() == 1:
            return input_
        
        return _split_along_last_dim(input_, group)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.group.size() == 1:
            return grad_output, None
        
        return _gather_along_last_dim(grad_output, ctx.group), None
    

def scatter_to_tensor_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _ScatterToTensorParallelRegion.apply(input_, group)

##############reduce scatter###############

def _reduce_scatter_along_first_dim(input_: Tensor, group: ProcessGroup) -> Tensor:
    """reduce scatter along first dim

    Args:
        input_ (Tensor) [S, B, H]: split along the S dim do reduce scatter 
        group (ProcessGroup): sp group is equal to tp group

    Returns:
        Tensor: [S / sp_size, B, H]
    """
    output_size = list(input_.size())
    seq_len = input_.size(0)
    assert seq_len % group.size() == 0, "sequence len cannot devide by sp group size"
    output_size[0] = output_size[0] // group.size()
    
    output_parallel = input_.new_empty(output_size)
    dist.reduce_scatter_tensor(output_parallel, input_.contiguous(), group=group)
    return output_parallel.contiguous()
    
def _gather_along_first_dim(input_: Tensor, group: ProcessGroup) -> Tensor:
    """gather along the first dim

    Args:
        input_ (Tensor): [S / tp_size, B, H] 
        group (ProcessGroup): 

    Returns:
        Tensor: [S, B, H]
    """
    output_size = list(input_.size())
    output_size[0] = output_size[0] * group.size()
    output = input_.new_empty(output_size)
    dist.all_gather_into_tensor(output, input_, group=group)
    return output

class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        if ctx.group.size() == 1:
            return input_
        
        assert input_.dim() == 3, "input shape must be [B, S, H]"
        input_ = rearrange(input_, "B S H -> S B H")
        output = _reduce_scatter_along_first_dim(input_.contiguous(), ctx.group)
        output = rearrange(output, "S B H -> B S H").contiguous()
        return output
        
    @staticmethod
    def backward(ctx, grad_output):
        if ctx.group.size() == 1:
            return grad_output, None
        
        grad = rearrange(grad_output, "B S H -> S B H")
        grad_input = _gather_along_first_dim(grad.contiguous(), ctx.group)
        grad_input = rearrange(grad_input, "S B H -> B S H").contiguous()
        return grad_input, None
        
def reduce_scatter_to_sequence_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _ReduceScatterToSequenceParallelRegion.apply(input_, group)

############# all reduce ############ 
    
def _reduce(input_: Tensor, group: ProcessGroup) -> Tensor:
    assert group is not None, "group should not be None"
    
    input_ = input_.contiguous()
    dist.all_reduce(input_, group=group)
    
    return input_

class _ReduceFromTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        if ctx.group.size() == 1:
            return input_
        
        output = _reduce(input_, group)
        return output
    
    @staticmethod
    def backward(ctx, grad_outputs):
        return grad_outputs, None

def reduce_from_tensor_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _ReduceFromTensorParallelRegion.apply(input_, group)
    
def _split_along_first_dim(input_: Tensor, group: ProcessGroup):
    assert group is not None, "group should not be None"
    
    world_size = group.size()
    dim_size = input_.size(0)
    
    assert (
        dim_size % world_size == 0
    ), "First dimension of the tensor should be divisible by tensor parallel size"
    
    local_dim_size = dim_size // world_size
    rank = group.rank()
    dim_offset = rank * local_dim_size
    
    output = input_[dim_offset : dim_offset + local_dim_size].contiguous()
    return output

class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        if ctx.group.size() == 1:
            return input_, None
        
        assert input_.dim() == 3, "input shape must be [B, S, H]"
        input_ = rearrange(input_, "B S H -> S B H")
        output = _gather_along_first_dim(input_.contiguous(), ctx.group)
        output = rearrange(output, "S B H -> B S H").contiguous()
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        if ctx.group.size() == 1:
            return grad_output, None
        
        grad = rearrange(grad_output, "B S H -> S B H")
        grad_input = _reduce_scatter_along_first_dim(grad.contiguous(), ctx.group)
        grad_input = rearrange(grad_input, "S B H -> B S H").contiguous()
        return grad_input, None
        

def gather_from_sequence_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _GatherFromSequenceParallelRegion.apply(input_, group)


class _CopyToTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        return input_
    
    @staticmethod
    def backward(ctx, grad_output):
        if ctx.group.size() == 1:
            return grad_output, None
        grad_input = _reduce(grad_output, ctx.group)
        return grad_input, None

def copy_to_tensor_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _CopyToTensorParallelRegion.apply(input_, group)

def _reduce_scatter_along_last_dim(input_: Tensor, group: ProcessGroup) -> Tensor:
    input_t = rearrange(input_, '... H -> H ...').contiguous()
    output_t = _reduce_scatter_along_first_dim(input_t, group)
    output = rearrange(output_t, 'H ... -> ... H').contiguous()
    return output

class _GatherFromTensorParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        if ctx.group.size() == 1:
            return input_, None
        return _gather_along_last_dim(input_, group)
    
    @staticmethod
    def backward(ctx, grad_output):
        if ctx.group.size() == 1:
            return grad_output, None
        grad_in = _reduce_scatter_along_last_dim(grad_output.contiguous(), ctx.group)
        return grad_in, None

def gather_from_tensor_parallel_region(input_: Tensor, group: ProcessGroup) -> Tensor:
    return _GatherFromTensorParallelRegion.apply(input_, group)