import torch
import torch.distributed as dist
from einops import rearrange


class _VocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        tp_group: dist.ProcessGroup,
        ignore_index: int = -100,
    ):
        vocab_parallel_logits = vocab_parallel_logits.float()
        logits_max = torch.amax(vocab_parallel_logits, dim=-1)

        tp_group_size = tp_group.size()
        tp_rank = tp_group.rank()

        if tp_group_size > 1:
            dist.all_reduce(logits_max, dist.ReduceOp.MAX, group=tp_group)

        partition_vocab_size = vocab_parallel_logits.size(-1)
        vocab_start_index = tp_rank * partition_vocab_size
        vocab_end_index = vocab_start_index + partition_vocab_size

        vocab_parallel_logits = vocab_parallel_logits - logits_max.unsqueeze(-1)

        valid_mask = target != ignore_index

        safe_target = target.clone()
        safe_target[~valid_mask] = 0

        target_mask = (safe_target < vocab_start_index) | (
            safe_target >= vocab_end_index
        )
        masked_target = safe_target - vocab_start_index
        masked_target[target_mask] = 0

        logits_2d = rearrange(vocab_parallel_logits, "b s h -> (b s) h")
        masked_target_1d = rearrange(masked_target, "b s -> (b s)")

        arange_1d = torch.arange(0, logits_2d.size(0), device=logits_2d.device)
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits_1d = predicted_logits_1d.clone().contiguous()
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0

        exp_logits = torch.exp(vocab_parallel_logits)
        sum_exp_logits = exp_logits.sum(-1)

        if tp_group_size > 1:
            dist.all_reduce(sum_exp_logits, group=tp_group)
            dist.all_reduce(predicted_logits, group=tp_group)

        loss = torch.log(sum_exp_logits) - predicted_logits

        loss = loss * valid_mask.float()

        softmax = exp_logits.div_(sum_exp_logits.unsqueeze(-1))
        ctx.save_for_backward(softmax, target_mask, masked_target_1d, valid_mask)
        return loss

    @staticmethod
    def backward(
        ctx,
        grad_output,
    ):
        softmax, target_mask, masked_target_1d, valid_mask = ctx.saved_tensors

        partition_vocab_size = softmax.size(-1)
        softmax_2d = softmax.view(-1, partition_vocab_size)
        arange_1d = torch.arange(0, softmax_2d.size(0), device=softmax_2d.device)

        softmax_2d[arange_1d, masked_target_1d] -= 1 - target_mask.view(-1).float()

        grad_in = softmax_2d.view_as(softmax)

        grad_in = grad_in * valid_mask.unsqueeze(-1)

        grad_in.mul_(grad_output.unsqueeze(-1))
        return grad_in, None, None, None


def vocab_parallel_cross_entropy(
    vocab_parallel_logits, target, tp_group, ignore_index=-100
):
    return _VocabParallelCrossEntropy.apply(
        vocab_parallel_logits, target, tp_group, ignore_index
    )
