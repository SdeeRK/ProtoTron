from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, TypedDict

import torch
import torch.distributed as dist
import torch.nn as nn

if TYPE_CHECKING:
    from ..core.mesh import ProtoMesh
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class Bucket(TypedDict):
    params: list[torch.Tensor]
    target_count: int
    count: int
    flat_grad: torch.Tensor | None
    handle: dist.Work | None


class OverlapBucketDDP(nn.Module):
    def __init__(self, module: nn.Module, mesh: ProtoMesh, bucket_size_mb: float = 100):
        super().__init__()
        self.mesh = mesh
        self.dp_group = mesh.get_dp_group() if mesh else None
        self.module = self._sync_model(module)
        self.bucket_size_mb = bucket_size_mb
        self.bucket_list: list[Bucket] = []
        self.param_to_bucket_idx = {}
        self.require_backward_grad_sync = True
        self._build_bucket()
        self._register_hook(self._get_hook())

    def _sync_model(self, module: nn.Module) -> nn.Module:
        with torch.no_grad():
            for param in module.parameters():
                dist.broadcast(param, src=0, group=self.dp_group)
        return module

    def _build_bucket(self):
        current_bucket = []
        current_bucket_size = 0
        target_bucket_size = self.bucket_size_mb * 1024 * 1024
        bucket_idx = 0

        for param in reversed(list(self.module.parameters())):
            if not param.requires_grad:
                continue

            current_param_size = param.numel() * param.element_size()
            if (
                current_bucket_size + current_param_size > target_bucket_size
                and current_bucket_size
            ):
                bucket: Bucket = {
                    "params": current_bucket,
                    "target_count": len(current_bucket),
                    "count": 0,
                    "flat_grad": None,
                    "handle": None,
                }
                self.bucket_list.append(bucket)
                for p in current_bucket:
                    self.param_to_bucket_idx[p] = bucket_idx
                bucket_idx += 1
                current_bucket_size = 0
                current_bucket = []

            current_bucket_size += current_param_size
            current_bucket.append(param)

        if current_bucket_size:
            bucket: Bucket = {
                "params": current_bucket,
                "target_count": len(current_bucket),
                "count": 0,
                "flat_grad": None,
                "handle": None,
            }
            self.bucket_list.append(bucket)
            for p in current_bucket:
                self.param_to_bucket_idx[p] = bucket_idx

    def _register_hook(self, hook):
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(hook)

    def _get_hook(self):
        def hook(param: torch.Tensor):
            if not getattr(self, "require_backward_grad_sync", True):
                return
            bucket = self.bucket_list[self.param_to_bucket_idx[param]]
            bucket["count"] += 1
            if bucket["count"] == bucket["target_count"]:
                self._sync_all_reduce(bucket["params"], bucket)

        return hook

    def _sync_all_reduce(self, params, bucket):
        grads: list[torch.Tensor] = [param.grad for param in params]
        flat_tensor = _flatten_dense_tensors(grads)
        handle = dist.all_reduce(
            flat_tensor, op=dist.ReduceOp.AVG, async_op=True, group=self.dp_group
        )

        bucket["handle"] = handle
        bucket["flat_grad"] = flat_tensor

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    @contextlib.contextmanager
    def no_sync(self):
        old_setting = self.require_backward_grad_sync
        self.require_backward_grad_sync = False
        try:
            yield
        finally:
            self.require_backward_grad_sync = old_setting

    def finish_gradient_synchronization(self):
        for bucket in self.bucket_list:
            handle = bucket["handle"]

            if handle:
                handle.wait()
                grads = [param.grad for param in bucket["params"]]
                flat_tensor = bucket["flat_grad"]
                un_flat_tensor = _unflatten_dense_tensors(flat_tensor, grads)
                for old_grad, new_grad in zip(grads, un_flat_tensor):
                    old_grad.copy_(new_grad)

            bucket["count"] = 0
            bucket["handle"] = None
            bucket["flat_grad"] = None
