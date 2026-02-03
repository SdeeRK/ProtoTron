import os
import warnings

import torch
import torch.distributed as dist

from ..core.mesh import ProtoMesh


class MixPrecisionOptimizer:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        mesh: ProtoMesh,
    ):
        self.optimizer = optimizer
        self.mesh = mesh
        if self.optimizer is None:
            warnings.warn(
                f"WARNING: there is no optimizer on RANK {torch.distributed.get_rank()}. "
                "This may be expected if you have frozen sub-models."
            )

        if self.optimizer:
            self.float16_groups = []  # original bfloat16 param
            self.fp32_from_float16_groups = []  # fp32 copy of bfloat16 param
            self.fp32_from_fp32_groups = []  # original fp32 parameters

            for param_group in self.optimizer.param_groups:
                float16_params_this_group = []
                fp32_params_this_group = []
                fp32_from_float16_params_this_group = []

                for i, param in enumerate(param_group["params"]):
                    if param.requires_grad:
                        if param.dtype == torch.bfloat16:
                            float16_params_this_group.append(param)

                            main_param = param.detach().clone().float()
                            param_group["params"][i] = main_param  # replace with fp32

                            param.main_param = main_param
                            fp32_from_float16_params_this_group.append(main_param)

                            if param in self.optimizer.state:
                                self.optimizer.state[main_param] = (
                                    self.optimizer.state.pop(param)
                                )

                            if hasattr(param, "is_tensor_parallel_duplicate"):
                                setattr(
                                    param.main_param,
                                    "is_tensor_parallel_duplicate",
                                    getattr(param, "is_tensor_parallel_duplicate"),
                                )

                        elif param.dtype == torch.float32:
                            fp32_params_this_group.append(param)

                        else:
                            raise TypeError(
                                "Wrapped parameters must be one of "
                                "torch.cuda.FloatTensor, or "
                                "torch.cuda.BFloat16Tensor. "
                                "Received {}".format(param.dtype)
                            )

                self.float16_groups.append(float16_params_this_group)
                self.fp32_from_float16_groups.append(
                    fp32_from_float16_params_this_group
                )
                self.fp32_from_fp32_groups.append(fp32_params_this_group)

    def zero_grad(self, set_to_none=True):
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if set_to_none:
                    p.grad = None
                else:
                    if p.grad is not None:
                        p.grad.detach_()
                        p.grad.zero_()

    def _copy_model_grads_to_main_grads(self):
        for model_group, main_group in zip(
            self.float16_groups, self.fp32_from_float16_groups
        ):
            for model_param, main_param in zip(model_group, main_group):
                if model_param.grad is not None:
                    main_param.grad = model_param.grad.float()
                    model_param.grad = None
                else:
                    main_param.grad = None

    def _copy_main_params_to_model_params(self):
        """将main param的fp32转为fp16给model param"""
        for model_group, main_group in zip(
            self.float16_groups, self.fp32_from_float16_groups
        ):
            for model_param, main_param in zip(model_group, main_group):
                model_param.data.copy_(main_param.data)

    def get_main_grads_for_norm(self):
        """统计每个rank上的shared grad和只在rank 0上统计duplicate grad"""
        grads = []
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue

                is_tp_duplicate = getattr(param, "is_tensor_parallel_duplicate", False)

                if is_tp_duplicate and self.mesh.get_local_rank("tp") != 0:
                    continue

                grads.append(param.grad)

        return grads

    def clip_grad_norm(self, max_norm: float):
        grads = self.get_main_grads_for_norm()

        total_norm_sq = torch.tensor(0.0, dtype=torch.float32, device="cuda")

        for g in grads:
            total_norm_sq += g.detach().pow(2).sum()

        dist.all_reduce(total_norm_sq, group=self.mesh.get_tp_group())
        total_norm = total_norm_sq.sqrt().item()

        clip_coef = max_norm / (total_norm + 1e-6)

        if clip_coef < 1:
            for group in self.optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is not None:
                        param.grad.data.mul_(clip_coef)

        return total_norm

    def step(self, max_norm: float = 1.0):
        self._copy_model_grads_to_main_grads()
        grad_norm = self.clip_grad_norm(max_norm)
        self.optimizer.step()
        self._copy_main_params_to_model_params()

        return grad_norm