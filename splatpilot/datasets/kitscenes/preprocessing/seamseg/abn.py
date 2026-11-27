"""Inference-mode Activated Batch Normalization with the upstream ``inplace_abn`` arithmetic.

Derived from Mapillary Research SeamSeg and inplace_abn (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.

``inplace_abn`` (the extension SeamSeg is built on) applies, in evaluation
mode, ``y = act(w' * (x - mean) * inv_std + b)`` with ``w' = |w| + eps`` and
``inv_std = 1 / sqrt(var + eps)`` (``src/inplace_abn_kernels.cuh``,
``forward_cpu``).  The absolute value matters: the SeamSeg checkpoint carries
hundreds of negative BN scales, so a plain ``batch_norm`` would be wrong.
"""

from __future__ import annotations

import torch
from torch import nn


class ABN(nn.Module):
    """BatchNorm(|w|+eps) followed by leaky-ReLU / identity, evaluation mode only."""

    def __init__(self, num_features: int, *, activation: str = "leaky_relu", activation_param: float = 0.01, eps: float = 1e-5) -> None:
        super().__init__()
        if activation not in ("leaky_relu", "identity"):
            raise ValueError(f"unsupported ABN activation {activation!r}")
        self.num_features = num_features
        self.eps = eps
        self.activation = activation
        self.activation_param = activation_param
        self.weight = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("ABN port supports evaluation mode only")
        shape = [1, self.num_features] + [1] * (x.dim() - 2)
        weight = (self.weight.abs() + self.eps).view(shape)
        inv_std = (1.0 / torch.sqrt(self.running_var + self.eps)).view(shape)
        mean = self.running_mean.view(shape)
        bias = self.bias.view(shape)
        # same association as the CUDA kernel: weight * (x - mean) * inv_std + bias
        y = (weight * (x - mean)) * inv_std + bias
        if self.activation == "leaky_relu":
            return torch.nn.functional.leaky_relu(y, negative_slope=self.activation_param)
        return y

    def extra_repr(self) -> str:
        return f"{self.num_features}, activation={self.activation}"
