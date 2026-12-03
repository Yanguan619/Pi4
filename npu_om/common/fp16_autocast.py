"""Graph-side equivalent of ``torch.autocast(dtype=float16)``.

The compatibility record says the encoder and geometry decoder ran under
"NPU FP16 autocast".  That is *not* the same as casting the module to fp16:
autocast keeps the residual stream, LayerNorm, softmax and every elementwise
op in fp32 and only narrows the operands of matmul/convolution, which is what
makes the model survive (the residual stream peaks around 1.3e5, far above the
fp16 maximum of 65504).

Exporting under this scheme produces a graph whose dtype declarations are
exact: ``Cast -> MatMul/Conv(fp16) -> Cast`` around every GEMM, everything else
fp32.  Compiled with ``--precision_mode=must_keep_origin_dtype`` the device
then runs the cube in fp16 and the rest in fp32, i.e. the upstream scheme.

Implementation note: the substitution is done by *rewriting the module tree*
rather than patching ``torch.nn.functional``.  A functional patch is easy to
miss during ONNX tracing (``nn.Conv2d`` reaching aten through its own fast
path), and a silently-fp32 Conv is exactly what made the first attempt fail
with ``data type DT_FLOAT of input [x] is not supported``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _HalfGemm(nn.Module):
    """Wraps a Linear/Conv2d so the GEMM runs in fp16 and returns fp32."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.kind = "linear" if isinstance(base, nn.Linear) else "conv2d"

    def forward(self, inputs):
        half_inputs = inputs.half()
        weight = self.base.weight.half()
        bias = None if self.base.bias is None else self.base.bias.half()
        if self.kind == "linear":
            out = F.linear(half_inputs, weight, bias)
        else:
            out = F.conv2d(
                half_inputs,
                weight,
                bias,
                self.base.stride,
                self.base.padding,
                self.base.dilation,
                self.base.groups,
            )
        return out.float()


def apply_fp16_gemm(module, _depth=0):
    """Recursively replace Linear/Conv2d with fp16-GEMM wrappers, in place."""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.Linear, nn.Conv2d)):
            setattr(module, name, _HalfGemm(child))
        else:
            apply_fp16_gemm(child, _depth + 1)
    return module


def revert_fp16_gemm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, _HalfGemm):
            setattr(module, name, child.base)
        else:
            revert_fp16_gemm(child)
    return module
