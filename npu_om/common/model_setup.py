"""Load pi4 on a machine without CUDA / without flex_gemm.

The upstream package imports ``flex_gemm`` (CUDA/Triton sparse convolution) at
module import time, and ``Pi4.forward`` refuses to run without CUDA.  For the
OM port we only need the dense subgraphs (encoder, geometry decoder, point
head) plus a CPU reference, so this module:

* installs a parameter-free ``flex_gemm`` stub so ``import pi4`` works,
* builds the model on the ``meta`` device and loads the safetensors checkpoint
  with ``assign=True``, so only weights that actually exist are materialised,
* verifies that every weight required by the subgraphs we do export was found
  (a silently-missing weight would otherwise surface as a meta-tensor error
  much later).
"""

from __future__ import annotations

import sys
import types

import torch

#: prefixes of the modules this port actually executes
DENSE_PREFIXES = (
    "encoder.", "geometry_decoder.", "point_head.",
    "camera_head.", "metric_head.", "depth_refiner.",
)

_REAL_SPARSE = None


def sanitize_random_init(model, seed=0):
    """Make a randomly built model usable for structure tests.

    Several pi4 modules allocate parameters with ``torch.empty`` (prefix /
    register tokens, time encodings).  Uninitialised memory can contain
    inf/NaN, which would turn every downstream comparison into NaN and, worse,
    bake NaN constants into an ONNX graph.  Fill those sanely and scale the
    rest so fp16 does not overflow over 18 blocks.
    """
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.is_floating_point():
                continue
            if "norm" in name or name.endswith(".weight") and param.ndim == 1:
                torch.nn.init.ones_(param)
            elif name.endswith(".bias"):
                torch.nn.init.zeros_(param)
            elif not torch.isfinite(param).all() or param.abs().max() > 10:
                fan_in = param.numel() // max(param.shape[0], 1)
                param.normal_(0.0, 1.0 / max(fan_in, 1) ** 0.5, generator=generator)
    return model


class _StubModule(torch.nn.Module):
    """Stand-in for a flex_gemm operator: param-free, refuses to be called."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._args = args
        self._kwargs = kwargs

    def forward(self, *args, **kwargs):  # pragma: no cover - guard rail
        raise RuntimeError(
            f"{type(self).__name__} is a stub: sparse refinement must go through "
            "npu_om/sparse (OM GEMM path) or an explicit CPU implementation"
        )


def install_flex_gemm_stub(force: bool = False):
    """Make ``import flex_gemm.nn`` succeed without the real CUDA package."""
    global _REAL_SPARSE
    if not force and "flex_gemm" in sys.modules and _REAL_SPARSE is None:
        return
    try:  # a real install is strictly better; use it when present
        import flex_gemm.nn  # noqa: F401

        _REAL_SPARSE = True
        return
    except Exception:
        pass

    # CPU implementations that keep flex_gemm's parameter layout and call
    # signature, so the real depth_refiner weights load and the refinement can
    # run (and later be swapped for the OM GEMM per call).
    from npu_om.sparse.flex_gemm_cpu import (
        SparsePool3d,
        SparseUpsample3d,
        SubmanifoldConv3d,
    )

    pkg = types.ModuleType("flex_gemm")
    pkg.__path__ = []  # mark as package
    sub = types.ModuleType("flex_gemm.nn")
    sub.SubmanifoldConv3d = SubmanifoldConv3d
    sub.SparsePool3d = SparsePool3d
    sub.SparseUpsample3d = SparseUpsample3d
    pkg.nn = sub
    sys.modules["flex_gemm"] = pkg
    sys.modules["flex_gemm.nn"] = sub
    _REAL_SPARSE = False


def load_model(weights, dtype=torch.float32, required_prefixes=DENSE_PREFIXES):
    """Build ``Pi4`` and load ``weights`` on the meta device, then assign real tensors.

    ``weights=None`` skips the checkpoint and returns a randomly initialised
    model.  That is enough to validate graph structure, ONNX export and ATC
    compilation (numerics obviously require the real checkpoint).
    """
    install_flex_gemm_stub()
    from pi4.models.pi4 import Pi4

    if weights is None:
        model = Pi4()
        sanitize_random_init(model)
        print("[model] randomly initialised (no checkpoint); structure-only run")
        return model.eval(), None

    with torch.device("meta"):
        model = Pi4()

    from safetensors.torch import load_file

    state = load_file(str(weights), device="cpu")
    present = set(model.state_dict().keys())
    # The flex_gemm stub is parameter-free, so the checkpoint's sparse/motion
    # tensors legitimately have no home in the model. Anything else that is
    # unexpected points at a real mismatch.
    ignored_prefixes = ("motion_decoder.", "tracker.", "motion_mask.")
    unexpected = sorted(
        key
        for key in set(state) - present
        if not key.startswith(ignored_prefixes)
    )
    if unexpected:
        raise RuntimeError(
            f"{len(unexpected)} checkpoint tensors are not in the model, e.g. {unexpected[:5]}"
        )
    ignored = len(set(state) - present - set(unexpected))
    if ignored:
        print(f"[model] {ignored} sparse/motion tensors skipped (stub path, not used here)")

    model.load_state_dict(state, strict=False, assign=True)

    # every weight of the dense subgraphs must be a real tensor now
    missing = [
        key
        for key, tensor in model.state_dict().items()
        if key.startswith(required_prefixes) and tensor.is_meta
    ]
    if missing:
        raise RuntimeError(f"required weights still meta: {missing[:8]}")

    loaded_dense = sum(
        1 for key, tensor in model.state_dict().items()
        if key.startswith(required_prefixes) and not tensor.is_meta
    )
    meta_rest = sum(1 for tensor in model.state_dict().values() if tensor.is_meta)
    print(
        f"[model] dense weights loaded: {loaded_dense}, "
        f"still meta (sparse/motion, not used here): {meta_rest}"
    )
    return model.eval(), state
