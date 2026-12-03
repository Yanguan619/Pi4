"""Load pi4 without CUDA and with the torch sparse backend.

``pi4/models/refiner.py`` imports ``flex_gemm`` (upstream: CUDA/Triton sparse
convolution) at module import time, and ``Pi4.forward`` refuses to run without
CUDA.  This port replaces the sparse layers with ``flex_gemm_npu`` (torch
mirrors of the CUDA kernels) and only needs the dense subgraphs plus that
backend, so this module:

* aliases ``flex_gemm`` -> ``flex_gemm_npu`` so ``import pi4`` works,
* builds the model on the ``meta`` device and loads the safetensors checkpoint
  with ``assign=True``, so only weights that actually exist are materialised,
* verifies that every weight required by the subgraphs was found (a
  silently-missing weight would otherwise surface as a meta-tensor error much
  later).
"""

from __future__ import annotations

import sys

import torch

#: prefixes of the modules this port actually executes
DENSE_PREFIXES = (
    "encoder.", "geometry_decoder.", "point_head.",
    "camera_head.", "metric_head.", "depth_refiner.",
)

_ALIASED = False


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


def install_flex_gemm_stub(force: bool = False):
    """Point ``import flex_gemm`` -- what ``pi4.models.refiner`` uses -- at
    ``flex_gemm_npu``, whose sparse layers are the torch backend.

    Upstream is deliberately not tried first: this route runs on an NPU box,
    where importing the real package needs Triton and a compiled CUDA
    extension.  ``flex_gemm.nn`` is registered as well -- without it Python
    resolves the submodule through ``flex_gemm_npu.__path__`` and loads
    ``nn/__init__.py`` a second time, so every class exists twice and
    ``isinstance`` checks miss.
    """
    global _ALIASED
    if not force and _ALIASED:
        return
    import flex_gemm_npu
    import flex_gemm_npu.nn

    sys.modules["flex_gemm"] = flex_gemm_npu
    sys.modules["flex_gemm.nn"] = flex_gemm_npu.nn
    _ALIASED = True
    print("[model] sparse layers -> flex_gemm_npu (torch backend)")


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
    # Only the motion branch has no home here (it is not ported); anything else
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
        print(f"[model] {ignored} motion tensors skipped (branch not ported here)")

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
        f"still meta (motion branch, not ported here): {meta_rest}"
    )
    return model.eval(), state
