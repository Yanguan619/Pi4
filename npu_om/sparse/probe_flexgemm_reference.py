"""Get ground truth for the sparse path without CUDA.

flex_gemm's Triton kernels are only needed for the *neighbor map* fast path;
``config._USE_PYTORCH_FOR_TEST = True`` switches that to a pure-PyTorch
lookup, and the GEMM itself is plain ``index_select + addmm``.  So with a
stub ``triton`` module (nothing is ever launched) the real library runs on
CPU -- which is what makes it possible to validate the OM sparse path on a
board with no GPU.

This script:
  1. installs the stub and imports the *real* flex_gemm,
  2. runs SubmanifoldConv3d / SparsePool3d / SparseUpsample3d on random data,
  3. compares against a from-source reimplementation of the semantics
     (weight [Co,K1,K2,K3,Ci], C-order neighbour enumeration, -1 sentinel,
     addmm(bias, im2col, W.view(Co,V*Ci).T)).
"""

import sys
import types

import torch

REPO = "/work/repo"
sys.path.insert(0, REPO)


# ---------------------------------------------------------------- triton stub
def _install_triton_stub():
    triton = types.ModuleType("triton")

    import inspect as _inspect

    def _decorate(target):
        # flex_gemm's autotuner wrapper reads ``fn.arg_names``; the real
        # triton.jit provides it, so the stub must too.
        try:
            target.arg_names = list(_inspect.signature(target).parameters)
        except (TypeError, ValueError):
            target.arg_names = []
        target.fn = target
        return target

    def jit(fn=None, **kwargs):
        if fn is None:
            return _decorate
        return _decorate(fn)

    class _Config:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    triton.jit = jit
    triton.Config = _Config
    triton.autotune = lambda *a, **k: (lambda fn: _decorate(fn))
    triton.heuristics = lambda *a, **k: (lambda fn: _decorate(fn))
    triton.next_power_of_2 = lambda n: 1 << max(0, int(n) - 1).bit_length()
    triton.cdiv = lambda a, b: -(-int(a) // int(b))

    def _triton_getattr(name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: (lambda fn: _decorate(fn))

    triton.__getattr__ = _triton_getattr

    class _Autotuner:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *args, **kwargs):
            raise RuntimeError("triton autotuner must never run on this host")

    runtime = types.ModuleType("triton.runtime")
    runtime.Autotuner = _Autotuner
    runtime.Config = _Config
    runtime.driver = types.ModuleType("triton.runtime.driver")
    triton.runtime = runtime
    sys.modules["triton.runtime"] = runtime
    sys.modules["triton.runtime.driver"] = runtime.driver
    language = types.ModuleType("triton.language")
    # annotations like ``tl.tensor | None`` are evaluated at def time, so the
    # stand-in must be a real class (PEP 604 allows class | None).
    # Dunder lookups must still raise: tools like inspect read ``__file__``.
    def _tl_getattr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})

    language.__getattr__ = _tl_getattr
    testing = types.ModuleType("triton.testing")
    testing.do_bench = lambda *a, **k: 0.0
    triton.language = language
    triton.testing = testing
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = language
    sys.modules["triton.testing"] = testing


_install_triton_stub()

# flex_gemm probes the GPU at import time (kernel-name cache); the board has no
# CUDA, and the pure-PyTorch path never launches a kernel, so answer for it.
torch.cuda.get_device_name = lambda *a, **k: "no-cuda-stub"
torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
# get_platform_name() gates the autotune-table lookup on cuda availability;
# report "cuda" so the table resolves instead of raising "no autotune config".
torch.cuda.is_available = lambda: True

import itertools  # noqa: E402

import flex_gemm  # noqa: E402
from flex_gemm import config as fg_config  # noqa: E402
from flex_gemm.nn import SparsePool3d, SparseUpsample3d, SubmanifoldConv3d  # noqa: E402

fg_config._USE_PYTORCH_FOR_TEST = True
fg_config.USE_CUDA_EXTENSION = False
torch.cuda.is_available = lambda: False  # restore; nothing below needs CUDA
print("flex_gemm imported from", flex_gemm.__file__)
print("USE_CUDA_EXTENSION:", fg_config.USE_CUDA_EXTENSION)


# ------------------------------------------------------- from-source reference
def make_offsets(kernel_size=(3, 3, 3), dilation=(1, 1, 1)):
    spatial = [
        range(-(k // 2) * d, (k // 2 + 1) * d, d)
        for k, d in zip(kernel_size, dilation)
    ]
    return torch.tensor(list(itertools.product(*spatial)), dtype=torch.int64)


def ref_submanifold_conv(feats, coords, weight, bias, kernel_size=(3, 3, 3)):
    """(N,Ci), (N,4)=(b,x,y,z), weight (Co,K,K,K,Ci) -> (N,Co)."""
    n = coords.shape[0]
    offsets = make_offsets(kernel_size).to(coords.device)
    batch_dims = coords.shape[1] - len(kernel_size)
    full = torch.zeros((offsets.shape[0], coords.shape[1]), dtype=torch.int64)
    full[:, batch_dims:] = offsets
    neighbour = coords[:, None, :] + full[None, :, :]           # (N,27,4)

    keys = {tuple(row.tolist()): i for i, row in enumerate(coords)}
    index = torch.full((n, offsets.shape[0]), -1, dtype=torch.int64)
    for i in range(n):
        for j in range(offsets.shape[0]):
            index[i, j] = keys.get(tuple(neighbour[i, j].tolist()), -1)

    ci = feats.shape[1]
    v = offsets.shape[0]
    gather = feats.index_select(0, index.view(-1).clamp_min(0)).view(n, v * ci)
    gather = gather.masked_fill((index == -1).view(n, v).repeat_interleave(ci, 1), 0.0)
    weight_mat = weight.reshape(weight.shape[0], v * ci).transpose(0, 1)
    return torch.addmm(bias, gather, weight_mat)


def main():
    torch.manual_seed(0)
    # a small scattered voxel set on a 4x6x5x8 grid
    b, x, y, z = 1, 4, 6, 5
    coords = []
    for bx in range(b):
        for xx in range(x):
            for yy in range(y):
                coords.append((bx, xx, yy, yy % z))
    # pi4 passes int32 coordinates (``coordinates.int()`` in refiner.py)
    coords = torch.tensor(sorted(set(coords)), dtype=torch.int32)
    n = coords.shape[0]
    ci, co = 16, 24
    feats = torch.randn(n, ci)
    shape = torch.Size((b, x, y, z, ci))

    conv = SubmanifoldConv3d(ci, co, 3, algorithm="explicit_gemm")
    print("weight shape:", tuple(conv.weight.shape), "bias:", conv.bias is not None)

    out_ref, _ = conv(feats, coords, shape)
    out_mine = ref_submanifold_conv(feats, coords, conv.weight, conv.bias)
    err = (out_ref - out_mine).abs().max().item()
    rel = err / max(out_ref.abs().max().item(), 1e-9)
    print(f"[conv] max_abs_err={err:.3e} rel={rel:.3e} "
          f"shape={tuple(out_ref.shape)}")
    print("CONV_MATCH" if rel < 1e-5 else "CONV_MISMATCH")

    pool = SparsePool3d(kernel_size=2, stride=2, reduce="mean")
    out_shape = torch.Size((b, (x + 1) // 2, (y + 1) // 2, (z + 1) // 2, ci))
    pf, pc, ps, _ = pool(feats, coords, shape, output_shape=out_shape)
    print(f"[pool] feats {tuple(pf.shape)} coords {tuple(pc.shape)} shape {tuple(ps)}")

    up = SparseUpsample3d(scale_factor=2, mode="nearest")
    uf, uc, us, _ = up(pf, pc, ps, output_coords=coords, output_shape=shape)
    print(f"[upsample] feats {tuple(uf.shape)} coords {tuple(uc.shape)} shape {tuple(us)}")


if __name__ == "__main__":
    main()
