"""Torch mirrors of ``kernels/cuda`` (hash / serialize / grid_sample / spconv)
plus the nn layers ``pi4`` calls.

Same results as the CUDA extension, different machinery: the hashmap becomes
``argsort`` + ``searchsorted``, so every op is pure ``torch`` and runs on
whatever backend torch has -- CPU, NPU or CUDA.

Two intentional differences, neither observable through the ops:

* returned coordinates come out sorted instead of in hashmap-slot order
  (callers index through the returned maps, so only self-consistency matters);
* absent indices are ``int32 -1`` instead of ``uint32 0xffffffff``.

``python -m flex_gemm_npu.kernels.torch.selfcheck`` asserts the lot.
"""

from . import grid_sample, hash, serialize, spconv
from .grid_sample import (
    grid_sample_nearest_neighbour_map,
    grid_sample_trilinear_neighbour_map_weight,
)
from .hash import HashMap, flat_keys, pack_coords
from .nn import (
    SparsePool3d,
    SparseUpsample3d,
    SubmanifoldConv3d,
    sparse_pool,
    sparse_upsample,
    submanifold_conv,
)
from .serialize import hilbert_decode, hilbert_encode, z_order_decode, z_order_encode
from .spconv import make_kernel_delta, submanifold_neighbour_map

__all__ = [
    "HashMap",
    "SparsePool3d",
    "SparseUpsample3d",
    "SubmanifoldConv3d",
    "flat_keys",
    "grid_sample",
    "grid_sample_nearest_neighbour_map",
    "grid_sample_trilinear_neighbour_map_weight",
    "hash",
    "hilbert_decode",
    "hilbert_encode",
    "make_kernel_delta",
    "pack_coords",
    "serialize",
    "sparse_pool",
    "sparse_upsample",
    "spconv",
    "submanifold_conv",
    "submanifold_neighbour_map",
    "z_order_decode",
    "z_order_encode",
]
