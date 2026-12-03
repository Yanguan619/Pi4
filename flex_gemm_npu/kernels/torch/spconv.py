"""Torch-native stand-in for ``kernels/cuda/spconv``.

Only the paths ``pi4`` reaches are mirrored: the submanifold neighbour map.
Deliberately absent:

* ``hashmap_build_sparse_conv_out_coords`` / ``expand_unique_build_...`` and
  ``hashmap_build_sparse_conv_neighbour_map`` -- the strided / transpose sparse
  convolution has no caller here (``SparsePool3d`` + ``SparseUpsample3d`` cover
  the coarse/fine path);
* ``neighbor_map_post_process_for_masked_implicit_gemm_*`` -- those only feed
  the Triton masked GEMM, which this backend replaces with a plain matmul.

Semantics follow ``ops/neighbor_cache.py`` and its ``_USE_PYTORCH_FOR_TEST``
oracle (``ops/utils.py::lookup_pytorch``).
"""

import itertools

import torch

from . import hash

__all__ = ["make_kernel_delta", "submanifold_neighbour_map"]


def make_kernel_delta(kernel_size=(3, 3, 3), dilation=(1, 1, 1), device=None):
    """``(V, 3)`` kernel offsets, enumerated exactly like ``ops/utils.py``."""
    spatial = [
        range(-(k // 2) * d, (k // 2 + 1) * d, d)
        for k, d in zip(kernel_size, dilation)
    ]
    return torch.tensor(list(itertools.product(*spatial)), dtype=torch.int64, device=device)


def submanifold_neighbour_map(coords, kernel_size=(3, 3, 3), dilation=(1, 1, 1),
                              sentinel=-1):
    """``(N, V)`` row index of each voxel's neighbour, ``sentinel`` when absent.

    A neighbour is ``voxel + delta``; adding the packed delta to the packed key
    turns the whole search into one sort plus one ``searchsorted``, so it is
    ``O(N log N)`` with no atomics (the CUDA version probes a hashmap instead).
    """
    coords = coords.to(torch.int64)
    offsets = make_kernel_delta(kernel_size, dilation, device=coords.device)
    batch_dims = coords.shape[1] - offsets.shape[1]
    shifts = [0] * batch_dims + list(hash.SHIFTS[-offsets.shape[1]:])

    keys = hash.pack_coords(coords, shifts)
    order = torch.argsort(keys)
    sorted_keys = keys[order]

    delta = hash.pack_coords(offsets, shifts[batch_dims:])
    wanted = (keys[:, None] + delta[None, :]).reshape(-1)
    position = torch.searchsorted(sorted_keys, wanted).clamp(max=keys.numel() - 1)
    hit = sorted_keys[position] == wanted
    row = torch.where(hit, order[position], torch.full_like(position, sentinel))
    return row.view(coords.shape[0], offsets.shape[0])
