"""Slow reference for the three flex_gemm ops ``pi4`` uses, plus the bridge.

The production implementation now lives in ``flex_gemm.kernels.torch`` (torch
mirrors of ``kernels/cuda``); this module keeps the deliberate slow versions --
plain Python dicts and loops -- as the oracle they are checked against, and
re-exports the fast path under the names the npu_om tools already use.

Semantics come from the pinned upstream source (commit ``b2fadb2``):

* weight layout ``(C_out, K1, K2, K3, C_in)`` -- kernel dims *before* channels
  (``flex_gemm/nn/submanifold_conv.py`` L80-82);
* neighbour enumeration is ``itertools.product`` C-order over
  ``range(-(k//2)*d, (k//2+1)*d, d)`` (``ops/utils.py`` L73-82);
* missing neighbours are ``-1``, gathered with ``clamp_min(0)`` and zeroed
  (``ops/spconv/functions.py`` L95-98), then ``addmm(bias, im2col, W.T)``;
* pooling mean divides by the number of *existing* contributors
  (``ops/index_segment_reduce.py`` L10);
* nearest upsample maps an output coord to ``floor(coord / scale)``.

``npu_om/tools/check_index_equivalence.py`` asserts the two agree.
"""

from __future__ import annotations

import torch

from flex_gemm_npu.kernels.torch import submanifold_conv
from flex_gemm_npu.kernels.torch.nn import (
    SparsePool3d,
    SparseUpsample3d,
    SubmanifoldConv3d,
    sparse_pool,
    sparse_upsample,
)
from flex_gemm_npu.kernels.torch.spconv import make_kernel_delta as make_offsets
from flex_gemm_npu.kernels.torch.spconv import submanifold_neighbour_map as neighbour_index

__all__ = [
    "SparsePool3d",
    "SparseUpsample3d",
    "SubmanifoldConv3d",
    "make_offsets",
    "neighbour_index",
    "neighbour_index_ref",
    "sparse_pool",
    "sparse_pool_ref",
    "sparse_upsample",
    "sparse_upsample_ref",
    "submanifold_conv",
]


def neighbour_index_ref(coords, kernel_size=(3, 3, 3), dilation=(1, 1, 1), sentinel=-1):
    offsets = make_offsets(kernel_size, dilation).to(coords.device)
    batch_dims = coords.shape[1] - offsets.shape[1]
    full = torch.zeros((offsets.shape[0], coords.shape[1]), dtype=torch.int64)
    full[:, batch_dims:] = offsets

    keys = {tuple(row): i for i, row in enumerate(coords.tolist())}
    index = torch.full((coords.shape[0], offsets.shape[0]), sentinel, dtype=torch.int64)
    for i, base in enumerate(coords.tolist()):
        row = index[i]
        for j, delta in enumerate(full.tolist()):
            hit = keys.get(tuple(b + d for b, d in zip(base, delta)))
            if hit is not None:
                row[j] = hit
    return index


def sparse_pool_ref(feats, coords, kernel_size=2, stride=None, reduce="mean"):
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * (coords.shape[1] - 1)
    if stride is None:
        stride = kernel_size
    elif isinstance(stride, int):
        stride = (stride,) * len(kernel_size)
    batch_dims = coords.shape[1] - len(kernel_size)

    stride_t = torch.tensor(stride, dtype=torch.int64)
    out_spatial = (coords[:, batch_dims:].long() // stride_t).tolist()
    buckets = {}
    for i, (prefix, cell) in enumerate(
        zip(coords[:, :batch_dims].tolist(), out_spatial)
    ):
        buckets.setdefault((tuple(prefix), tuple(cell)), []).append(i)

    out_coords, values = [], []
    for key in sorted(buckets):
        rows = buckets[key]
        stacked = feats[rows]
        if reduce == "mean":
            value = stacked.mean(dim=0)
        elif reduce == "sum":
            value = stacked.sum(dim=0)
        elif reduce == "max":
            value = stacked.max(dim=0).values
        else:
            raise ValueError(f"unsupported reduce {reduce!r}")
        out_coords.append(list(key[0]) + list(key[1]))
        values.append(value)
    return torch.stack(values), torch.tensor(out_coords, dtype=coords.dtype)


def sparse_upsample_ref(feats, coords, output_coords, scale=2):
    batch_dims = coords.shape[1] - 3
    keys = {}
    for i, (prefix, cell) in enumerate(
        zip(coords[:, :batch_dims].tolist(), coords[:, batch_dims:].tolist())
    ):
        keys[(tuple(prefix), tuple(cell))] = i
    index = []
    for row in output_coords.tolist():
        parent = tuple(v // scale for v in row[batch_dims:])
        index.append(keys[(tuple(row[:batch_dims]), parent)])
    return feats[torch.tensor(index, dtype=torch.int64)]
