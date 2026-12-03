"""CPU implementation of the three flex_gemm ops pi4 uses.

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

Two implementations are kept on purpose:

``*_ref``  the straightforward Python/dict version, validated against the real
           library (max_abs_err = 0) and kept as the oracle;
(default)  a vectorised torch version (voxel keys + ``searchsorted`` /
           ``scatter_add``), ~2 orders of magnitude faster on a 512x288 store,
           which is what makes a full-resolution baseline run possible at all.

``validate_sparse_gemm.py`` and ``tools/check_index_equivalence.py`` assert the
two agree.
"""

from __future__ import annotations

import itertools

import torch
from torch import nn

# coordinate strides: (batch, s1, s2, s3) packed into one int64 key, so that a
# neighbour is just ``key + delta`` with no carry (each dim stays in range).
SHIFTS = (1 << 48, 1 << 32, 1 << 16, 1)


def make_offsets(kernel_size=(3, 3, 3), dilation=(1, 1, 1)):
    """Same enumeration as flex_gemm.ops.utils.make_conv_kernel_delta."""
    spatial = [
        range(-(k // 2) * d, (k // 2 + 1) * d, d)
        for k, d in zip(kernel_size, dilation)
    ]
    return torch.tensor(list(itertools.product(*spatial)), dtype=torch.int64)


def _keys(coords, shifts):
    """Pack an (N, 4) integer coord array into (N,) int64 keys."""
    coords = coords.to(torch.int64)
    return (coords * torch.tensor(shifts[: coords.shape[1]], dtype=torch.int64)).sum(1)


# --------------------------------------------------------------------------- #
# reference (slow, kept as the oracle)
# --------------------------------------------------------------------------- #


def neighbour_index_ref(coords, kernel_size=(3, 3, 3), dilation=(1, 1, 1), sentinel=-1):
    offsets = make_offsets(kernel_size, dilation).to(coords.device)
    batch_dims = coords.shape[1] - offsets.shape[1]
    full = torch.zeros((offsets.shape[0], coords.shape[1]), dtype=torch.int64)
    full[:, batch_dims:] = offsets

    keys = {tuple(row.tolist()): i for i, row in enumerate(coords)}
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


# --------------------------------------------------------------------------- #
# vectorised implementations
# --------------------------------------------------------------------------- #


def neighbour_index(coords, kernel_size=(3, 3, 3), dilation=(1, 1, 1), sentinel=-1):
    """(N, V) row indices of each voxel's neighbours, ``sentinel`` when absent."""
    coords = coords.to(torch.int64)
    n = coords.shape[0]
    offsets = make_offsets(kernel_size, dilation)                  # (V, 3)
    batch_dims = coords.shape[1] - offsets.shape[1]
    shifts = [0] * batch_dims + list(SHIFTS[-offsets.shape[1]:])

    keys = _keys(coords, shifts)                                   # (N,)
    order = torch.argsort(keys)
    sorted_keys = keys[order]

    deltas = (offsets * torch.tensor(shifts[batch_dims:], dtype=torch.int64)).sum(1)
    wanted = (keys[:, None] + deltas[None, :]).reshape(-1)          # (N*V,)
    position = torch.searchsorted(sorted_keys, wanted).clamp(max=n - 1)
    hit = sorted_keys[position] == wanted
    index = torch.where(hit, order[position], torch.full_like(position, sentinel))
    return index.view(n, offsets.shape[0])


def sparse_pool(feats, coords, kernel_size=2, stride=None, reduce="mean"):
    """Strided sparse pooling; returns (feats, coords) with coords deduplicated."""
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * (coords.shape[1] - 1)
    if stride is None:
        stride = kernel_size
    elif isinstance(stride, int):
        stride = (stride,) * len(kernel_size)
    batch_dims = coords.shape[1] - len(kernel_size)

    coords_i = coords.to(torch.int64)
    stride_t = torch.tensor(stride, dtype=torch.int64)
    pooled = torch.cat(
        (coords_i[:, :batch_dims], coords_i[:, batch_dims:] // stride_t), dim=1
    )
    keys = _keys(pooled, SHIFTS)
    unique_keys, inverse = torch.unique(keys, return_inverse=True)
    groups = unique_keys.shape[0]

    order = torch.argsort(inverse)
    first = order[torch.searchsorted(inverse[order], torch.arange(groups))]
    out_coords = pooled[first]

    if reduce == "sum" or reduce == "mean":
        summed = torch.zeros(
            (groups, feats.shape[1]), dtype=feats.dtype, device=feats.device
        ).index_add_(0, inverse, feats)
        if reduce == "sum":
            values = summed
        else:
            counts = torch.zeros(groups, dtype=feats.dtype, device=feats.device)
            counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=feats.dtype))
            values = summed / counts[:, None]
    elif reduce == "max":
        values = torch.full(
            (groups, feats.shape[1]), float("-inf"), dtype=feats.dtype, device=feats.device
        )
        values.scatter_reduce_(0, inverse[:, None].expand_as(feats), feats, reduce="amax")
    else:
        raise ValueError(f"unsupported reduce {reduce!r}")
    return values, out_coords.to(coords.dtype)


def sparse_upsample(feats, coords, output_coords, scale=2):
    """Nearest upsample: an output voxel copies ``floor(coord / scale)``'s parent."""
    coords_i = coords.to(torch.int64)
    out_i = output_coords.to(torch.int64)
    batch_dims = coords.shape[1] - 3
    scale_t = torch.tensor((scale,) * 3, dtype=torch.int64)

    parent = torch.cat(
        (out_i[:, :batch_dims], out_i[:, batch_dims:] // scale_t), dim=1
    )
    parent_keys = _keys(parent, SHIFTS)
    keys = _keys(coords_i, SHIFTS)
    order = torch.argsort(keys)
    sorted_keys = keys[order]

    position = torch.searchsorted(sorted_keys, parent_keys).clamp(max=keys.shape[0] - 1)
    hit = sorted_keys[position] == parent_keys
    if not bool(hit.all()):
        missing = int((~hit).sum())
        raise KeyError(f"{missing} upsampled voxels have no parent in the coarse grid")
    return feats[order[position]]


def submanifold_conv(feats, coords, weight, bias=None, kernel_size=(3, 3, 3),
                     dilation=(1, 1, 1)):
    """(N,Ci), (N,B+3) -> (N,Co); weight (Co,K1,K2,K3,Ci)."""
    index = neighbour_index(coords, kernel_size, dilation)          # (N, V)
    v = index.shape[1]
    ci = feats.shape[1]
    gathered = feats.index_select(0, index.reshape(-1).clamp_min(0))
    gathered = gathered.masked_fill((index == -1).reshape(-1, 1), 0.0)
    im2col = gathered.reshape(coords.shape[0], v * ci)
    weight_mat = weight.reshape(weight.shape[0], v * ci).transpose(0, 1)
    if bias is None:
        return torch.matmul(im2col, weight_mat)
    return torch.addmm(bias, im2col, weight_mat)


# --------------------------------------------------------------------------- #
# nn.Module wrappers mirroring the flex_gemm API pi4 calls
# --------------------------------------------------------------------------- #


class _Cache:
    """Stand-in for flex_gemm's NeighborCache.

    pi4 threads a cache through conv/pool/upsample and indexes it as
    ``down_cache.T`` for the up path.  This CPU implementation recomputes the
    neighbour index on demand, so the cache only has to exist and support
    ``.T``.
    """

    @property
    def T(self):
        return self


class SubmanifoldConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1,
                 bias=True, algorithm=None, allow_tf32=None):
        super().__init__()
        kernel = (kernel_size,) * 3 if isinstance(kernel_size, int) else tuple(kernel_size)
        self.kernel_size = kernel
        self.dilation = (dilation,) * 3 if isinstance(dilation, int) else tuple(dilation)
        self.weight = nn.Parameter(torch.empty(out_channels, *kernel, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        bound = 1.0 / (in_channels * kernel[0] * kernel[1] * kernel[2]) ** 0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, feats, coords, shape, neighbor_cache=None):
        out = submanifold_conv(
            feats, coords, self.weight, self.bias, self.kernel_size, self.dilation
        )
        return out, neighbor_cache


class SparsePool3d(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0, reduce="mean"):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.reduce = reduce

    def forward(self, feats, coords, shape, output_coords=None, output_shape=None,
                neighbor_cache=None):
        pooled, out_coords = sparse_pool(
            feats, coords, self.kernel_size, self.stride, self.reduce
        )
        return pooled, out_coords, output_shape, _Cache()


class SparseUpsample3d(nn.Module):
    def __init__(self, scale_factor, mode="nearest"):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, feats, coords, shape, output_coords=None, output_shape=None,
                neighbor_cache=None):
        return (
            sparse_upsample(feats, coords, output_coords, self.scale_factor),
            output_coords,
            output_shape,
            neighbor_cache,
        )
