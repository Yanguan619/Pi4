"""Sparse 3-D layers over the torch kernels -- the three ``pi4`` imports.

Weight layout, call signature and cache plumbing match upstream
``flex_gemm.nn`` so checkpoints load unchanged; the inside is
``index_select`` + ``matmul`` instead of Triton index-GEMM.
"""

import torch
from torch import nn

from . import hash, spconv

__all__ = [
    "SubmanifoldConv3d",
    "SparsePool3d",
    "SparseUpsample3d",
    "submanifold_conv",
    "sparse_pool",
    "sparse_upsample",
]

#: rows per matmul.  A row of im2col is ``prod(kernel) * C`` floats -- 55 KB at
#: 3x3x3 / 512 channels -- so at full resolution (some 1.5e5 voxels) one
#: unchunked GEMM would ask for gigabytes.
CHUNK_ROWS = 8192


def submanifold_conv(feats, coords, weight, bias=None, kernel_size=(3, 3, 3),
                     dilation=(1, 1, 1), index=None, max_rows=CHUNK_ROWS):
    """``(N, Ci)``, ``(N, B+3)``, ``(Co, K1, K2, K3, Ci)`` -> ``(N, Co)``.

    Missing neighbours are gathered as row 0 and zeroed, then one GEMM per
    chunk of rows against ``weight`` flattened to ``(V*Ci, Co)``.
    """
    if index is None:
        index = spconv.submanifold_neighbour_map(coords, kernel_size, dilation)
    out_channels = weight.shape[0]
    if index.shape[0] == 0:
        return feats.new_zeros((0, out_channels))

    taps = index.shape[1]
    weight_matrix = weight.reshape(out_channels, taps * feats.shape[1]).transpose(0, 1)
    rows = index.shape[0] if max_rows is None else max_rows
    outputs = []
    for start in range(0, index.shape[0], rows):
        block = index[start:start + rows]
        gathered = feats.index_select(0, block.reshape(-1).clamp_min(0))
        gathered = gathered.masked_fill((block == -1).reshape(-1, 1), 0.0)
        im2col = gathered.reshape(block.shape[0], taps * feats.shape[1])
        if bias is not None and bias.dtype == im2col.dtype:
            outputs.append(torch.addmm(bias, im2col, weight_matrix))
            continue
        # mixed dtypes (e.g. fp32 bias over an fp16 GEMM): addmm refuses, + promotes
        product = torch.matmul(im2col, weight_matrix)
        outputs.append(product if bias is None else product + bias)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def sparse_pool(feats, coords, kernel_size=2, stride=None, reduce="mean"):
    """Strided sparse pooling; ``(feats, coords)`` with coords deduplicated.

    Each output voxel is one bucket of ``coord // stride``; ``mean`` divides by
    the number of *existing* contributors, not by ``prod(kernel_size)``.
    """
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * (coords.shape[1] - 1)
    if stride is None:
        stride = kernel_size
    elif isinstance(stride, int):
        stride = (stride,) * len(kernel_size)
    batch_dims = coords.shape[1] - len(kernel_size)

    coords_i = coords.to(torch.int64)
    stride_t = torch.tensor(stride, dtype=torch.int64, device=coords.device)
    pooled = torch.cat(
        (coords_i[:, :batch_dims], coords_i[:, batch_dims:] // stride_t), dim=1
    )
    unique_keys, inverse = torch.unique(hash.pack_coords(pooled), return_inverse=True)
    groups = unique_keys.shape[0]

    order = torch.argsort(inverse)
    first = order[
        torch.searchsorted(inverse[order], torch.arange(groups, device=inverse.device))
    ]
    out_coords = pooled[first]

    if reduce in ("sum", "mean"):
        summed = feats.new_zeros((groups, feats.shape[1])).index_add_(0, inverse, feats)
        if reduce == "sum":
            values = summed
        else:
            counts = feats.new_zeros(groups).index_add_(
                0, inverse, torch.ones_like(inverse, dtype=feats.dtype)
            )
            values = summed / counts[:, None]
    elif reduce == "max":
        values = feats.new_full((groups, feats.shape[1]), float("-inf"))
        values.scatter_reduce_(0, inverse[:, None].expand_as(feats), feats, reduce="amax")
    else:
        raise ValueError(f"unsupported reduce {reduce!r}")
    return values, out_coords.to(coords.dtype)


def sparse_upsample(feats, coords, output_coords, scale=2):
    """Nearest upsample: an output voxel copies ``floor(coord / scale)``'s parent."""
    coords_i = coords.to(torch.int64)
    out_i = output_coords.to(torch.int64)
    batch_dims = coords.shape[1] - 3
    scale_t = torch.tensor((scale,) * 3, dtype=torch.int64, device=out_i.device)

    parent = torch.cat((out_i[:, :batch_dims], out_i[:, batch_dims:] // scale_t), dim=1)
    table = hash.HashMap(hash.pack_coords(coords_i))
    rows = table.lookup(hash.pack_coords(parent))
    hit = rows >= 0
    if not bool(hit.all()):
        raise KeyError(f"{int((~hit).sum())} upsampled voxels have no parent voxel")
    return feats[rows]


class _NeighbourCache:
    """One neighbour map, plus the coordinates it was built for.

    ``pi4`` threads this through ``conv1 -> conv2`` (same coordinates) and then
    reads ``down_cache.T`` on the up path.  Transposing the cache describes the
    same neighbour map, so ``.T`` is the cache itself.
    """

    def __init__(self, coords, index=None):
        self.coords = coords
        self.index = index

    @property
    def T(self):
        return self


class SubmanifoldConv3d(nn.Module):
    """Submanifold 3-D convolution: output coordinates == input coordinates.

    ``algorithm`` / ``allow_tf32`` are accepted for signature compatibility and
    ignored -- there is one implementation, a chunked im2col GEMM.
    """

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
        cache = neighbor_cache
        index = cache.index if cache is not None and cache.coords is coords else None
        out = submanifold_conv(
            feats, coords, self.weight, self.bias, self.kernel_size, self.dilation,
            index=index,
        )
        return out, _NeighbourCache(coords, index)


class SparsePool3d(nn.Module):
    def __init__(self, kernel_size, stride=None, reduce="mean"):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.reduce = reduce

    def forward(self, feats, coords, shape, output_coords=None, output_shape=None,
                neighbor_cache=None):
        pooled, out_coords = sparse_pool(feats, coords, self.kernel_size,
                                         self.stride, self.reduce)
        return pooled, out_coords, output_shape, _NeighbourCache(out_coords)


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
