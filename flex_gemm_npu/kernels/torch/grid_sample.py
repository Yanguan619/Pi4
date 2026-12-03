"""Torch-native stand-in for ``kernels/cuda/grid_sample``.

The CUDA kernels are unused by the Python package (only the Triton lookups are
wired into ``ops/sample/grid_sample.py``), and the two disagree on where a voxel
sits: CUDA uses ``floor(q - 0.5)`` (pixel-centre), Triton documents "voxel ``i``
is centred at integer ``i``" (``lo = floor(q)``, ``frac = q - lo``).  This
follows the documented Triton convention, so ``q = i.float()`` round-trips
exactly to row ``i``.

The hashmap lookup becomes :class:`flex_gemm_npu.kernels.torch.hash.HashMap`; absent
indices are ``int32 -1`` rather than the CUDA ``uint32 0xffffffff``.
"""

import torch

from . import hash

__all__ = [
    "grid_sample_nearest_neighbour_map",
    "grid_sample_trilinear_neighbour_map_weight",
]


def _flat_key(batch, x, y, z, W, H, D):
    return ((batch * W + x) * H + y) * D + z


def grid_sample_nearest_neighbour_map(coords, grid, W, H, D):
    """``(N, 4)`` coords, ``(B, L, 3)`` voxel-space grid -> ``(B, L)`` int32 rows.

    ``-1`` where the query rounds outside the volume or onto an empty voxel.
    """
    table = hash.HashMap(hash.flat_keys(coords, W, H, D))
    B, L = grid.shape[0], grid.shape[1]
    query = grid.reshape(-1, 3)
    batch = torch.arange(B, device=grid.device).repeat_interleave(L)
    x, y, z = (torch.floor(query[:, i] + 0.5).to(torch.int64) for i in range(3))
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < D)
    found = table.lookup(_flat_key(batch, x, y, z, W, H, D))
    return torch.where(inside, found, torch.full_like(found, -1)).view(B, L).to(torch.int32)


def grid_sample_trilinear_neighbour_map_weight(coords, grid, W, H, D):
    """``(B, L, 3)`` voxel-space grid -> ``(B, L, 8)`` int32 rows, float32 weights.

    Corner ``v`` takes bit 0 of ``v`` for x, bit 1 for y, bit 2 for z, and its
    weight is the product of ``frac`` where that bit is set and ``1 - frac``
    where it is not.  Misses get index ``-1`` and weight ``0``; the weights of
    the corners that do exist are renormalized to sum to 1.
    """
    table = hash.HashMap(hash.flat_keys(coords, W, H, D))
    B, L = grid.shape[0], grid.shape[1]
    query = grid.reshape(-1, 3)
    batch = torch.arange(B, device=grid.device).repeat_interleave(L)[:, None]

    lo = torch.floor(query).to(torch.int64)
    frac = query - lo.to(query.dtype)
    bits = torch.tensor(
        [[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)],
        dtype=torch.int64,
        device=grid.device,
    )
    position = lo[:, None, :] + bits[None, :, :]                 # (B*L, 8, 3)
    x, y, z = (position[..., i] for i in range(3))
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < D)
    index = table.lookup(_flat_key(batch, x, y, z, W, H, D)).view(inside.shape)
    valid = inside & (index >= 0)

    take = bits.to(query.dtype)
    weight = (take * frac[:, None, :] + (1 - take) * (1 - frac[:, None, :])).prod(-1)
    weight = weight.masked_fill(~valid, 0.0)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)

    return (
        torch.where(valid, index, torch.full_like(index, -1)).view(B, L, 8).to(torch.int32),
        weight.view(B, L, 8).to(torch.float32),
    )
