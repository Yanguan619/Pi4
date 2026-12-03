"""Torch-native stand-in for ``kernels/cuda/hash``.

The CUDA side is an in-place open-addressing table mutated with ``atomicCAS``
linear probing, which cannot be mirrored tensor-for-tensor.  What the ops
actually need is a "key -> row" map, so this builds one sorted table once and
answers every query with ``searchsorted``: same results, ``O(N log N)`` build,
no device atomics.

``shortcut:`` a key packs four coordinates into 16 bits each (grids up to 65535
per dimension); widen :data:`SHIFTS` if a caller ever exceeds that.
"""

import torch

#: (batch, s1, s2, s3) fields of a packed key, most significant first.
SHIFTS = (1 << 48, 1 << 32, 1 << 16, 1)

__all__ = ["SHIFTS", "HashMap", "flat_keys", "pack_coords"]


def pack_coords(coords, shifts=SHIFTS):
    """``(N, K)`` integer coords -> ``(N,)`` int64 keys, one field per column."""
    coords = coords.to(torch.int64)
    weight = torch.tensor(
        shifts[: coords.shape[1]], dtype=torch.int64, device=coords.device
    )
    return (coords * weight).sum(1)


def flat_keys(coords, W, H, D):
    """Row-major flat voxel index: ``b*W*H*D + x*H*D + y*D + z``.

    The key layout the CUDA grid-sample path inserts (``serialize_mode = 0``,
    "bxyz").
    """
    b, x, y, z = (coords[:, i].to(torch.int64) for i in range(4))
    return ((b * W + x) * H + y) * D + z


class HashMap:
    """Immutable key -> row table.

    A duplicate key keeps its *first* row.  The CUDA kernel keeps whichever
    thread wins the CAS, so the two only disagree on malformed input (callers
    feed unique coordinates).
    """

    def __init__(self, keys):
        keys = keys.reshape(-1).to(torch.int64)
        if keys.numel() == 0:
            self.keys = keys
            self.values = keys
            return
        order = torch.argsort(keys, stable=True)
        unique, counts = torch.unique_consecutive(keys[order], return_counts=True)
        self.keys = unique
        # equal keys sit in a run of ``order``; stable sort keeps the smallest
        # original row first, so the run start is that row's position.
        self.values = order[torch.cumsum(counts, 0) - counts]

    def __len__(self):
        return self.keys.numel()

    def lookup(self, keys):
        """``(M,)`` keys -> ``(M,)`` int64 rows, ``-1`` where absent."""
        keys = keys.reshape(-1).to(torch.int64)
        if self.keys.numel() == 0:
            return torch.full_like(keys, -1)
        position = torch.searchsorted(self.keys, keys).clamp(max=self.keys.numel() - 1)
        hit = self.keys[position] == keys
        return torch.where(hit, self.values[position], torch.full_like(position, -1))
