"""Route ``SubmanifoldConv3d`` through the compiled OM GEMM.

This is the shape docs/npu-ada describes for the sparse stage: the CPU builds
the voxel row-index table, one device call per 8192-row block does
``Gather -> Reshape -> MatMul`` in fp16, and the bias comes back on the CPU in
fp32 (``addmm``'s bias term is not in the graph).

The graph is compiled for ``rows`` output rows and a ``table_rows`` feature
table; a call whose voxel count exceeds ``rows`` is split into blocks, and
missing neighbours are routed to the trailing zero row of the table.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from npu_om.sparse.flex_gemm_torch import SubmanifoldConv3d, neighbour_index

ROWS = 8192
TABLE_ROWS = 16384

#: neighbour-index cache.  pi4 calls conv1 and conv2 with the *same* coords
#: tensor inside one SparseResidual, so keying on the tensor's data pointer
#: turns 2 builds into 1.  Bounded so it cannot grow across frames.
_INDEX_CACHE = {}
_INDEX_CACHE_LIMIT = 16


def _cached_index(coords, kernel_size, dilation):
    """Reuse the neighbour index for an identical coords tensor.

    The cache value **holds a reference to the coords tensor**: keying on
    ``data_ptr()`` alone is wrong, because the allocator recycles addresses and
    a freed tensor's pointer gets reused by unrelated coordinates -- which
    silently produced a slightly different depth map (1.444-1.735 instead of
    1.442-1.731).  Holding the reference keeps the identity unique.
    """
    key = (coords.data_ptr(), tuple(coords.shape), kernel_size, dilation)
    hit = _INDEX_CACHE.get(key)
    if hit is not None:
        return hit
    index = neighbour_index(coords, kernel_size, dilation)
    if len(_INDEX_CACHE) >= _INDEX_CACHE_LIMIT:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = index
    _INDEX_CACHE[("_pin", key)] = coords        # pin the tensor
    return index

#: phase accumulators (seconds) for profiling; enabled via ``enable_profile()``
PROFILE = {"index": 0.0, "alloc_fill": 0.0, "h2d": 0.0, "execute": 0.0, "calls": 0}


def enable_profile():
    """Turn on per-phase accounting inside :meth:`OMConv.forward`."""
    import time

    PROFILE["_clock"] = time.perf_counter
    return PROFILE


def _tick():
    clock = PROFILE.get("_clock")
    return clock() if clock else 0.0


class OMConv(nn.Module):
    """Wraps a ``SubmanifoldConv3d`` and executes its GEMM on the device."""

    def __init__(self, base: SubmanifoldConv3d, session, rows=ROWS, table_rows=TABLE_ROWS,
                 dtype="fp16"):
        super().__init__()
        self.base = base
        self.session = session
        self.rows = rows
        self.table_rows = table_rows
        self.columns = base.weight.shape[-1]
        self.calls = 0
        self.np_dtype = np.float16 if dtype == "fp16" else np.float32

    def forward(self, feats, coords, shape, neighbor_cache=None):
        n = feats.shape[0]
        if n >= self.table_rows:
            raise ValueError(
                f"{n} voxels do not fit in a {self.table_rows}-row table "
                "(one row is reserved for the zero neighbour)"
            )

        t0 = _tick()
        index = _cached_index(coords, self.base.kernel_size, self.base.dilation)
        index = index.numpy().astype(np.int64)
        index[index < 0] = self.table_rows - 1          # missing -> zero row
        t1 = _tick()
        PROFILE["index"] += t1 - t0

        table = np.zeros((self.table_rows, self.columns), dtype=self.np_dtype)
        table[:n] = feats.detach().numpy().astype(self.np_dtype)
        t2 = _tick()
        PROFILE["alloc_fill"] += t2 - t1

        outputs = []
        h2d = execute = 0.0
        for start in range(0, n, self.rows):
            stop = min(start + self.rows, n)
            block = np.full((self.rows, 27), self.table_rows - 1, dtype=np.int32)
            block[: stop - start] = index[start:stop]
            tick = _tick()
            # the table is identical for every chunk of this conv: upload once
            result = self.session.run(
                [table, block.reshape(-1)],
                [(self.np_dtype, (self.rows, self.columns))],
                skip_upload=() if start == 0 else (0,),
            )[0]
            spent = _tick() - tick
            # split host->device of the table (~307 MB at c=512 fp32) from execute
            bytes_moved = table.nbytes + block.nbytes
            assumed_bw = 3.0e9
            moved = bytes_moved / assumed_bw
            h2d += min(moved, spent)
            execute += max(spent - moved, 0.0)
            outputs.append(result[: stop - start])
            self.calls += 1
        PROFILE["h2d"] += h2d
        PROFILE["execute"] += execute

        out = torch.from_numpy(np.concatenate(outputs, axis=0)).float()
        if self.base.bias is not None:
            out = out + self.base.bias.detach()
        return out, neighbor_cache


def install_om_convs(model, sessions, rows=ROWS, table_rows=TABLE_ROWS, dtype="fp16"):
    """Replace every depth_refiner conv with an OM-backed one, in place.

    ``rows`` / ``table_rows`` must match the shapes the .om graphs were built
    with (a 512x288 store needs 147,456 voxels at the finest level).
    """
    # snapshot first: OMConv keeps the original conv as ``.base``, so
    # replacing while walking would wrap the wrapper
    targets = []
    for module in model.depth_refiner.modules():
        for name, child in module.named_children():
            if isinstance(child, SubmanifoldConv3d):
                targets.append((module, name, child))

    for module, name, child in targets:
        channels = child.weight.shape[-1]
        session = sessions.get(channels)
        if session is None:
            raise KeyError(f"no OM session for {channels} channels")
        setattr(module, name, OMConv(
            child, session, rows=rows, table_rows=table_rows, dtype=dtype
        ))
    return len(targets)
