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

from npu_om.sparse.flex_gemm_cpu import SubmanifoldConv3d, neighbour_index

ROWS = 8192
TABLE_ROWS = 16384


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

        index = neighbour_index(coords, self.base.kernel_size, self.base.dilation)
        index = index.numpy().astype(np.int64)
        index[index < 0] = self.table_rows - 1          # missing -> zero row

        table = np.zeros((self.table_rows, self.columns), dtype=self.np_dtype)
        table[:n] = feats.detach().numpy().astype(self.np_dtype)

        outputs = []
        for start in range(0, n, self.rows):
            stop = min(start + self.rows, n)
            block = np.full((self.rows, 27), self.table_rows - 1, dtype=np.int32)
            block[: stop - start] = index[start:stop]
            result = self.session.run(
                [table, block.reshape(-1)], [(self.np_dtype, (self.rows, self.columns))]
            )[0]
            outputs.append(result[: stop - start])
            self.calls += 1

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
