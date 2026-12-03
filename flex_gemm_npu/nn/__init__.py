"""Sparse 3-D layers, backed by the torch kernels.

Same names, weight layout and call signature as the upstream ``flex_gemm.nn``
modules, so upstream checkpoints load unchanged.
"""

from ..kernels.torch.nn import SparsePool3d, SparseUpsample3d, SubmanifoldConv3d

__all__ = ["SparsePool3d", "SparseUpsample3d", "SubmanifoldConv3d"]
