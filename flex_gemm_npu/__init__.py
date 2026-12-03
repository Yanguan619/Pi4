"""``flex_gemm`` with a torch-native kernel backend, for the NPU port.

Only what ``pi4`` uses is here: the three sparse 3-D layers in ``nn`` and the
torch mirrors of upstream ``kernels/cuda`` underneath them.  The real package
(Triton kernels + the CUDA extension) lives in the pinned upstream checkout
under ``.ref/FlexGEMM``; this one exists so the sparse refinement runs with
nothing but ``torch`` -- on CPU, NPU or CUDA alike.

The name is deliberately *not* ``flex_gemm``: upstream must stay importable on
a CUDA box, so ``pi4``'s ``from flex_gemm.nn import ...`` is bridged at runtime
(``npu_om.common.model_setup.install_flex_gemm_stub``) instead of shadowed by a
directory that wins for any cwd.

``config`` is intentionally absent: none of the torch kernels read the
autotune / algorithm switches it holds.
"""

from . import kernels
from . import nn

__all__ = ["kernels", "nn"]
