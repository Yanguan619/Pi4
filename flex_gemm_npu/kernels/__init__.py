"""Kernel backends.

``torch`` is the only backend here.  The upstream package additionally has
``cuda`` (a compiled extension, requires nvcc) and ``triton`` (requires
``triton``); neither exists on the NPU box, so this package has no fallback
chain and no autotuning -- just the torch mirror.
"""

from . import torch
from .torch import *

__all__ = list(torch.__all__)
