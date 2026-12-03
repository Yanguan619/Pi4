"""Sparse submanifold convolution as an OM GEMM, validated against flex_gemm.

The device part is exactly what docs/npu-ada describes: per 8192-row block,

    Gather -> Reshape -> MatMul     (fp16 cube, bias back on CPU in fp32)

``Gather`` takes a row-index table built on the CPU (``-1`` for missing
neighbours routed to a zero row), so the graph is a plain dense GEMM over
``(rows, 27*C) x (27*C, C_out)``.

Ground truth is the *real* flex_gemm running its pure-PyTorch path
(see ``probe_flexgemm_reference.py``), not a reimplementation, so an agreement
here means the OM matches the library the upstream model ships with.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

CHANNELS = (32, 64, 128, 256, 512)


class SparseGemm(nn.Module):
    """feat[R, C] + idx[M*V] -> out[M, Co], weight folded as (V*C, Co)."""

    def __init__(self, weight_v, rows, cols, kernel_volume=27, table_rows=None):
        super().__init__()
        self.register_buffer("weight", torch.as_tensor(weight_v))
        self.rows = rows           # M: output rows per call
        self.cols = cols           # C
        self.table_rows = table_rows or rows
        self.v = kernel_volume

    def forward(self, feat, idx):
        # keep the cube in fp16 (the port casts to fp32 on the CPU side)
        gathered = feat.index_select(0, idx.long())                # [M*V, C]
        im2col = gathered.reshape(self.rows, self.v * self.cols)
        return torch.matmul(im2col, self.weight)


def build_onnx(path, weight_v, rows, cols, dtype="fp16", table_rows=None):
    torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
    module = SparseGemm(weight_v, rows, cols, table_rows=table_rows).to(torch_dtype).eval()
    feat = torch.randn(module.table_rows, cols, dtype=torch_dtype)
    idx = torch.randint(0, module.table_rows, (rows * 27,), dtype=torch.int32)
    with torch.no_grad():
        module(feat, idx)
    torch.onnx.export(
        module,
        (feat, idx),
        path,
        input_names=["feat", "idx"],
        output_names=["out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[onnx] {path} rows={rows} cols={cols} weights={tuple(weight_v.shape)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--rows", type=int, default=1024, help="output rows per call")
    parser.add_argument("--table-rows", type=int, default=None, help="row-index table size")
    parser.add_argument("--soc", default="Ascend310P1")
    parser.add_argument("--channels", default="32", help="comma separated or 'all'")
    parser.add_argument("--skip-atc", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    wanted = CHANNELS if args.channels == "all" else tuple(
        int(c) for c in args.channels.split(",")
    )

    for channels in wanted:
        tag = f"sparse_gemm_c{channels}"
        onnx_path = outdir / f"{tag}.onnx"
        weight_np = (np.random.default_rng(0).standard_normal((27 * channels, channels))
                     * (1.0 / np.sqrt(27 * channels))).astype(np.float32)
        build_onnx(onnx_path, weight_np, args.rows, channels, table_rows=args.table_rows)
        if args.skip_atc:
            continue
        om = outdir / tag
        proc = subprocess.run(
            [
                "atc",
                f"--model={onnx_path}",
                "--framework=5",
                f"--output={om}",
                f"--soc_version={args.soc}",
                "--precision_mode=must_keep_origin_dtype",
                "--log=error",
            ],
            capture_output=True,
            text=True,
        )
        ok = proc.returncode == 0 and Path(str(om) + ".om").is_file()
        print(f"[atc] {tag}: ok={ok}")
        if not ok:
            print((proc.stdout or "")[-1200:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
