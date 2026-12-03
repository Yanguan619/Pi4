"""Build the sparse-conv GEMM ONNX by hand + compile it.

``torch.onnx.export`` has to materialise the gathered tensor
``(rows*27, C)`` while tracing, which becomes 226 MB at C=512 and dominates
the build time.  The graph is only three nodes, so it is written directly with
``onnx.helper`` -- no tracing, no constant folding, seconds instead of minutes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

V = 27


def build(path, weight_v, rows, cols, table_rows, dtype="fp16"):
    proto = TensorProto.FLOAT16 if dtype == "fp16" else TensorProto.FLOAT
    np_dtype = np.float16 if dtype == "fp16" else np.float32

    weight = np.ascontiguousarray(weight_v.astype(np_dtype))
    nodes = [
        helper.make_node("Gather", ["feat", "idx"], ["gathered"], axis=0, name="gather"),
        helper.make_node(
            "Reshape",
            ["gathered", "shape_const"],
            ["im2col"],
            name="reshape",
        ),
        helper.make_node("MatMul", ["im2col", "weight"], ["out"], name="gemm"),
    ]
    initializers = [
        numpy_helper.from_array(weight, "weight"),
        numpy_helper.from_array(np.array([rows, V * cols], dtype=np.int64), "shape_const"),
    ]
    graph = helper.make_graph(
        nodes,
        "sparse_gemm",
        [
            helper.make_tensor_value_info("feat", proto, [table_rows, cols]),
            helper.make_tensor_value_info("idx", TensorProto.INT32, [rows * V]),
        ],
        [helper.make_tensor_value_info("out", proto, [rows, cols])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    print(f"[onnx] {path} rows={rows} cols={cols} table={table_rows} "
          f"weight={tuple(weight.shape)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--table-rows", type=int, default=16384)
    parser.add_argument("--channels", default="all")
    parser.add_argument("--soc", default="Ascend310P1")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"],
                        help="fp32 keeps the cube in fp32 (must_keep_origin_dtype)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    channels = (
        (32, 64, 128, 256, 512)
        if args.channels == "all"
        else tuple(int(c) for c in args.channels.split(","))
    )

    for c in channels:
        tag = f"sparse_gemm_c{c}" if args.dtype == "fp16" else f"sparse_gemm_c{c}_fp32"
        onnx_path = outdir / f"{tag}.onnx"
        rng = np.random.default_rng(0)
        weight_v = (rng.standard_normal((V * c, c)) / np.sqrt(V * c)).astype(np.float32)
        build(onnx_path, weight_v, args.rows, c, args.table_rows, dtype=args.dtype)
        om = outdir / tag
        proc = subprocess.run(
            ["atc", f"--model={onnx_path}", "--framework=5", f"--output={om}",
             f"--soc_version={args.soc}",
             "--precision_mode=must_keep_origin_dtype", "--log=error"],
            capture_output=True, text=True,
        )
        ok = proc.returncode == 0 and Path(str(om) + ".om").is_file()
        print(f"[atc] {tag}: ok={ok}")
        if not ok:
            print((proc.stdout or "")[-1000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
