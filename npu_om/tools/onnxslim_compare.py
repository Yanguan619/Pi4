"""Measure what onnxslim actually changes on this model's graphs.

The OM pipeline skill requires every ONNX to go through ``auto_optimizer
pipeline`` (which produces ``original / onnxslim / auto_optimizer``) before
ATC.  This port skipped that step entirely, so this tool answers the question
that was never asked: does onnxslim help *these* graphs?

For each input it reports node/initializer counts and file size before/after,
optionally compiles both with ATC (timed) and compares the two OMs' outputs on
the same random input.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx

ACL_DTYPE = {"fp16": np.float16, "fp32": np.float32}


def graph_stats(path):
    model = onnx.load(str(path), load_external_data=False)
    sizes = {t.name: t.data_type for t in model.graph.initializer}
    node_types = {}
    for node in model.graph.node:
        node_types[node.op_type] = node_types.get(node.op_type, 0) + 1
    return {
        "path": str(path),
        "bytes": Path(path).stat().st_size,
        "nodes": len(model.graph.node),
        "initializers": len(model.graph.initializer),
        "op_types": node_types,
        "inputs": [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
                   for i in model.graph.input],
        "outputs": [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
                    for o in model.graph.output],
    }


def slim(src, dst):
    import onnxslim

    start = time.perf_counter()
    try:
        onnxslim.slim(str(src), str(dst))
    except TypeError:
        # older/newer signature: pass the loaded model
        onnxslim.slim(onnx.load(str(src)), output_path=str(dst))
    return time.perf_counter() - start


def compile_om(onnx_path, out_base, soc):
    start = time.perf_counter()
    proc = subprocess.run(
        ["atc", f"--model={onnx_path}", "--framework=5", f"--output={out_base}",
         f"--soc_version={soc}", "--precision_mode=must_keep_origin_dtype",
         "--log=error"],
        capture_output=True, text=True,
    )
    elapsed = time.perf_counter() - start
    om = Path(str(out_base) + ".om")
    ok = proc.returncode == 0 and om.is_file()
    return ok, elapsed, (om.stat().st_size if om.is_file() else 0), (proc.stdout or "")


def run_om(om_path, shape, dtype_name):
    from npu_om.runtime.acl_models import OMSession

    np_dtype = ACL_DTYPE[dtype_name]
    rng = np.random.default_rng(0)
    data = rng.standard_normal(shape).astype(np_dtype)
    session = OMSession(om_path)
    out_specs = []
    for index in range(session.output_num):
        size = session.output_sizes[index]
        out_specs.append((np_dtype, (size // np.dtype(np_dtype).itemsize,)))
    outputs = session.run([data], out_specs)
    session.release()
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--outdir", default="/work/om_slim")
    parser.add_argument("--soc", default="Ascend310P1")
    parser.add_argument("--dtype", default="fp32", choices=list(ACL_DTYPE))
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    src = Path(args.onnx)
    stem = src.stem

    before = graph_stats(src)
    print(f"== {stem} ==")
    print(f"  original : nodes={before['nodes']:5d} inits={before['initializers']:4d} "
          f"size={before['bytes'] / 2**20:8.1f} MiB")

    dst = outdir / f"{stem}.slim.onnx"
    elapsed = slim(src, dst)
    after = graph_stats(dst)
    print(f"  onnxslim : nodes={after['nodes']:5d} inits={after['initializers']:4d} "
          f"size={after['bytes'] / 2**20:8.1f} MiB  ({elapsed:.1f}s)")
    delta = before["bytes"] - after["bytes"]
    print(f"  delta    : {delta / 2**20:+.1f} MiB, "
          f"nodes {after['nodes'] - before['nodes']:+d}")
    removed = {
        op: before["op_types"].get(op, 0) - after["op_types"].get(op, 0)
        for op in before["op_types"]
        if before["op_types"].get(op, 0) != after["op_types"].get(op, 0)
    }
    if removed:
        top = sorted(removed.items(), key=lambda kv: -abs(kv[1]))[:6]
        print(f"  op diff  : {dict(top)}")
    if before["inputs"] != after["inputs"]:
        print(f"  !! IO contract changed: {before['inputs']} -> {after['inputs']}")

    if not args.compile:
        return 0

    shape = [int(v) for v in before["inputs"][0][1]]
    print(f"  input    : {before['inputs'][0][0]} {shape} ({args.dtype})")
    ok_a, t_a, size_a, log_a = compile_om(src, outdir / f"{stem}.orig", args.soc)
    ok_b, t_b, size_b, log_b = compile_om(dst, outdir / f"{stem}.slim", args.soc)
    print(f"  atc orig : ok={ok_a} {t_a:6.1f}s om={size_a / 2**20:7.1f} MiB")
    print(f"  atc slim : ok={ok_b} {t_b:6.1f}s om={size_b / 2**20:7.1f} MiB")
    if not (ok_a and ok_b):
        print((log_a or log_b)[-800:])
        return 1

    out_a = run_om(outdir / f"{stem}.orig.om", shape, args.dtype)
    out_b = run_om(outdir / f"{stem}.slim.om", shape, args.dtype)
    for index, (a, b) in enumerate(zip(out_a, out_b)):
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        diff = np.abs(a64 - b64)
        rel = diff.max() / (np.abs(a64).max() + 1e-9)
        print(f"  out[{index}]   max_abs={diff.max():.3e} rel={rel:.3e} "
              f"cos={np.dot(a64.ravel(), b64.ravel()) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12):.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
