"""Validate the sparse-conv OM GEMM against the real flex_gemm (CPU path).

Builds one sparse voxel cloud, computes the ground truth with
``flex_gemm.nn.SubmanifoldConv3d`` (Triton stubbed out, pure-PyTorch neighbour
map), then runs the same convolution through the compiled ``.om`` with a
CPU-built row-index table and compares.

Bias is excluded from the graph (docs/npu-ada keeps it on the CPU side in
fp32), so the reference is taken as ``conv_out - bias``.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/repo")
sys.path.insert(0, "/work/repo/npu_om/sparse")

import probe_flexgemm_reference as probe  # installs triton/cuda stubs

from flex_gemm.nn import SubmanifoldConv3d  # noqa: E402

from npu_om.runtime.acl_models import OMSession  # noqa: E402


def build_table(coords, feats, rows):
    """Row-index table (+ one trailing zero row) and the (rows*27,) index map."""
    n = coords.shape[0]
    if n > rows - 1:
        raise ValueError(f"{n} voxels do not fit in a {rows}-row table")
    offsets = probe.make_offsets().to(torch.int64)
    batch_dims = coords.shape[1] - offsets.shape[1]
    full = torch.zeros((offsets.shape[0], coords.shape[1]), dtype=torch.int64)
    full[:, batch_dims:] = offsets

    keys = {tuple(row.tolist()): i for i, row in enumerate(coords)}
    index = np.full((rows, 27), rows - 1, dtype=np.int32)  # default: zero row
    for i in range(n):
        base = coords[i].tolist()
        for j in range(27):
            delta = full[j].tolist()
            key = tuple(int(b + d) for b, d in zip(base, delta))
            if key in keys:
                index[i, j] = keys[key]

    table = np.zeros((rows, feats.shape[1]), dtype=np.float16)
    table[:n] = feats.numpy().astype(np.float16)
    return table.reshape(-1), index.reshape(-1), n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--om", default=None, help="prebuilt .om (or use --rebuild)")
    parser.add_argument("--workdir", default="/work/om_sparse")
    parser.add_argument("--rebuild", action="store_true",
                        help="build the .om here so its weights match the reference")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(0)
    n, c = 1000, args.channels
    coords = []
    for x in range(10):
        for y in range(10):
            for z in range(10):
                coords.append((0, x, y, z))
    coords = torch.tensor(coords[:n], dtype=torch.int32)
    feats = torch.randn(coords.shape[0], c)
    shape = torch.Size((1, 10, 10, 10, c))

    conv = SubmanifoldConv3d(c, c, 3, algorithm="explicit_gemm")
    with torch.no_grad():
        truth, _ = conv(feats, coords, shape)
    truth = truth - conv.bias                      # graph has no bias
    print(f"[truth] shape={tuple(truth.shape)} absmax={truth.abs().max().item():.3f}")

    om_path = args.om
    if args.rebuild:
        import subprocess
        from pathlib import Path

        from export_sparse_gemm import build_onnx

        workdir = Path(args.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        weight_v = conv.weight.detach().reshape(c, -1).transpose(0, 1).numpy()
        onnx_path = workdir / f"sparse_gemm_c{c}_ref.onnx"
        build_onnx(onnx_path, weight_v, args.rows, c)
        out = workdir / f"sparse_gemm_c{c}_ref"
        proc = subprocess.run(
            ["atc", f"--model={onnx_path}", "--framework=5", f"--output={out}",
             "--soc_version=Ascend310P1",
             "--precision_mode=must_keep_origin_dtype", "--log=error"],
            capture_output=True, text=True,
        )
        print("[atc] ok=", proc.returncode == 0)
        om_path = str(out) + ".om"

    table, index, used = build_table(coords, feats, args.rows)
    if om_path is None:
        raise SystemExit("pass --om PATH or --rebuild")
    session = OMSession(om_path, device_id=args.device_id)
    out = session.run(
        [table.reshape(args.rows, c), index.reshape(args.rows * 27)],
        [(np.float16, (args.rows, c))],
    )[0]
    got = torch.from_numpy(out[:used].astype(np.float32))

    diff = (got - truth).abs()
    rel = (diff.max() / truth.abs().max()).item()
    print(f"[om   ] rel_max_err={rel:.3e} max_abs={diff.max().item():.3e} "
          f"(ref max {truth.abs().max().item():.2f})")
    print("SPARSE_GEMM_MATCH" if rel < 5e-2 else "SPARSE_GEMM_MISMATCH")
    session.release()


if __name__ == "__main__":
    main()
