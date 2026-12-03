"""Per-call latency of the sparse-GEMM OMs (device side only).

Purpose: quantify how much of a refinement round the *device* could possibly
account for.  The refiner issues 20 conv calls per round x 3 rounds per frame;
multiplying that by the per-call latency here is an upper bound on device time,
which is then compared with the measured per-frame refiner cost.

The table is filled once and reused across the timed calls, so the number
reflects `mdl.execute` + one H2D of the table, not host-side index building.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, "/work/repo")

from npu_om.runtime.acl_models import OMSession
from npu_om.sparse.om_conv import TABLE_ROWS, ROWS


def bench(session, table, block, runs=20, warmup=3):
    for _ in range(warmup):
        session.run([table, block], [(table.dtype, (ROWS, table.shape[1]))])
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run([table, block], [(table.dtype, (ROWS, table.shape[1]))])
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), min(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--om-dir", default="/work/om_sparse512")
    parser.add_argument("--channels", default="32,64,128,256,512")
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--table-rows", type=int, default=147457)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    idx = rng.integers(0, args.table_rows - 1, size=args.rows * 27, dtype=np.int32)

    print(f"rows={args.rows} table_rows={args.table_rows}")
    print(f"{'ch':>5} {'dtype':>6} {'median ms':>10} {'best ms':>8} "
          f"{'table MiB':>10} {'GB/s':>7}")
    total = 0.0
    for channels in (int(c) for c in args.channels.split(",")):
        path = f"{args.om_dir}/sparse_gemm_c{channels}.om"
        session = OMSession(path)
        dtype = np.float16
        table = np.zeros((args.table_rows, channels), dtype=dtype)
        median, best = bench(session, table, idx, runs=args.runs)
        moved = table.nbytes + idx.nbytes
        gbps = moved / (median / 1000.0) / 1e9
        print(f"{channels:>5} {'fp16':>6} {median:>10.3f} {best:>8.3f} "
              f"{table.nbytes / 2**20:>10.1f} {gbps:>7.2f}")
        total += median
        session.release()

    print(f"\n一个细化轮 = 20 次 conv；一次 conv ≈ 1 次 OM 调用")
    print(f"5 个通道各测一次共 {total:.3f} ms（不代表一轮，只作量级参考）")


if __name__ == "__main__":
    main()
