"""Baseline run: one multi-view store through the all-OM pipeline.

Records the numbers that a v038-style table reports, minus PCK AUC (that needs
the frozen photo cohort and the scoring repo, which live on the internal
network): per-stage latency, total forward, process/device memory, and the
output statistics.

Input images are derived from one real frame (if given) or synthesised; content
barely affects latency, but a real frame keeps the output statistics meaningful.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from npu_om.common.sdpa_patch import install
from npu_om.runtime.pipeline import Pi4OM


def load_base(path, height, width):
    if path:
        image = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255.0
    rng = np.random.default_rng(0)
    yy, xx = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    base = 0.5 + 0.25 * np.sin(6 * xx) * np.cos(4 * yy)
    rgb = np.stack((base, base * 0.85 + 0.1, base * 0.7 + 0.2), axis=-1)
    return np.clip(rgb + 0.02 * rng.standard_normal(rgb.shape), 0, 1).astype(np.float32)


def make_views(base, count, rng):
    """Shift/brightness variants, standing in for different camera positions."""
    views = []
    height, width, _ = base.shape
    for index in range(count):
        shift_y = int((index % 3) * height // 20)
        shift_x = int((index // 3) * width // 20)
        view = np.roll(base, (shift_y, shift_x), axis=(0, 1))
        view = view * (0.92 + 0.04 * index) + 0.01 * rng.standard_normal(view.shape)
        views.append(np.clip(view, 0, 1))
    return (np.stack(views) * 255).round().astype(np.uint8)


def rss_mb():
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--om-dir", default="/work/om")
    parser.add_argument("--sparse-om-dir", default="/work/om_sparse512")
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--tag", default="fp32")
    parser.add_argument("--image", default=None, help="real frame to seed the views")
    parser.add_argument("--sparse-rows", type=int, default=8192)
    parser.add_argument("--sparse-table-rows", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    install()
    rng = np.random.default_rng(0)
    base = load_base(args.image, args.height, args.width)
    images = make_views(base, args.views, rng)
    print(f"[in ] {images.shape} views={args.views} {args.width}x{args.height}")

    pipeline = Pi4OM(
        args.weights, args.om_dir, args.height, args.width,
        frames=args.views, tag=args.tag, sparse_om_dir=args.sparse_om_dir,
        sparse_rows=args.sparse_rows, sparse_table_rows=args.sparse_table_rows,
    )
    print(f"[om ] {pipeline.convolutions} convolutions on device, tag={args.tag}")

    runs = []
    start = time.time()
    for index in range(args.repeats):
        timings = {}
        outputs = pipeline.run(images, timings=timings)
        runs.append(timings)
        print(
            f"[run {index}] total {timings['total'] / 1000:8.2f}s | "
            f"enc {timings['encoder'] / 1000:.2f} "
            f"dec {timings['decoder'] / 1000:.2f} "
            f"point {timings['point_head'] / 1000:.2f} "
            f"refine {timings['refiner'] / 1000:.2f}"
        )
    wall = time.time() - start

    stages = [
        "preprocess", "encoder", "decoder", "readout", "point_head", "refiner",
        "heads", "total",
    ]
    print("\n== per-stage median over "
          f"{args.repeats} runs (warm-up excluded only in the first) ==")
    medians = {}
    for stage in stages:
        values = [run[stage] for run in runs]
        medians[stage] = statistics.median(values)
        print(f"  {stage:12s} {medians[stage] / 1000:9.2f} s")

    points = outputs["local_points"]
    # DepthRefiner returns cat((rays * depth, depth)) -> (..., 3); depth is last
    depth = points[..., 2]
    print("\n== output statistics ==")
    print(f"  local_points {points.shape} depth range [{depth.min():.3f}, {depth.max():.3f}]")
    print(f"  confidence   mean {outputs['confidence'].mean():.4f}")
    print(f"  metric_scale {outputs['metric_scale']}")
    print(f"  pose dets    {np.linalg.det(outputs['camera_poses'][:, :3, :3]).round(4)}")
    print(f"  finite       {bool(np.isfinite(points).all())}")

    peak = rss_mb()
    print(f"\n  device wall {wall:.1f}s | process peak RSS {peak:.0f} MiB")

    if args.out:
        payload = {
            "views": args.views,
            "resolution": [args.width, args.height],
            "tag": args.tag,
            "repeats": args.repeats,
            "stage_median_ms": {k: round(v, 1) for k, v in medians.items()},
            "device_wall_s": round(wall, 1),
            "peak_rss_mib": round(peak, 1),
            "depth_range": [float(depth.min()), float(depth.max())],
            "confidence_mean": float(outputs["confidence"].mean()),
            "finite": bool(np.isfinite(points).all()),
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  report -> {args.out}")

    pipeline.close()


if __name__ == "__main__":
    main()
