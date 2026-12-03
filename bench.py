"""Benchmark Pi4 end-to-end on torch_npu and collect an Ascend profiling trace.

    python bench.py --weights /work/weights.safetensors --image shot.png \\
        --max-size 512 --warmup 2 --steps 5 --out prof_run

Prints wall-clock statistics for the eager path and then, under
``torch_npu.profiler``, per-kernel totals from ``op_statistic.csv``.  The trace
lands in ``<out>/<host>_<pid>_<ts>/``: open ``trace_view.json`` in
chrome://tracing, or read ``ASCEND_PROFILER_OUTPUT/`` directly.

This is the torch eager route (same kernels as ``example.py --device npu``);
``npu_om/tools/bench_stage_latency.py`` covers the OM/ACL route instead.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path


def setup_npu():
    """Same runtime as ``example.py --device npu``: cuda calls land on Ascend."""
    import torch
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401

    torch_npu.npu.set_compile_mode(jit_compile=False)
    return torch


def load_model(weights, device):
    """Load and make runnable; mirrors the model block of ``example.py``."""
    from pi4 import Pi4

    # strict=False: the published geometry-only export has no motion weights,
    # and those params would stay on `meta` and break .to(device).
    model = Pi4.from_pretrained(weights, strict=False)
    if any(p.is_meta for p in model.parameters()):
        model.motion_decoder = model.tracker = model.motion_mask = None
    # the checkpoint is mixed fp16/fp32; the forward feeds fp32 images
    return model.float().to(device).eval()


def make_input(torch, args):
    if args.image:
        from pi4.io import load_images

        frames, _ = load_images(args.image, max_size=args.max_size)
        x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255)
    else:
        x = torch.rand(1, 3, args.height, args.width)
    return x.unsqueeze(0).to(args.device)


def time_steps(torch, model, images, warmup, steps):
    samples = []
    with torch.no_grad():
        for i in range(warmup + steps):
            start = time.perf_counter()
            model(images)
            torch.npu.synchronize()
            if i >= warmup:
                samples.append((time.perf_counter() - start) * 1000)
    ordered = sorted(samples)
    return {
        "runs": len(samples),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max": ordered[-1],
    }


def profile(torch, model, images, args):
    import torch_npu

    profiler = torch_npu.profiler
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,  # per-op totals
        aic_metrics=profiler.AiCMetrics.AiCoreNone,
        export_type=[profiler.ExportType.Text],
        data_simplification=True,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(
            wait=0, warmup=args.warmup, active=args.steps, repeat=1, skip_first=0
        ),
        on_trace_ready=profiler.tensorboard_trace_handler(args.out),
        experimental_config=config,
        profile_memory=args.memory,
        with_stack=False,
    ) as prof:
        with torch.no_grad():
            for _ in range(args.warmup + args.steps):
                model(images)
                prof.step()


def _column(header, *names):
    for name in names:
        if name in header:
            return header.index(name)
    return None


def summarize(out, top=15):
    """Per-op totals and per-step compute time, if the analysis produced them."""
    runs = sorted(Path(out).glob("*/ASCEND_PROFILER_OUTPUT"))
    if not runs:
        print(f"[prof] no ASCEND_PROFILER_OUTPUT under {out} (async export?)")
        return
    result = runs[-1]

    stat = result / "op_statistic.csv"
    if stat.exists():
        with stat.open(newline="") as handle:
            rows = list(csv.reader(handle))
        header, body = rows[0], rows[1:]
        name_at = _column(header, "OP Type")
        total_at = _column(header, "Total Time(us)", "Total Time")
        count_at = _column(header, "Count")
        if name_at is not None and total_at is not None:
            totals = sorted(
                ((float(row[total_at]), row[name_at], int(row[count_at]) if count_at is not None else 0)
                 for row in body if row),
                reverse=True,
            )
            print("\n[prof] top ops by total device time")
            print(f"  {'total ms':>9}  {'count':>6}  op")
            for total, name, count in totals[:top]:
                print(f"  {total / 1000:9.2f}  {count:6d}  {name}")

    step = result / "step_trace_time.csv"
    if step.exists():
        with step.open(newline="") as handle:
            rows = list(csv.reader(handle))
        header = rows[0]
        at = _column(header, "Computing")
        if at is not None:
            # Computing is microseconds; the first rows are the profiler warmup
            per_step = [float(row[at]) / 1000 for row in rows[1:] if row]
            listed = " ".join(f"{value:.0f}" for value in per_step)
            print(f"[prof] per-step computing (ms): {listed}")
    print(f"[prof] trace: {result.parent}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True, help="safetensors file, dir, or HF id")
    parser.add_argument("--image", help="input image (omit for random noise)")
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--height", type=int, default=384, help="noise height when --image is absent")
    parser.add_argument("--width", type=int, default=512, help="noise width when --image is absent")
    parser.add_argument("--device", default="npu")
    parser.add_argument("--warmup", type=int, default=2, help="steps before measuring")
    parser.add_argument("--steps", type=int, default=5, help="measured/profiled steps")
    parser.add_argument("--out", default="prof_run", help="profiler output directory")
    parser.add_argument("--memory", action="store_true", help="also collect memory stats (slow)")
    parser.add_argument("--top", type=int, default=15, help="rows of the op table")
    parser.add_argument("--skip-profile", action="store_true", help="wall-clock timing only")
    args = parser.parse_args()
    if args.height % 16 or args.width % 16:
        parser.error("height/width must be multiples of 16")

    torch = setup_npu()
    start = time.perf_counter()
    model = load_model(args.weights, args.device)
    images = make_input(torch, args)
    print(
        f"[bench] input {tuple(images.shape)} on {images.device}, "
        f"load {time.perf_counter() - start:.1f}s"
    )

    stats = time_steps(torch, model, images, args.warmup, args.steps)
    print(
        f"[bench] eager fwd  min {stats['min']:.0f}  median {stats['median']:.0f}  "
        f"mean {stats['mean']:.0f}  p95 {stats['p95']:.0f}  max {stats['max']:.0f} ms  "
        f"({stats['runs']} runs)"
    )

    if args.skip_profile:
        return
    Path(args.out).mkdir(parents=True, exist_ok=True)
    profile(torch, model, images, args)
    summarize(args.out, args.top)


if __name__ == "__main__":
    main()
