"""Time each OM stage on the device (no CPU reference, no torch).

Reports per-call latency for every graph plus a composed single-store forward,
so the numbers are directly comparable with the stage split in docs/npu-ada.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from npu_om.runtime.acl_models import OMSession


def bench(fn, warmup=3, runs=10):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), min(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--om-dir", required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--tag", default="fp32")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    frames, height, width = args.frames, args.height, args.width
    patches = (height // 16) * (width // 16)
    tokens = 5 + patches
    dtype = np.float16 if args.tag == "fp16" else np.float32
    stem = f"t{frames}_{height}x{width}"
    base = args.om_dir

    sessions = {
        "encoder": OMSession(f"{base}/encoder_{stem}_{args.tag}.om"),
        "frame": OMSession(f"{base}/frame_{stem}_{args.tag}.om"),
        "global": OMSession(f"{base}/global_{stem}_{args.tag}.om"),
        "readout": OMSession(f"{base}/readout_{stem}_{args.tag}.om"),
        "point": OMSession(f"{base}/point_{height}x{width}.om"),
    }

    images = np.random.randn(frames, 3, height, width).astype(dtype)
    features = np.random.randn(frames, tokens, 1024).astype(dtype)
    flat = features.reshape(1, frames * tokens, 1024)
    positions = np.random.randint(1, 18, size=(frames, tokens, 2)).astype(np.int64)
    frame_gates = np.ones((3, frames, 1, 1024), dtype=dtype)
    global_gates = np.ones((3, 1, 1, 1024), dtype=dtype)
    point_tokens = np.random.randn(1, patches, 1024).astype(np.float32)

    calls = {
        "encoder": lambda: sessions["encoder"].run(
            [images], [(dtype, (frames, patches, 1024))]
        ),
        "frame_block": lambda: sessions["frame"].run(
            [features, positions, frame_gates], [(dtype, (frames, tokens, 1024))]
        ),
        "global_block": lambda: sessions["global"].run(
            [flat, global_gates], [(dtype, (1, frames * tokens, 1024))]
        ),
        "readout": lambda: sessions["readout"].run(
            [features, positions], [(dtype, (frames, tokens, 1024))]
        ),
        "point_head": lambda: sessions["point"].run(
            [point_tokens],
            [
                (np.float32, (1, height, width, 2)),
                (np.float32, (1, height, width)),
                (np.float32, (1, height, width)),
                (np.float32, (1, 1026, height // 16, width // 16)),
            ],
        ),
    }

    print(f"== per-call latency, frames={frames}, {height}x{width}, tag={args.tag} ==")
    results = {}
    for name, fn in calls.items():
        median, best = bench(fn, runs=args.runs)
        results[name] = median
        print(f"  {name:14s} median {median:8.2f} ms   best {best:8.2f} ms")

    # composed single forward (device only; CPU glue excluded)
    def full_forward():
        tokens_out = calls["encoder"]()[0]
        state = np.concatenate(
            (np.zeros((frames, 5, 1024), dtype=dtype), tokens_out), axis=1
        )
        for _ in range(16):
            state = calls["frame_block"][0] if False else sessions["frame"].run(
                [state, positions, frame_gates], [(dtype, (frames, tokens, 1024))]
            )[0]
            state = sessions["global"].run(
                [state.reshape(1, frames * tokens, 1024), global_gates],
                [(dtype, (1, frames * tokens, 1024))],
            )[0].reshape(frames, tokens, 1024)
        geometry = sessions["readout"].run(
            [state, positions], [(dtype, (frames, tokens, 1024))]
        )[0]
        for index in range(frames):
            per_frame = np.ascontiguousarray(
                geometry[index, 5:], dtype=np.float32
            )[None]
            sessions["point"].run(
                [per_frame],
                [
                    (np.float32, (1, height, width, 2)),
                    (np.float32, (1, height, width)),
                    (np.float32, (1, height, width)),
                    (np.float32, (1, 1026, height // 16, width // 16)),
                ],
            )

    median, best = bench(full_forward, warmup=1, runs=max(3, args.runs // 2))
    print(f"\n== composed geometry forward (device only) ==")
    print(f"  median {median:8.2f} ms   best {best:8.2f} ms")

    expected = (
        results["encoder"]
        + 16 * (results["frame_block"] + results["global_block"])
        + results["readout"]
        + frames * results["point_head"]
    )
    print(f"  sum of stage medians {expected:8.2f} ms "
          f"(overhead {median - expected:+.2f} ms)")

    for session in sessions.values():
        session.release()


if __name__ == "__main__":
    main()
