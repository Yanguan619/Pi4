"""End-to-end check: the all-OM pipeline vs a pure torch/CPU reference.

The reference runs upstream's own modules (encoder, decoder, point head, camera
and metric heads, depth refiner) on the CPU with the same weights, using the
CPU sparse ops whose convolution is bit-exact against flex_gemm.  The OM
pipeline replaces every heavy stage with a compiled graph.

Sizes: 64x64 for a quick check, 288x512 + 8 views for the real store shape
(the sparse OMs must then be built with a table large enough, see
``--sparse-table-rows``).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from PIL import Image

from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install
from npu_om.runtime.pipeline import Pi4OM


def make_images(views, height, width, image_path=None, seed=0):
    """Same synthesis/tiling as tools/baseline_store.py so both share a shape."""
    rng = np.random.default_rng(seed)
    if image_path:
        image = Image.open(image_path).convert("RGB").resize((width, height), Image.LANCZOS)
        base = np.asarray(image, dtype=np.float32) / 255.0
    else:
        yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
        b = 0.5 + 0.25 * np.sin(6 * xx) * np.cos(4 * yy)
        base = np.clip(np.stack((b, b * 0.85 + 0.1, b * 0.7 + 0.2), axis=-1), 0, 1).astype(np.float32)

    frames = []
    for index in range(views):
        shifted = np.roll(base, (int((index % 3) * height // 20), int((index // 3) * width // 20)), axis=(0, 1))
        shifted = shifted * (0.92 + 0.04 * index) + 0.01 * rng.standard_normal(shifted.shape)
        frames.append(np.clip(shifted, 0, 1))
    return (np.stack(frames) * 255).round().astype(np.uint8)


def reference(model, images, height, width):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1)
    x = (x - mean) / std
    frames = x.shape[0]
    from pi4.models.layers import patch_positions

    with torch.no_grad():
        tokens = model.encoder(x)
        count = tokens.shape[1] + 5
        features = torch.cat(
            (model.geometry_decoder.register_tokens.expand(1, frames, -1, -1).reshape(frames, 5, 1024), tokens),
            dim=1,
        )
        positions = patch_positions(frames, height // 16, width // 16, torch.device("cpu"))
        for step in range(16):
            features = model.geometry_decoder.frame_block(
                features.reshape(frames, count, 1024),
                positions,
                gates=model.geometry_decoder.frame_gates(step, frames),
            )
            features = model.geometry_decoder.global_block(
                features.reshape(1, frames * count, 1024),
                gates=model.geometry_decoder.global_gates(step, 1),
            ).reshape(frames, count, 1024)
        geometry = model.geometry_decoder.readout(features, positions)

        points, confidences = [], []
        for index in range(frames):
            rays, log_depth, logits, feature = model.point_head(
                geometry[index, 5:].unsqueeze(0), height, width
            )
            # depth_refiner expects [1, H, W] (pi4 feeds it one frame at a time)
            coarse = log_depth.exp().clamp_min(1e-6).log()
            points.append(model.depth_refiner(rays, coarse, feature))
            confidences.append(torch.sigmoid(logits))
        cameras = model.camera_head(geometry, positions).reshape(frames, 4, 4)
        scale = model.metric_head(geometry[:, 5:], positions[:, 5:], frames)
    return {
        "local_points": torch.stack(points)[0].numpy(),
        "confidence": torch.stack(confidences)[0].numpy(),
        "camera_poses": cameras.numpy(),
        "metric_scale": scale.numpy(),
        "geometry": geometry.numpy(),
    }


def compare(name, ref, got):
    diff = np.abs(got - ref)
    rel = diff.max() / (np.abs(ref).max() + 1e-9)
    print(f"  {name:14s} rel_max_err={rel:.3e} max_abs={diff.max():.3e} "
          f"(ref max {np.abs(ref).max():.3f})")
    return rel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--om-dir", default="/work/om")
    parser.add_argument("--sparse-om-dir", default="/work/om_sparse")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--views", type=int, default=1)
    parser.add_argument("--tag", default="acfp16")
    parser.add_argument("--sparse-rows", type=int, default=8192)
    parser.add_argument("--sparse-table-rows", type=int, default=16384)
    parser.add_argument("--sparse-dtype", default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--image", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    install()
    model, _ = load_model(args.weights)
    model = model.float().eval()

    images = make_images(args.views, args.height, args.width, args.image, args.seed)
    print(f"[in ] {images.shape} {args.width}x{args.height}")

    start = time.time()
    ref = reference(model, images, args.height, args.width)
    ref_time = time.time() - start
    print(f"[ref] {ref_time:.1f}s (torch CPU, all stages)")

    pipeline = Pi4OM(
        args.weights, args.om_dir, args.height, args.width,
        frames=args.views, tag=args.tag, sparse_om_dir=args.sparse_om_dir,
        sparse_rows=args.sparse_rows, sparse_table_rows=args.sparse_table_rows,
        sparse_dtype=args.sparse_dtype,
    )
    print(f"[om ] {pipeline.convolutions} convolutions on device")
    start = time.time()
    got = pipeline.run(images)
    om_time = time.time() - start
    print(f"[om ] {om_time:.1f}s")

    print("[cmp]")
    worst = max(
        compare(name, ref[name], got[name])
        for name in ("local_points", "confidence", "camera_poses", "metric_scale")
    )
    print(f"\nworst rel = {worst:.3e}")
    print("PIPELINE_OM_PASS" if worst < 5e-2 else "PIPELINE_OM_MISMATCH")
    pipeline.close()


if __name__ == "__main__":
    main()
