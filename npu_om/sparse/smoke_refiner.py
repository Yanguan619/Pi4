"""Run the full depth refiner (3 rounds) on CPU with the real weights.

This is the reference side of the sparse path: the module tree is upstream's
own ``DepthRefiner`` (encoder/decoder/point head untouched), but the sparse
ops come from ``flex_gemm_torch``, whose convolution is bit-exact against the
pinned library.  Small input by default -- the refiner is the expensive part
(v038 measured 186 s/store for the all-CPU variant).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    install()
    model, _ = load_model(args.weights)
    model = model.float().eval()

    rng = np.random.default_rng(args.seed)
    images = np.clip(
        rng.random((2, args.height, args.width, 3)).astype(np.float32) * 255, 0, 255
    ).astype(np.uint8)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1)
    x = (x - mean) / std

    print(f"[in ] {tuple(x.shape)}")
    with torch.no_grad():
        start = time.time()
        tokens = model.encoder(x)
        frames = x.shape[0]
        count = tokens.shape[1] + 5
        features = torch.cat(
            (model.geometry_decoder.register_tokens.expand(1, frames, -1, -1).reshape(frames, 5, 1024), tokens),
            dim=1,
        )
        from pi4.models.layers import patch_positions

        positions = patch_positions(frames, args.height // 16, args.width // 16, torch.device("cpu"))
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
        print(f"[enc+dec] {time.time() - start:.1f}s geometry={tuple(geometry.shape)}")

        frame_tokens = geometry[:, 5:].split(1)[0]
        rays, log_depth, logits, feature = model.point_head(frame_tokens, args.height, args.width)
        print(f"[point] rays={tuple(rays.shape)} depth={tuple(log_depth.shape)} "
              f"logits={tuple(logits.shape)} feature={tuple(feature.shape)}")
        print(f"        finite={bool(torch.isfinite(log_depth).all())} "
              f"depth range=[{log_depth.min():.3f}, {log_depth.max():.3f}]")

        coarse = log_depth.exp().clamp_min(1e-6).log()
        start = time.time()
        points = model.depth_refiner(rays, coarse, feature)
        elapsed = time.time() - start
        print(f"[refine] {elapsed:.1f}s points={tuple(points.shape)} "
              f"finite={bool(torch.isfinite(points).all())}")
        print(f"         depth absmax={points[..., 3].abs().max():.3f}")

    print("REFINER_CPU_OK" if torch.isfinite(points).all() else "REFINER_CPU_NAN")


if __name__ == "__main__":
    main()
