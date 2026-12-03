"""Compare the refiner with CPU convolutions vs the OM GEMM convolutions.

Same weights, same geometry stage, same input: the only difference is where
the submanifold convolutions run.  That isolates the sparse OM path from
everything already validated.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install
from npu_om.runtime.acl_models import OMSession
from npu_om.sparse.om_conv import OMConv, TABLE_ROWS, install_om_convs


def run_geometry(model, images, height, width):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1)
    x = (x - mean) / std
    frames = x.shape[0]
    from pi4.models.layers import patch_positions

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
    rays, log_depth, logits, feature = model.point_head(geometry[:, 5:].split(1)[0], height, width)
    coarse = log_depth.exp().clamp_min(1e-6).log()
    return rays, coarse, feature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--om-dir", default="/work/om_sparse")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--channels", default="32,64,128,256,512")
    args = parser.parse_args()

    install()
    model, _ = load_model(args.weights)
    model = model.float().eval()

    rng = np.random.default_rng(0)
    images = np.clip(rng.random((2, args.height, args.width, 3)) * 255, 0, 255).astype(np.uint8)

    with torch.no_grad():
        rays, coarse, feature = run_geometry(model, images, args.height, args.width)
        print(f"[geom] rays={tuple(rays.shape)} coarse={tuple(coarse.shape)}")

        start = time.time()
        points_cpu = model.depth_refiner(rays, coarse, feature)
        cpu_time = time.time() - start
        print(f"[cpu conv] {cpu_time:.1f}s points={tuple(points_cpu.shape)} "
              f"finite={bool(torch.isfinite(points_cpu).all())}")

        sessions = {}
        for channels in (int(c) for c in args.channels.split(",")):
            sessions[channels] = OMSession(f"{args.om_dir}/sparse_gemm_c{channels}.om")
        replaced = install_om_convs(model, sessions)
        print(f"[om  conv] replaced {replaced} convolutions")

        start = time.time()
        points_om = model.depth_refiner(rays, coarse, feature)
        om_time = time.time() - start
        print(f"[om  conv] {om_time:.1f}s points={tuple(points_om.shape)} "
              f"finite={bool(torch.isfinite(points_om).all())}")

    diff = (points_om - points_cpu).abs()
    rel = (diff.max() / points_cpu.abs().max()).item()
    print(f"[cmp] rel_max_err={rel:.3e} max_abs={diff.max().item():.3e} "
          f"(ref max {points_cpu.abs().max().item():.3f})")
    print("REFINER_OM_MATCH" if rel < 5e-2 else "REFINER_OM_MISMATCH")
    for session in sessions.values():
        session.release()


if __name__ == "__main__":
    main()
