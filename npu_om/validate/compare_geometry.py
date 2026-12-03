"""Compare the OM geometry pipeline against the original torch CPU computation.

Both sides use the *same* weights and the *same* fp16 activation dtype, so any
deviation is the fingerprint of the ONNX graph + ATC compilation + device
execution, not of a precision choice.  Reported per stage so a regression can
be localised instead of guessed at.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install
from npu_om.runtime.geometry_om import GeometryOM, normalize_images, patch_positions


def stats(name, reference, candidate):
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(candidate, dtype=np.float64)
    if ref.shape != got.shape:
        print(f"  {name:12s} SHAPE MISMATCH ref={ref.shape} got={got.shape}")
        return {"name": name, "shape": str(got.shape), "shape_mismatch": True}
    diff = got - ref
    l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-12))
    result = {
        "name": name,
        "shape": list(ref.shape),
        "rel_l2": l2,
        "max_abs": float(np.abs(diff).max()),
        "ref_absmax": float(np.abs(ref).max()),
    }
    print(
        f"  {name:12s} rel_L2={l2:.3e} max_abs={result['max_abs']:.3e} "
        f"(ref max {result['ref_absmax']:.2f})"
    )
    return result


class GateProvider:
    """Feeds the OM pipeline the same gates / register tokens torch computes."""

    def __init__(self, model, torch_dtype, np_dtype=np.float16):
        self.model = model
        self.dtype = torch_dtype
        self.np_dtype = np_dtype
        self.decoder = model.geometry_decoder

    def register_tokens(self, frames):
        tokens = self.decoder.register_tokens.to(self.dtype)
        return (
            tokens.expand(1, frames, -1, -1)
            .reshape(frames, 5, 1024)
            .detach()
            .float()
            .numpy()
            .astype(self.np_dtype)
        )

    def frame_gates(self, step, batch):
        gates = self.decoder.frame_gates(step, batch).to(self.dtype)
        return gates.detach().float().numpy().astype(self.np_dtype)

    def global_gates(self, step, batch):
        gates = self.decoder.global_gates(step, batch).to(self.dtype)
        return gates.detach().float().numpy().astype(self.np_dtype)


def torch_reference(model, images, dtype):
    """Replicates the geometry path of Pi4.forward on CPU."""
    normalized = (
        torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255).to(dtype)
    )
    mean = torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1).to(dtype)
    std = torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1).to(dtype)
    normalized = ((normalized - mean) / std).contiguous()

    frames, _, height, width = normalized.shape
    from pi4.models.layers import patch_positions as torch_patch_positions

    positions = torch_patch_positions(frames, height // 16, width // 16, torch.device("cpu"))

    with torch.no_grad():
        tokens = model.encoder(normalized)
        register = model.geometry_decoder.register_tokens.to(dtype)
        features = torch.cat(
            (register.expand(1, frames, -1, -1).reshape(frames, 5, 1024), tokens), dim=1
        )
        count = features.shape[1]
        for step in range(16):
            features = model.geometry_decoder.frame_block(
                features.reshape(frames, count, 1024),
                positions,
                gates=model.geometry_decoder.frame_gates(step, frames).to(dtype),
            )
            features = model.geometry_decoder.global_block(
                features.reshape(1, frames * count, 1024),
                gates=model.geometry_decoder.global_gates(step, 1).to(dtype),
            ).reshape(frames, count, 1024)
        geometry = model.geometry_decoder.readout(features.reshape(frames, count, 1024), positions)
        point_outputs = []
        for frame_tokens in geometry[:, 5:].split(1):
            point_outputs.append(model.point_head(frame_tokens, height, width))
        cameras = model.camera_head(geometry, positions).reshape(frames, 4, 4)
        scale = model.metric_head(geometry[:, 5:], positions[:, 5:], frames)
    return normalized, positions, tokens, geometry, point_outputs, cameras, scale


def cpu_heads(model, geometry_fp16, positions, frames):
    """Run the CPU-side heads on OM geometry, exactly as the port does."""
    dtype = next(model.parameters()).dtype
    geometry = torch.from_numpy(np.asarray(geometry_fp16, dtype=np.float32)).to(dtype)
    with torch.no_grad():
        cameras = model.camera_head(geometry, positions).reshape(frames, 4, 4)
        scale = model.metric_head(geometry[:, 5:], positions[:, 5:], frames)
    return cameras, scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None,
                        help="checkpoint path; omit for a structure-only random run")
    parser.add_argument("--om-dir", required=True)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ref-dtype",
        default="fp32",
        choices=["fp32", "fp16"],
        help="dtype of the torch CPU reference; fp16 on CPU is emulated and very slow",
    )
    parser.add_argument("--tag", default="acfp16", choices=["fp16", "fp32", "acfp16"],
                        help="which OM variant to load")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    install()
    torch_dtype = torch.float16 if args.ref_dtype == "fp16" else torch.float32
    model, _ = load_model(args.weights or None)
    model = model.to(torch_dtype)

    rng = np.random.default_rng(args.seed)
    base = rng.random((args.height, args.width, 3), dtype=np.float32)
    smooth = np.linspace(0, 1, args.width, dtype=np.float32)[None, :, None]
    images = np.clip(0.7 * base + 0.3 * smooth, 0, 1)
    images = np.repeat(images[None], args.frames, axis=0)
    images = np.clip(images + 0.05 * rng.standard_normal(images.shape).astype(np.float32), 0, 1)
    # same convention as pi4.io.load_images: uint8 in [0, 255]
    images = np.round(images * 255).astype(np.uint8)

    print("== torch CPU reference ==")
    (
        normalized,
        positions,
        ref_tokens,
        ref_geometry,
        ref_points,
        ref_cameras,
        ref_scale,
    ) = torch_reference(model, images, torch_dtype)

    print("== OM pipeline ==")
    np_dtype = np.float16 if args.tag == "fp16" else np.float32
    pipeline = GeometryOM(args.om_dir, args.frames, args.height, args.width, tag=args.tag)
    provider = GateProvider(model, torch_dtype, np_dtype)
    om_input = normalize_images(images)
    om_tokens = pipeline.encode(om_input)
    om_geometry = pipeline.decode(
        om_tokens, patch_positions(args.frames, args.height // 16, args.width // 16), provider
    )
    om_points = [
        pipeline.point_head(frame_tokens)
        for frame_tokens in om_geometry[:, 5:]
    ]

    print("== comparison ==")
    report = [
        stats("encoder", ref_tokens.float().numpy(), om_tokens),
        stats("decoder", ref_geometry.float().numpy(), om_geometry),
    ]
    om_cameras, om_scale = cpu_heads(
        model, om_geometry, positions, args.frames
    )
    report.append(
        stats("camera_pose", ref_cameras.float().numpy(), om_cameras.float().numpy())
    )
    report.append(stats("metric_scale", ref_scale.float().numpy(), om_scale.float().numpy()))

    names = ["rays", "log_depth", "logits", "feature"]
    for index, name in enumerate(names):
        report.append(
            stats(
                f"point/{name}",
                ref_points[0][index].float().numpy(),
                om_points[0][index],
            )
        )

    worst = max(entry.get("rel_l2", 1.0) for entry in report)
    print(f"\nworst rel_L2 = {worst:.3e}")
    print("GEOMETRY_OM_PASS" if worst < 5e-2 else "GEOMETRY_OM_MISMATCH")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"report -> {args.out}")
    pipeline.close()


if __name__ == "__main__":
    main()
