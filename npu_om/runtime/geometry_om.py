"""Run the pi4 geometry stage with native OM sessions.

Stages on the accelerator:  encoder -> 16 x (frame block, global block) -> readout,
then the per-frame point head.  Stages on CPU: patch positions, time gates,
camera pose (needs SVD), metric scale, and the sparse depth refinement.

Every OM call goes through :class:`npu_om.runtime.acl_models.OMSession`, so the
tensors cross the host/device boundary as plain numpy arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from npu_om.runtime.acl_models import OMRunner

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PREFIX_TOKENS = 5


def patch_positions(frames, height, width):
    """Same contract as pi4.models.layers.patch_positions, as int64 numpy."""
    rows, columns = np.meshgrid(
        np.arange(height, dtype=np.int64), np.arange(width, dtype=np.int64), indexing="ij"
    )
    positions = np.stack((rows, columns), axis=-1).reshape(1, -1, 2) + 1
    prefix = np.zeros((1, PREFIX_TOKENS, 2), dtype=np.int64)
    return np.repeat(np.concatenate((prefix, positions), axis=1), frames, axis=0)


def normalize_images(images):
    """[T,H,W,3] uint8 (0..255) -> [T,3,H,W] fp16, ImageNet normalised.

    Mirrors example.py: convert to float, divide by 255, then normalise.
    """
    array = np.asarray(images)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError("expected [T,H,W,3]")
    array = array.astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(array.transpose(0, 3, 1, 2)).astype(np.float16)


class GeometryOM:
    """Encoder + geometry decoder + point head, all through .om sessions."""

    def __init__(self, om_dir, frames, height, width, device_id=0, tag="acfp16"):
        self.dir = Path(om_dir)
        self.frames = frames
        self.height = height
        self.width = width
        self.patches = (height // 16) * (width // 16)
        self.tokens = PREFIX_TOKENS + self.patches
        self.runner = OMRunner(device_id=device_id)

        stem = f"t{frames}_{height}x{width}"
        self.tag = tag
        self.runner.load("encoder", self.dir / f"encoder_{stem}_{tag}.om")
        self.runner.load("frame", self.dir / f"frame_{stem}_{tag}.om")
        self.runner.load("global", self.dir / f"global_{stem}_{tag}.om")
        self.runner.load("readout", self.dir / f"readout_{stem}_{tag}.om")
        self.runner.load("point", self.dir / f"point_{height}x{width}.om")
        # acfp16 declares fp32 IO and narrows only inside the graph
        self.np_dtype = np.float16 if tag == "fp16" else np.float32

    def close(self):
        self.runner.close()

    # ---- stages ---------------------------------------------------------
    def encode(self, normalized):
        """[T,3,H,W] fp16 -> tokens [T,P,1024] fp16."""
        out = self.runner["encoder"].run(
            [np.ascontiguousarray(normalized, dtype=self.np_dtype)],
            [(self.np_dtype, (self.frames, self.patches, 1024))],
        )
        return out[0]

    def decode(self, tokens, positions, gate_provider):
        """tokens [T,P,1024] -> geometry [T,5+P,1024] fp16."""
        features = np.concatenate(
            (gate_provider.register_tokens(self.frames), tokens), axis=1
        ).astype(self.np_dtype)
        for step in range(16):
            frame_gates = gate_provider.frame_gates(step, self.frames * 1)
            features = self.runner["frame"].run(
                [features, positions, frame_gates],
                [(self.np_dtype, (self.frames, self.tokens, 1024))],
            )[0]
            global_gates = gate_provider.global_gates(step, 1)
            features = self.runner["global"].run(
                [features.reshape(1, self.frames * self.tokens, 1024), global_gates],
                [(self.np_dtype, (1, self.frames * self.tokens, 1024))],
            )[0].reshape(self.frames, self.tokens, 1024)
        geometry = self.runner["readout"].run(
            [features, positions], [(self.np_dtype, (self.frames, self.tokens, 1024))]
        )[0]
        return geometry

    def point_head(self, frame_tokens):
        """[P,1024] or [1,P,1024] fp32 -> rays, log_depth, logits, feature."""
        array = np.asarray(frame_tokens, dtype=np.float32)
        if array.ndim == 2:
            array = array[None]
        out = self.runner["point"].run(
            [np.ascontiguousarray(array)],
            [
                (np.float32, (1, self.height, self.width, 2)),
                (np.float32, (1, self.height, self.width)),
                (np.float32, (1, self.height, self.width)),
                (np.float32, (1, 1026, self.height // 16, self.width // 16)),
            ],
        )
        return out
