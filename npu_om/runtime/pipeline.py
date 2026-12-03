"""The whole π⁴ geometry path with every heavy stage on the device.

Stages on the NPU: encoder -> 16 x (frame block, global block) -> readout ->
per-frame point head -> the three refinement rounds' submanifold convolutions.
On the CPU: normalisation, patch positions, time gates, the network's small
heads (camera / metric, which need SVD), the refinement's index tables and its
pooling/upsampling, and the bias adds.

This is the composition the compatibility record describes; the individual
stages are validated against their CPU references in
``validate/compare_geometry.py`` and ``sparse/compare_refiner.py``.
"""

from __future__ import annotations

from pathlib import Path

import time

import numpy as np
import torch

from npu_om.common.model_setup import load_model
from npu_om.runtime.acl_models import OMSession
from npu_om.runtime.geometry_om import GeometryOM, normalize_images, patch_positions
from npu_om.sparse.om_conv import install_om_convs

SPARSE_CHANNELS = (32, 64, 128, 256, 512)


class Pi4OM:
    def __init__(self, weights, om_dir, height, width, frames=1, tag="acfp16",
                 sparse_om_dir=None, device_id=0, sparse_rows=8192,
                 sparse_table_rows=16384, sparse_dtype="fp16"):
        self.height = height
        self.width = width
        self.frames = frames
        self.tag = tag

        model, _ = load_model(weights)
        self.model = model.float().eval()

        self.geometry = GeometryOM(om_dir, frames, height, width, device_id=device_id, tag=tag)
        suffix = "" if sparse_dtype == "fp16" else f"_{sparse_dtype}"
        self.sparse_sessions = {
            channels: OMSession(
                str(Path(sparse_om_dir or om_dir) / f"sparse_gemm_c{channels}{suffix}.om"),
                device_id=device_id,
            )
            for channels in SPARSE_CHANNELS
        }
        replaced = install_om_convs(
            self.model, self.sparse_sessions,
            rows=sparse_rows, table_rows=sparse_table_rows, dtype=sparse_dtype,
        )
        self.convolutions = replaced

    # ------------------------------------------------------------------ #
    def _gates(self):
        decoder = self.model.geometry_decoder
        np_dtype = np.float16 if self.tag == "fp16" else np.float32

        def frame(step):
            return decoder.frame_gates(step, self.frames).detach().float().numpy().astype(np_dtype)

        def glob(step):
            return decoder.global_gates(step, 1).detach().float().numpy().astype(np_dtype)

        register = (
            decoder.register_tokens.expand(1, self.frames, -1, -1)
            .reshape(self.frames, 5, 1024)
            .detach()
            .float()
            .numpy()
            .astype(np_dtype)
        )
        return frame, glob, register

    def run(self, images, timings=None):
        """images: uint8 (frames, H, W, 3) -> dict of numpy outputs.

        ``timings`` (a dict) receives per-stage milliseconds when provided.
        """
        def stamp(name, start):
            if timings is not None:
                timings[name] = (time.perf_counter() - start) * 1000.0
            return time.perf_counter()

        clock = time.perf_counter()
        frame_gates, global_gates, register = self._gates()
        positions = patch_positions(self.frames, self.height // 16, self.width // 16)

        normalized = normalize_images(images)
        clock = stamp("preprocess", clock)
        tokens = self.geometry.encode(normalized)
        clock = stamp("encoder", clock)

        features = np.concatenate((register, tokens), axis=1).astype(tokens.dtype)
        count = features.shape[1]
        np_dtype = features.dtype
        for step in range(16):
            features = self.geometry.runner["frame"].run(
                [features, positions, frame_gates(step)],
                [(np_dtype, (self.frames, count, 1024))],
            )[0]
            features = self.geometry.runner["global"].run(
                [features.reshape(1, self.frames * count, 1024), global_gates(step)],
                [(np_dtype, (1, self.frames * count, 1024))],
            )[0].reshape(self.frames, count, 1024)
        clock = stamp("decoder", clock)
        geometry_np = self.geometry.runner["readout"].run(
            [features, positions], [(np_dtype, (self.frames, count, 1024))]
        )[0]
        clock = stamp("readout", clock)

        geometry = torch.from_numpy(geometry_np.astype(np.float32))
        positions_t = torch.from_numpy(positions)

        local_points, confidences = [], []
        point_ms = 0.0
        refine_ms = 0.0
        with torch.no_grad():
            for index in range(self.frames):
                tick = time.perf_counter()
                rays, log_depth, logits, feature = self.geometry.point_head(
                    geometry[index, 5:].numpy()
                )
                point_ms += (time.perf_counter() - tick) * 1000.0
                # keep the leading batch dim: depth_refiner wants [1, H, W]
                rays = torch.from_numpy(rays)
                log_depth = torch.from_numpy(log_depth)
                logits = torch.from_numpy(logits)
                feature = torch.from_numpy(feature)
                coarse = log_depth.exp().clamp_min(1e-6).log()
                tick = time.perf_counter()
                local_points.append(self.model.depth_refiner(rays, coarse, feature))
                refine_ms += (time.perf_counter() - tick) * 1000.0
                confidences.append(torch.sigmoid(logits))
            tick = time.perf_counter()
            cameras = self.model.camera_head(geometry, positions_t).reshape(self.frames, 4, 4)
            scale = self.model.metric_head(geometry[:, 5:], positions_t[:, 5:], self.frames)
            heads_ms = (time.perf_counter() - tick) * 1000.0
        if timings is not None:
            timings["point_head"] = point_ms
            timings["refiner"] = refine_ms
            # measured explicitly: stamping here would re-count point+refiner
            timings["heads"] = heads_ms

        if timings is not None:
            timings["total"] = sum(
                timings[key] for key in
                ("preprocess", "encoder", "decoder", "readout", "point_head", "refiner", "heads")
            )
        return {
            "local_points": torch.stack(local_points)[0].numpy(),
            "confidence": torch.stack(confidences)[0].numpy(),
            "camera_poses": cameras.numpy(),
            "metric_scale": scale.numpy(),
            "geometry": geometry_np,
        }

    def close(self):
        self.geometry.close()
        for session in self.sparse_sessions.values():
            session.release()
