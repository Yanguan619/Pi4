"""Export the geometry decoder's attention blocks as separate ONNX graphs.

Splitting the decoder into per-block graphs (instead of tracing the whole
16-iteration decoder) keeps every export cheap -- one block executes during
tracing -- and turns the step-dependent time gates into ordinary graph inputs
instead of forcing 16 near-identical graphs:

  frame block  : (B*T, 5+P, 1024) x positions x gates   -> same shape
  global block : (B, T*(5+P), 1024) x gates             -> same shape
  readout      : (B*T, 5+P, 1024) x positions           -> same shape

``P`` is the patch count (height//16 * width//16).
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from npu_om.common.fp16_autocast import apply_fp16_gemm
from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install


class BlockExport(nn.Module):
    def __init__(self, block, needs_positions, needs_gates):
        super().__init__()
        self.block = block
        self.needs_positions = needs_positions
        self.needs_gates = needs_gates

    def forward(self, features, positions, gates):
        return self.block(
            features,
            positions=positions if self.needs_positions else None,
            gates=gates if self.needs_gates else None,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=["fp32", "fp16", "acfp16"],
        help="acfp16 = autocast-style mixed graph (fp16 GEMM, fp32 residual)",
    )
    parser.add_argument(
        "--blocks",
        default="frame,global,readout",
        help="comma separated subset of frame,global,readout",
    )
    args = parser.parse_args()

    autocast = args.dtype == "acfp16"
    install(matmul_dtype=torch.float16 if autocast else None)
    model, _ = load_model(args.weights or None)
    decoder = model.geometry_decoder.to(
        torch.float16 if args.dtype == "fp16" else torch.float32
    )
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    patches = (args.height // 16) * (args.width // 16)
    token_count = 5 + patches
    batch = args.frames

    wanted = [name.strip() for name in args.blocks.split(",") if name.strip()]
    specs = {
        "frame": (decoder.frame_block, True, True, (batch, token_count)),
        "global": (decoder.global_block, False, True, (1, batch * token_count)),
        "readout": (decoder.readout, True, False, (batch, token_count)),
    }

    for name in wanted:
        block, needs_positions, needs_gates, (rows, tokens) = specs[name]
        wrapper = BlockExport(block, needs_positions, needs_gates)
        if autocast:
            wrapper = apply_fp16_gemm(wrapper)
        features = torch.randn(rows, tokens, 1024, dtype=dtype)
        positions = torch.zeros(rows, tokens, 2, dtype=torch.int64)
        gates = torch.ones(3, rows, 1, 1024, dtype=dtype)
        path = f"{args.outdir}/{name}_t{batch}_{args.height}x{args.width}_{args.dtype}.onnx"
        with torch.no_grad():
            reference = wrapper(features, positions, gates)
        print(
            f"[{name}] in={tuple(features.shape)} out={tuple(reference.shape)} "
            f"sum={reference.float().sum().item():.4f}"
        )
        torch.onnx.export(
            wrapper,
            (features, positions, gates),
            path,
            input_names=["features", "positions", "gates"],
            output_names=["features_out"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"[{name}] wrote {path}")


if __name__ == "__main__":
    main()
