"""Export the pi4 image encoder to ONNX (the first OM stage).

Contract
--------
input  ``images`` : (frames, 3, height, width)  fp16/fp32, normalised RGB
output ``tokens`` : (frames, height//16 * width//16, 1024) fp16/fp32

The 5 prefix tokens that the encoder carries internally are *not* part of the
output (upstream drops them after the final projection), so the geometry
decoder re-adds its own register tokens exactly as in ``GeometryDecoder``.

Precision modes
---------------
``fp32``   plain graph, compiled with ``allow_fp32_to_fp16``
``fp16``   weights and IO in fp16 (only viable if activations fit fp16)
``acfp16`` autocast-style mixed graph: fp16 GEMM + fp32 residual/LayerNorm,
           compiled with ``must_keep_origin_dtype`` (the upstream scheme)
"""

from __future__ import annotations

import argparse

import torch

from npu_om.common.fp16_autocast import apply_fp16_gemm
from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--out", required=True, help="output .onnx path")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=["fp32", "fp16", "acfp16"],
        help="acfp16 = autocast-style mixed graph (fp16 GEMM, fp32 residual)",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--sdpa-chunk", type=int, default=256)
    args = parser.parse_args()

    autocast = args.dtype == "acfp16"
    install(
        chunk=args.sdpa_chunk,
        matmul_dtype=torch.float16 if autocast else None,
    )

    model, _ = load_model(args.weights or None)
    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    encoder = model.encoder.to(torch_dtype)
    if autocast:
        # narrow only the GEMM operands; residual stream stays fp32
        encoder = apply_fp16_gemm(encoder)

    dummy = torch.randn(args.frames, 3, args.height, args.width, dtype=torch_dtype)
    with torch.no_grad():
        reference = encoder(dummy)
    print(f"[ref] encoder output {tuple(reference.shape)} {reference.dtype}")

    torch.onnx.export(
        encoder,
        (dummy,),
        args.out,
        input_names=["images"],
        output_names=["tokens"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[onnx] wrote {args.out}")


if __name__ == "__main__":
    main()
