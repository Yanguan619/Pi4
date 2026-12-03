"""Export the per-frame point head (dense conv pyramid) to ONNX.

Contract (one frame at a time, which is how pi4 itself drives it):
  input  tokens  (1, P, 1024) fp32                   -- patch tokens of one frame
                                                     (pi4 feeds geometry[:, 5:])
  outputs rays       (1, H, W, 2) fp32
          log_depth  (1, H, W)    fp32
          logits     (1, H, W)    fp32
          feature    (1, 1026, H//16, W//16) fp32    -- refinement condition

Weights and graph stay FP32 (upstream runs this head with autocast disabled).
ATC needs --precision_mode=allow_fp32_to_fp16 for this subgraph: with
must_keep_origin_dtype the Conv2D kernel selection fails on 310P (see the
compatibility notes in docs/npu-ada).
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from npu_om.common.model_setup import load_model
from npu_om.common.sdpa_patch import install


class PointHeadExport(nn.Module):
    def __init__(self, head, height, width):
        super().__init__()
        self.head = head
        self.height = height
        self.width = width

    def forward(self, tokens):
        rays, log_depth, logits, feature = self.head(tokens, self.height, self.width)
        return rays, log_depth, logits, feature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=512)
    args = parser.parse_args()

    install()
    model, _ = load_model(args.weights or None)
    head = model.point_head.float()
    head.eval()

    patches = (args.height // 16) * (args.width // 16)
    tokens = torch.randn(1, patches, 1024, dtype=torch.float32)
    wrapper = PointHeadExport(head, args.height, args.width)
    with torch.no_grad():
        outs = wrapper(tokens)
    print(
        "shapes: "
        + ", ".join(f"{tuple(o.shape)}" for o in outs)
        + " | rays sum=%.4f" % outs[0].sum().item()
    )
    torch.onnx.export(
        wrapper,
        (tokens,),
        args.out,
        input_names=["tokens"],
        output_names=["rays", "log_depth", "logits", "feature"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[onnx] wrote {args.out}")


if __name__ == "__main__":
    main()
