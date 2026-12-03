import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Pi4 geometry and motion inference")
    parser.add_argument("input", type=Path, help="image, image directory, or video")
    parser.add_argument(
        "--weights",
        default="yyfz233/Pi4",
        help="local weight file/directory or Hugging Face model ID (default: %(default)s)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--query-frame", type=int, help="tracking query index after frame sampling"
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="input frame sampling stride (default: 1)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="optional limit on sampled input frames (default: all frames)",
    )
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="export browser-viewer data with a 40 MB point-cloud budget",
    )
    parser.add_argument("--device", type=str, default="npu", help="device to run the model on")
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"Choose a new output directory: {arguments.output}")

    import torch

    if arguments.device == "npu":
        import torch_npu  # noqa: I001
        from torch_npu.contrib import transfer_to_npu # noqa: I001
        torch_npu.npu.set_compile_mode(jit_compile=False)

    from pi4 import Pi4
    from pi4.io import load_images
    from pi4.visualization import save_visualization

    frames, metadata = load_images(
        arguments.input,
        stride=arguments.stride,
        max_frames=arguments.max_frames,
        max_size=arguments.max_size,
    )
    print(
        f"Processing {len(frames)} frames at {frames.shape[2]}x{frames.shape[1]} "
        f"in one forward (frame cap: {arguments.max_frames or 'all'}, stride: {arguments.stride}).",
        flush=True,
    )
    images = (
        torch.from_numpy(frames.copy())
        .permute(0, 3, 1, 2)
        .float()
        .div_(255)
        .unsqueeze(0)
        .to(arguments.device)
    )
    # The published geometry-only checkpoint has no motion weights; strict=True
    # would refuse it. Whatever stays on `meta` is that branch, which forward
    # only touches when tracking is requested.
    model = Pi4.from_pretrained(arguments.weights, strict=False)
    if any(p.is_meta for p in model.parameters()):
        if arguments.query_frame is not None:
            raise SystemExit("checkpoint has no motion weights; drop --query-frame")
        model.motion_decoder = model.tracker = model.motion_mask = None
    model = model.float().cuda()
    prediction = model(images, query_frame=arguments.query_frame)
    scene = save_visualization(
        arguments.output, frames, prediction, metadata, viewer=arguments.viewer
    )
    if arguments.viewer:
        print(f"Viewer: python viewer/serve.py {arguments.output}")
    print(f"Pi4: {len(frames)} images, {scene['preview']['points']} preview points")
    print(arguments.output.resolve())


if __name__ == "__main__":
    main()
