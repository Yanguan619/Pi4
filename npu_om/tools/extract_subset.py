"""Carve a subset out of a safetensors checkpoint, optionally converting dtype.

Used to move only the tensors the geometry path needs over a slow link:
tensors belonging to the OM subgraphs go out in fp16, CPU-side heads keep fp32.

Pure python + numpy: the relay host has no torch/safetensors installed.
"""

import argparse
import json
import struct
import sys

import numpy as np

DTYPE_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": None,  # handled specially
    "I64": np.int64,
    "I32": np.int32,
}
NP_TO_DTYPE = {np.dtype(np.float32): "F32", np.dtype(np.float16): "F16"}


def read_header(path):
    with open(path, "rb") as handle:
        raw = handle.read(8)
        (size,) = struct.unpack("<Q", raw)
        header = json.loads(handle.read(size).decode("utf-8"))
    return size, header


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument(
        "--fp16-prefix",
        action="append",
        default=[],
        help="prefix whose tensors are converted to fp16 (repeatable)",
    )
    parser.add_argument(
        "--fp32-prefix",
        action="append",
        default=[],
        help="prefix copied verbatim (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    header_size, header = read_header(args.src)
    data_start = 8 + header_size

    selected = {}
    stats = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        target = None
        for prefix in args.fp16_prefix:
            if name.startswith(prefix):
                target = np.dtype(np.float16)
                break
        if target is None:
            for prefix in args.fp32_prefix:
                if name.startswith(prefix):
                    target = np.dtype(info["dtype"] == "F16" and np.float16 or np.float32)
                    break
        if target is None:
            continue
        selected[name] = (info, target)

    payload = {}
    total = 0
    with open(args.src, "rb") as handle:
        for name, (info, target) in selected.items():
            begin, end = info["data_offsets"]
            handle.seek(data_start + begin)
            raw = handle.read(end - begin)
            source_dtype = DTYPE_TO_NP[info["dtype"]]
            if source_dtype is None:
                raise SystemExit(f"{name}: bf16 source not supported by this helper")
            array = np.frombuffer(raw, dtype=source_dtype).reshape(info["shape"])
            converted = array.astype(target, copy=False)
            blob = converted.tobytes()
            payload[name] = (converted.shape, converted.dtype, blob)
            total += len(blob)
            stats.append((name.split(".")[0], converted.dtype.name, len(blob)))

    by_group = {}
    for group, dtype, size in stats:
        key = (group, dtype)
        by_group[key] = by_group.get(key, 0) + size
    print(f"tensors selected: {len(selected)}")
    for (group, dtype), size in sorted(by_group.items()):
        print(f"  {group:24s} {dtype:8s} {size / 1024**2:9.1f} MiB")
    print(f"TOTAL {total / 1024**2:.1f} MiB")

    if args.dry_run:
        return 0

    new_header = {}
    offset = 0
    for name, (shape, dtype, blob) in payload.items():
        new_header[name] = {
            "dtype": NP_TO_DTYPE[np.dtype(dtype)],
            "shape": list(shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
    encoded = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)  # keep the data section 8-byte aligned

    with open(args.dst, "wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for name in payload:
            out.write(payload[name][2])
    print(f"wrote {args.dst} ({offset / 1024**2:.1f} MiB payload)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
