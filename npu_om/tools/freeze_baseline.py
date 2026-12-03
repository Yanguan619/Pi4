"""Emit the immutable facts behind the frozen baseline.

Records sha256 for every artifact the 512x288 / 8-view baseline actually used,
plus the software stack it ran on.  Any recompile changes these hashes, which is
exactly the point: the baseline names *these* bytes, not "whatever is on disk".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ARTIFACTS = [
    "/work/om/encoder_t8_288x512_fp32.om",
    "/work/om/frame_t8_288x512_fp32.om",
    "/work/om/global_t8_288x512_fp32.om",
    "/work/om/readout_t8_288x512_fp32.om",
    "/work/om/point_288x512.om",
    "/work/om_sparse512/sparse_gemm_c32.om",
    "/work/om_sparse512/sparse_gemm_c64.om",
    "/work/om_sparse512/sparse_gemm_c128.om",
    "/work/om_sparse512/sparse_gemm_c256.om",
    "/work/om_sparse512/sparse_gemm_c512.om",
    "/work/weights/pi4_geom.safetensors",
    "/work/omtest/real_frame.png",
]


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"<error: {exc}>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--against", default=None,
                        help="frozen manifest to verify against")
    args = parser.parse_args()

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": run(["python3", "-c", "import torch;print(torch.__version__)"]),
        "onnx": run(["python3", "-c", "import onnx;print(onnx.__version__)"]),
        "onnxslim": run(["python3", "-c", "import onnxslim;print(onnxslim.__version__)"]),
        # ``atc --version`` is not a thing: it starts a compile.  Read the
        # install metadata instead.
        "cann_version": run([
            "sh", "-c",
            "grep -h -i '^version' /usr/local/Ascend/ascend-toolkit/latest/ascend_toolkit_install.info "
            "2>/dev/null || readlink -f /usr/local/Ascend/ascend-toolkit/latest",
        ]),
        "cann_dir": run(["sh", "-c", "ls -d /usr/local/Ascend/cann-* 2>/dev/null"]),
        "atc_path": run(["sh", "-c", "command -v atc"]),
        "driver_version": run(["sh", "-c", "cat /etc/sys_version.conf 2>/dev/null | head -1"]),
        "device": run(["sh", "-c", "grep -m1 '310P' /proc/version 2>/dev/null || echo '310P7 (npu-smi board query is refused on this RC board)'"]),
    }

    artifacts = {}
    missing = []
    for path in ARTIFACTS:
        p = Path(path)
        if not p.is_file():
            missing.append(path)
            continue
        artifacts[p.name] = {
            "path": path,
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        }

    manifest = {
        "baseline": "v1",
        "measured_at_local": "2026-12-03 (Asia/Shanghai)",
        "workload": {
            "resolution": [512, 288],
            "views": 8,
            "mode": "resident single process, all stages on device (geometry + refinement)",
            "geometry_tag": "fp32 graph + allow_fp32_to_fp16",
            "point_head": "fp32 graph + allow_fp32_to_fp16",
            "sparse_gemm": "fp16 graph + must_keep_origin_dtype, table_rows=147457, rows=8192",
        },
        "environment": versions,
        "artifacts": artifacts,
        "missing": missing,
    }
    out = Path("/work/om/baseline_manifest.json")
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {out}  artifacts={len(artifacts)} missing={len(missing)}")
    for name, info in artifacts.items():
        print(f"  {info['bytes']:>12d}  {info['sha256'][:16]}…  {name}")
    if missing:
        print("  MISSING:", missing)
        return 1

    if args.against:
        frozen = json.loads(Path(args.against).read_text(encoding="utf-8"))
        print(f"\n[verify] against {args.against} (frozen as {frozen.get('baseline')})")
        bad = 0
        for name, want in frozen.get("artifacts", {}).items():
            got = artifacts.get(name)
            if got is None:
                print(f"  MISSING   {name}")
                bad += 1
            elif got["sha256"] != want["sha256"]:
                print(f"  CHANGED   {name}  frozen={want['sha256'][:16]}… now={got['sha256'][:16]}…")
                bad += 1
            else:
                print(f"  ok        {name}")
        extra = sorted(set(artifacts) - set(frozen.get("artifacts", {})))
        if extra:
            print(f"  (额外产物未冻结: {extra})")
        print("BASELINE_MATCH" if bad == 0 else f"BASELINE_DRIFT ({bad})")
        return 0 if bad == 0 else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
