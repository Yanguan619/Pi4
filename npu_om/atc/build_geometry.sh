#!/bin/bash
# Build geometry-stage OMs: decoder blocks + point head.
# Runs INSIDE the acl container.
set -euo pipefail
source /work/env.sh

REPO=/work/repo
OM=/work/om
WEIGHTS=${WEIGHTS:-}
DTYPE=${DTYPE:-acfp16}
SOC=${SOC:-Ascend310P1}
FRAMES=${FRAMES:-"1"}
HEIGHT=${HEIGHT:-288}
WIDTH=${WIDTH:-512}
SKIP_EXPORT=${SKIP_EXPORT:-0}
ONLY=${ONLY:-all}
if [ -z "${PRECISION:-}" ]; then
  if [ "$DTYPE" = "fp32" ]; then PRECISION=allow_fp32_to_fp16; else PRECISION=must_keep_origin_dtype; fi
fi
POINT_PRECISION=${POINT_PRECISION:-allow_fp32_to_fp16}

mkdir -p "$OM"
# append, never overwrite -- ATC needs CANN's tbe path
export PYTHONPATH="$REPO:/work:$PYTHONPATH"

if [ "$ONLY" = "all" ] || [ "$ONLY" = "blocks" ]; then
  if [ "$SKIP_EXPORT" != "1" ]; then
    echo "=============== export blocks t=$FRAMES ==============="
    python3 "$REPO/npu_om/export/export_blocks.py" \
      --weights "$WEIGHTS" --outdir "$OM" --frames "$FRAMES" \
      --height "$HEIGHT" --width "$WIDTH" --dtype "$DTYPE"
  fi
  for NAME in frame global readout; do
    ONNX="$OM/${NAME}_t${FRAMES}_${HEIGHT}x${WIDTH}_${DTYPE}.onnx"
    echo "--- atc $NAME ---"
    atc --model="$ONNX" --framework=5 \
        --output="$OM/${NAME}_t${FRAMES}_${HEIGHT}x${WIDTH}_${DTYPE}" \
        --soc_version="$SOC" --precision_mode="$PRECISION" \
        --log=error 2>&1 | tail -12
    ls -lh "$OM/${NAME}_t${FRAMES}_${HEIGHT}x${WIDTH}_${DTYPE}.om"
  done
fi

if [ "$ONLY" = "all" ] || [ "$ONLY" = "point" ]; then
  if [ "$SKIP_EXPORT" != "1" ]; then
    echo "=============== export point head ==============="
    python3 "$REPO/npu_om/export/export_point_head.py" \
      --weights "$WEIGHTS" --out "$OM/point_${HEIGHT}x${WIDTH}.onnx" \
      --height "$HEIGHT" --width "$WIDTH"
  fi
  echo "--- atc point head (allow_fp32_to_fp16) ---"
  atc --model="$OM/point_${HEIGHT}x${WIDTH}.onnx" --framework=5 \
      --output="$OM/point_${HEIGHT}x${WIDTH}" \
      --soc_version="$SOC" --precision_mode="$POINT_PRECISION" \
      --log=error 2>&1 | tail -12
  ls -lh "$OM/point_${HEIGHT}x${WIDTH}.om"
fi

echo "BUILD_GEOMETRY_DONE"
