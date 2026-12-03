#!/bin/bash
# Build the encoder ONNX -> OM for one or more frame counts.
# Runs INSIDE the acl container; all paths are container paths.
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
if [ -z "${PRECISION:-}" ]; then
  if [ "$DTYPE" = "fp32" ]; then PRECISION=allow_fp32_to_fp16; else PRECISION=must_keep_origin_dtype; fi
fi

mkdir -p "$OM"
# NOTE: append, never overwrite -- ATC needs CANN's tbe path from PYTHONPATH
export PYTHONPATH="$REPO:/work:$PYTHONPATH"

for T in $FRAMES; do
  NAME="encoder_t${T}_${HEIGHT}x${WIDTH}_${DTYPE}"
  ONNX="$OM/$NAME.onnx"

  if [ "$SKIP_EXPORT" != "1" ]; then
    echo "=============== export $NAME ==============="
    python3 "$REPO/npu_om/export/export_encoder.py" \
      --weights "$WEIGHTS" --out "$ONNX" --frames "$T" \
      --height "$HEIGHT" --width "$WIDTH" --dtype "$DTYPE"
  else
    echo "=============== reuse $ONNX ==============="
  fi

  echo "--- atc $NAME (soc=$SOC) ---"
  atc --model="$ONNX" --framework=5 --output="$OM/$NAME" --soc_version="$SOC" \
      --input_format=NCHW --precision_mode="$PRECISION" \
      --log=error 2>&1 | tail -25
  ls -lh "$OM/$NAME.om"
done
echo "BUILD_ENCODER_DONE"
