#!/bin/bash
# Rebuild every geometry OM from the real checkpoint, then run the numeric check.
# Runs INSIDE the acl container:  docker exec -d pi4om bash -c \
#   '. /work/env.sh; bash /work/atc/rebuild_all.sh > /work/om/rebuild.log 2>&1'
set -euo pipefail
source /work/env.sh

REPO=/work/repo
OM=/work/om
WEIGHTS=${WEIGHTS:-/work/weights/pi4_geom.safetensors}
SOC=${SOC:-Ascend310P1}
FRAMES=${FRAMES:-1}
HEIGHT=${HEIGHT:-288}
WIDTH=${WIDTH:-512}
RUN_VALIDATE=${RUN_VALIDATE:-1}

export PYTHONPATH="$REPO:/work:$PYTHONPATH"
mkdir -p "$OM"

echo "############ rebuild all OMs with $WEIGHTS ############"
WEIGHTS="$WEIGHTS" SOC="$SOC" FRAMES="$FRAMES" HEIGHT="$HEIGHT" WIDTH="$WIDTH" \
  bash "$REPO/npu_om/atc/build_encoder.sh"

WEIGHTS="$WEIGHTS" SOC="$SOC" FRAMES="$FRAMES" HEIGHT="$HEIGHT" WIDTH="$WIDTH" \
  bash "$REPO/npu_om/atc/build_geometry.sh"

echo "############ OM inventory ############"
ls -lh "$OM"/*.om

if [ "$RUN_VALIDATE" = "1" ]; then
  echo "############ numeric validation ############"
  python3 "$REPO/npu_om/validate/compare_geometry.py" \
    --weights "$WEIGHTS" --om-dir "$OM" \
    --frames "$FRAMES" --height "$HEIGHT" --width "$WIDTH" \
    --out "$OM/geometry_validation.json"
fi
echo "REBUILD_ALL_DONE"
