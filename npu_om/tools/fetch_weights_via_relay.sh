#!/bin/bash
# Fetch the weight subset onto an air-gapped board, via a host that has egress.
#
# The 310P board's default gateway is the developer laptop, which has no usable
# outbound, and the relay's uplink measures ~0.37 MB/s regardless of parallelism
# (single stream, 4 parallel streams, legacy scp protocol all top out there).
# So: carve the subset (see extract_subset.py), split it into 16 MiB parts, pull
# them with retries (the relay drops long-lived connections), then push to the
# board over the LAN, which is fast (~40 MB/s).
#
# Usage: edit RELAY/BOARD/KH below, then run.
# Pull 16 MiB parts from the relay, retrying aggressively, then push to the board.
# Kept deliberately dumb: one stream at a time, resume by re-fetching the whole part.
set -u
KH="E:/Projects/Pi4/.upload/known_hosts"
SSH_OPTS="-o BatchMode=yes -o UserKnownHostsFile=$KH -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ServerAliveInterval=10 -o ServerAliveCountMax=6"
SCP_OPTS="-O $SSH_OPTS"
RELAY=310P-ema
BOARD=310PRC-24G-微店
cd /e/Projects/Pi4/.upload || exit 1
mkdir -p parts16

fetch_one() {
  name="$1"
  [ -s "parts16/$name" ] && [ "$(stat -c %s "parts16/$name" 2>/dev/null)" = "16777216" ] && return 0
  for attempt in $(seq 1 12); do
    rm -f "parts16/$name"
    if scp $SCP_OPTS "$RELAY:/data1/pi4relay/$name" "parts16/$name" 2>/dev/null; then
      size=$(stat -c %s "parts16/$name" 2>/dev/null || echo 0)
      if [ "$size" -ge 1000000 ]; then
        echo "[ok] $name $size $(date +%H:%M:%S)"
        return 0
      fi
    fi
    echo "[retry $attempt] $name $(date +%H:%M:%S)"
    sleep 4
  done
  echo "[FAIL] $name"
  return 1
}

LIST=$(ssh $SSH_OPTS "$RELAY" "ls -1 /data1/pi4relay/part_*" | tr -d '\r')
for remote in $LIST; do
  fetch_one "$(basename "$remote")"
done

echo "== assembling =="
cat parts16/part_* > pi4_geom.safetensors
ls -l pi4_geom.safetensors
sha256sum pi4_geom.safetensors
echo "expect 7d3a88484fce914c3708a4f901f2e27ae4e893facedcaa656d8c0063e95b1deb"
