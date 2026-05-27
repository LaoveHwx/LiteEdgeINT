#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <gem5-root> <workload> <output-dir>"
  exit 1
fi

GEM5_ROOT="$1"
WORKLOAD="$2"
OUTPUT_DIR="$3"
GEM5_BIN="$GEM5_ROOT/build/ARM/gem5.opt"
CONFIG="$GEM5_ROOT/configs/example/se.py"

mkdir -p "$OUTPUT_DIR"
"$GEM5_BIN" -d "$OUTPUT_DIR" "$CONFIG" -c "$WORKLOAD"
