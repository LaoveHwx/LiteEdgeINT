#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <gem5-root> <workload> <output-dir> [workload-args...]"
  exit 1
fi

GEM5_ROOT="$1"
WORKLOAD="$2"
OUTPUT_DIR="$3"
shift 3
WORKLOAD_ARGS="$*"
GEM5_BIN="${GEM5_BIN:-}"
CONFIG="${GEM5_CONFIG:-}"
GEM5_SE_ARGS="${GEM5_SE_ARGS:-}"

if [ -z "$GEM5_BIN" ]; then
  for candidate in \
    "$GEM5_ROOT/build/X86/gem5.opt" \
    "$GEM5_ROOT/build/ARM/gem5.opt" \
    "$GEM5_ROOT/build/RISCV/gem5.opt" \
    "$GEM5_ROOT/build/NULL/gem5.opt"; do
    if [ -x "$candidate" ]; then
      GEM5_BIN="$candidate"
      break
    fi
  done
fi

if [ -z "$GEM5_BIN" ] || [ ! -x "$GEM5_BIN" ]; then
  echo "[ERROR] 未找到可执行 gem5.opt。请设置 GEM5_BIN=/path/to/gem5.opt 或检查 <gem5-root>/build/*/gem5.opt。"
  exit 1
fi

if [ -z "$CONFIG" ]; then
  for candidate in \
    "$GEM5_ROOT/configs/deprecated/example/se.py" \
    "$GEM5_ROOT/configs/example/se.py"; do
    if [ -f "$candidate" ]; then
      CONFIG="$candidate"
      break
    fi
  done
fi

if [ -z "$CONFIG" ] || [ ! -f "$CONFIG" ]; then
  echo "[ERROR] 未找到 gem5 SE 配置。请设置 GEM5_CONFIG=/path/to/se.py 或检查 <gem5-root>/configs/**/se.py。"
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
echo "[INFO] GEM5_BIN=$GEM5_BIN"
echo "[INFO] CONFIG=$CONFIG"
echo "[INFO] WORKLOAD=$WORKLOAD"
echo "[INFO] GEM5_SE_ARGS=$GEM5_SE_ARGS"
echo "[INFO] WORKLOAD_ARGS=$WORKLOAD_ARGS"
read -r -a GEM5_SE_ARGS_ARRAY <<< "$GEM5_SE_ARGS"
if [ -n "$WORKLOAD_ARGS" ]; then
  "$GEM5_BIN" -d "$OUTPUT_DIR" "$CONFIG" "${GEM5_SE_ARGS_ARRAY[@]}" -c "$WORKLOAD" -o "$WORKLOAD_ARGS"
else
  "$GEM5_BIN" -d "$OUTPUT_DIR" "$CONFIG" "${GEM5_SE_ARGS_ARRAY[@]}" -c "$WORKLOAD"
fi
