#!/usr/bin/env bash
set -euo pipefail

bash gem5_bridge/run_gem5_cpu.sh "${GEM5_ROOT:-/path/to/gem5}" ./runtime_cpp/build/int8_infer results/gem5
