#!/usr/bin/env bash
set -euo pipefail

cmake -S runtime_cpp -B runtime_cpp/build
cmake --build runtime_cpp/build -j
