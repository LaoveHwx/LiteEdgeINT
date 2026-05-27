#!/usr/bin/env bash
set -euo pipefail

docker build -t liteedgeint-vm -f docker/Dockerfile .
docker run --rm -it -v "$PWD":/workspace/LiteEdgeINT liteedgeint-vm bash
