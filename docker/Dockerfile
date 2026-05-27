FROM ubuntu:22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build gdb git python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/LiteEdgeINT
