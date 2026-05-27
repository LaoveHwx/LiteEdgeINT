#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <vm-source:user@host:/path/output> <local-dir>"
  exit 1
fi

VM_SOURCE="$1"
LOCAL_DIR="$2"
mkdir -p "$LOCAL_DIR"
scp -r "$VM_SOURCE" "$LOCAL_DIR"
