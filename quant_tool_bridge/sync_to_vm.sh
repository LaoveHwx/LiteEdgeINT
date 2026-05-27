#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <vm-target:user@host:/path/LiteEdgeINT> <local-path>"
  exit 1
fi

VM_TARGET="$1"
LOCAL_PATH="$2"
scp -r "$LOCAL_PATH" "$VM_TARGET"
