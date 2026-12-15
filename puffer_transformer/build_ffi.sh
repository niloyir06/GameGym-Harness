#!/usr/bin/env bash
# Compile a GameGym dual-interface `game_core.h` into a Python ctypes shared library (`libgame.so`).
# Usage:
#   bash build_ffi.sh <path/to/game_core.h> <output_so>
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <game_core.h> <out_so>" >&2
    exit 1
fi

CORE_H="$(realpath "$1")"
OUT_SO="$2"

if [ ! -f "$CORE_H" ]; then
    echo "Error: game_core.h not found: $CORE_H" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE_DIR="$(dirname "$CORE_H")"
mkdir -p "$(dirname "$OUT_SO")"

CC_BIN="${CC:-$(command -v gcc || command -v clang || command -v cc)}"
if [ -z "$CC_BIN" ]; then
    echo "Error: no C compiler (gcc/clang/cc) found" >&2
    exit 1
fi

"$CC_BIN" -O3 -shared -fPIC -std=c11 \
    -Wall -Wno-unused-function -Werror=return-type -Werror=incompatible-pointer-types \
    -I"$SCRIPT_DIR/ocean/gamegym" \
    -I"$CORE_DIR" \
    -DGAMEGYM_CORE_HEADER="\"$CORE_H\"" \
    "$SCRIPT_DIR/ocean/gamegym/game_ffi.c" \
    -lm \
    -o "$OUT_SO"
