#!/usr/bin/env bash
# Compile a GameGym dual-interface `game_core.h` into a standalone headless PufferLib-Transformer binary.
# Usage:
#   bash build_gamegym.sh <path/to/game_core.h> <output_bin> [--arch=sm_89|native] [--debug]
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <game_core.h> <out_bin> [--arch=sm_89|native] [--debug]" >&2
    exit 1
fi

CORE_H="$(realpath "$1")"
OUT_BIN="$2"
shift 2

ARCH="${NVCC_ARCH:-}"
OPT_FLAGS="-O2 --threads 0"
while [ $# -gt 0 ]; do
    case "$1" in
        --arch=*) ARCH="${1#--arch=}" ;;
        --debug)  OPT_FLAGS="-O0 -g" ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
    shift
done

if [ ! -f "$CORE_H" ]; then
    echo "Error: game_core.h not found: $CORE_H" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(dirname "$OUT_BIN")"
mkdir -p "$OUT_DIR"

if [ -z "$ARCH" ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        ARCH="native"
    else
        ARCH="sm_89"
    fi
fi

NVCC_BIN="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
if [ ! -x "$NVCC_BIN" ]; then
    echo "Error: nvcc not found" >&2
    exit 1
fi
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$NVCC_BIN")")}"

# NCCL include/lib discovery (system apt libnccl-dev, CUDA_HOME/lib + lib64, or Python wheel fallback)
NCCL_IFLAG=""
NCCL_LFLAG=""
NCCL_LIB="-lnccl"
for dir in /usr/include "$CUDA_HOME/include" "$CUDA_HOME/targets/x86_64-linux/include" /usr/local/cuda/include; do
    if [ -f "$dir/nccl.h" ]; then NCCL_IFLAG="-I$dir"; break; fi
done
for dir in /usr/lib/x86_64-linux-gnu "$CUDA_HOME/lib" "$CUDA_HOME/lib64" /usr/local/cuda/lib /usr/local/cuda/lib64; do
    if [ -f "$dir/libnccl.so" ]; then
        NCCL_LFLAG="-L$dir -Xlinker=-rpath=$dir"
        NCCL_LIB="-lnccl"
        break
    elif [ -f "$dir/libnccl.so.2" ]; then
        NCCL_LFLAG="-L$dir -Xlinker=-rpath=$dir"
        NCCL_LIB="-l:libnccl.so.2"
        break
    fi
done
if [ -z "$NCCL_IFLAG" ]; then
    NCCL_IFLAG="$(python3 -c "import nvidia.nccl, os; print('-I' + os.path.join(nvidia.nccl.__path__[0], 'include'))" 2>/dev/null || true)"
fi
if [ -z "$NCCL_LFLAG" ]; then
    NCCL_DIR="$(python3 -c "import nvidia.nccl, os; print(os.path.join(nvidia.nccl.__path__[0], 'lib'))" 2>/dev/null || true)"
    if [ -n "$NCCL_DIR" ] && [ -d "$NCCL_DIR" ]; then
        NCCL_LFLAG="-L$NCCL_DIR -Xlinker=-rpath=$NCCL_DIR"
        if [ ! -f "$NCCL_DIR/libnccl.so" ] && [ -f "$NCCL_DIR/libnccl.so.2" ]; then
            NCCL_LIB="-l:libnccl.so.2"
        fi
    fi
fi

NVCC_CMD=("$NVCC_BIN")
if command -v ccache >/dev/null 2>&1; then
    export CCACHE_COMPILERCHECK=content
    NVCC_CMD=(ccache "$NVCC_BIN")
fi

CORE_DIR="$(dirname "$CORE_H")"
CFG_DIR="$SCRIPT_DIR/config"

"${NVCC_CMD[@]}" $OPT_FLAGS -arch="$ARCH" -std=c++17 \
    -I"$SCRIPT_DIR" \
    -I"$SCRIPT_DIR/src" \
    -I"$SCRIPT_DIR/ocean/gamegym" \
    -I"$SCRIPT_DIR/headless_inc" \
    -I"$CORE_DIR" \
    -I"$CUDA_HOME/include" \
    -I"$CUDA_HOME/include/cccl" \
    $NCCL_IFLAG \
    -DENV_HEADER="\"ocean/gamegym/gamegym.h\"" \
    -DGAMEGYM_CORE_HEADER="\"$CORE_H\"" \
    -DPUFFER_ENV_NAME="\"gamegym\"" \
    -DPUFFER_DEFAULT_CONFIG_DIR="\"$CFG_DIR\"" \
    -DPUFFERLIB_BUILD_MAIN \
    -Xcompiler=-DPLATFORM_DESKTOP \
    -Xcompiler=-fopenmp \
    -Xcompiler=-Wno-narrowing \
    -Xcompiler=-Wno-unreachable-code \
    --diag-suppress=2361 \
    --diag-suppress=111 \
    --diag-suppress=128 \
    "$SCRIPT_DIR/src/pufferl.cu" \
    -L"$CUDA_HOME/lib64" \
    $NCCL_LFLAG \
    -lcudart $NCCL_LIB -lnvidia-ml -lcublas -lcusolver -lcurand \
    -lm -Xlinker=-lpthread -Xlinker=-lgomp \
    -o "$OUT_BIN"
