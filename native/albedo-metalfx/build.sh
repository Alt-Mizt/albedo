#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/albedo_metalfx.mm"
OUT_DIR="${SCRIPT_DIR}/bin"
OUT_BIN="${OUT_DIR}/albedo-metalfx"

mkdir -p "${OUT_DIR}"

xcrun clang++ \
    -std=c++20 \
    -O3 \
    -Wall \
    -Wextra \
    -fobjc-arc \
    -framework Metal \
    -framework MetalFX \
    -framework Foundation \
    -framework CoreGraphics \
    -framework ImageIO \
    "${SRC}" \
    -o "${OUT_BIN}"

chmod +x "${OUT_BIN}"
echo "Built ${OUT_BIN}"
