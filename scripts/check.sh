#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/6] Rust format check"
cargo fmt --all -- --check

echo "==> [2/6] Rust clippy (-D warnings)"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [3/6] Rust unit & integration tests"
cargo test --workspace

echo "==> [4/6] Python syntax & bytecode check (worker + tests)"
python3 -m compileall -q worker tests

echo "==> [5/6] Native Apple Silicon MetalFX build check"
if [[ "$(uname -s)-$(uname -m)" == "Darwin-arm64" ]]; then
  ./native/albedo-metalfx/build.sh
  ./native/albedo-metalfx/bin/albedo-metalfx info
else
  echo "  SKIP: native MetalFX requires macOS arm64"
fi

echo "==> [6/6] Blender 5.2 C++/Metal patch queue dry-run check"
BLENDER_SRC="${BLENDER_SRC:-}"
if [[ -z "$BLENDER_SRC" ]]; then
  for cand in "$HOME/Development/blender" "$ROOT/../blender" "$HOME/.gemini/antigravity/scratch/blender"; do
    if [[ -e "$cand/.git" ]]; then
      BLENDER_SRC="$cand"
      break
    fi
  done
fi
if [[ -z "$BLENDER_SRC" || ! -e "$BLENDER_SRC/.git" ]]; then
  echo "Set BLENDER_SRC to the Blender 5.2.6 checkout for gate 6" >&2
  exit 1
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/albedo-check.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
source "$ROOT/scripts/patch-queue.sh"
verify_queue "$ROOT" "$BLENDER_SRC" "$scratch" clean

echo "==> ALL STATIC & PATCH GATES PASSED!"
