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
if [[ "$(uname -s)-$(uname -m)" == "Darwin-arm64" && -x "native/albedo-metalfx/build.sh" ]]; then
  ./native/albedo-metalfx/build.sh
  ./native/albedo-metalfx/bin/albedo-metalfx info
else
  echo "  SKIP: native MetalFX requires macOS arm64"
fi

echo "==> [6/6] Blender 5.2 C++/Metal patch queue dry-run check"
BLENDER_SRC="${BLENDER_SRC:-}"
if [[ -z "$BLENDER_SRC" ]]; then
  for cand in "$HOME/Development/blender" "$ROOT/../blender"; do
    if [[ -d "$cand/.git" ]]; then
      BLENDER_SRC="$cand"
      break
    fi
  done
fi
if [[ -n "$BLENDER_SRC" && -d "$BLENDER_SRC/.git" ]]; then
  PATCHES=(patches/blender-5.2/*.patch)
  if [[ -e "${PATCHES[0]}" ]]; then
    if [[ "${#PATCHES[@]}" -ne 28 ]]; then
      echo "ERROR: expected 28 patches, found ${#PATCHES[@]}" >&2
      exit 1
    fi
    # Patches 0001-0023 apply independently on upstream 7ff2de0b; 0024-0028 layer on top of 0001-0023.
    for p in "${PATCHES[@]:0:23}"; do
      git -C "$BLENDER_SRC" apply --check "$ROOT/$p"
      echo "  OK: $p"
    done
    # Verify full 28-patch sequential stack without mutating $BLENDER_SRC via a temporary git index.
    TMP_IDX="$(mktemp -t albedo-patch-idx.XXXXXX)"
    trap 'rm -f "$TMP_IDX"' EXIT
    cp "$BLENDER_SRC/.git/index" "$TMP_IDX"
    for p in "${PATCHES[@]}"; do
      GIT_INDEX_FILE="$TMP_IDX" git -C "$BLENDER_SRC" apply --cached "$ROOT/$p"
    done
    rm -f "$TMP_IDX"
    trap - EXIT
    echo "  OK: full 28-patch series applies cleanly in sequence"
  fi
else
  echo "  SKIP: set BLENDER_SRC=/path/to/blender-5.2-git to dry-run patch series"
fi

echo "==> ALL STATIC & PATCH GATES PASSED!"
