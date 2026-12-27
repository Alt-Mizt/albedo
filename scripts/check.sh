#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/5] Rust format check"
cargo fmt --all -- --check

echo "==> [2/5] Rust clippy (-D warnings)"
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [3/5] Rust unit & integration tests"
cargo test --workspace

echo "==> [4/5] Python syntax & bytecode check (worker + tests)"
python3 -m compileall -q worker tests

echo "==> [5/5] Blender 5.2 C++/Metal patch queue dry-run check"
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
    for p in "${PATCHES[@]}"; do
      git -C "$BLENDER_SRC" apply --check "$ROOT/$p"
      echo "  OK: $p"
    done
    git -C "$BLENDER_SRC" apply --check "${PATCHES[@]/#/$ROOT/}"
    echo "  OK: full patch series applies cleanly in sequence"
  fi
else
  echo "  SKIP: set BLENDER_SRC=/path/to/blender-5.2-git to dry-run patch series"
fi

echo "==> ALL STATIC & PATCH GATES PASSED!"
