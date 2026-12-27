#!/usr/bin/env bash
# Build from an existing Blender 5.2 checkout. Compatible with macOS Bash 3.2.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-patched-blender.sh [options]
  --blender-src PATH  Blender 5.2 checkout (default: $BLENDER_SRC or ../blender)
  --build-dir PATH    Out-of-tree build (default: build-albedo beside checkout)
  --jobs N            Upper bound on concurrent jobs (also capped by CPU and RAM)
  --skip-update       Use installed dependencies instead of updating libraries
  --dry-run           Check the checkout, patch queue and tools, print the plan
  --apply-only        Apply patches without updating libraries or compiling
  --headless          Disable the UI on macOS (always headless on Linux)
  -h, --help          Show this help

Use a disposable checkout of blender-v5.2-release. The script leaves HEAD
detached at albedo-blender-5.2-patched with the queue applied in the worktree.
Linux arm64 requires system development packages or a local lib/linux_arm64.
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
require() { command -v "$1" >/dev/null || die "Missing tool: $1"; }
run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if (( ! dry )); then "$@"; fi
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
src=${BLENDER_SRC:-"$root/../blender"}
build=
jobs=
dry=0
apply_only=0
skip_update=0
update_libs=1
headless=OFF
while (( $# )); do
  case "$1" in
    --blender-src|--build-dir|--jobs)
      [[ -n ${2:-} && $2 != --* ]] || die "$1 needs a value"
      case "$1" in
        --blender-src) src=$2 ;;
        --build-dir) build=$2 ;;
        --jobs) jobs=$2
          [[ $jobs =~ ^[1-9][0-9]{0,8}$ ]] || die "--jobs requires a positive integer" ;;
      esac
      shift ;;
    --dry-run) dry=1 ;;
    --apply-only) apply_only=1 ;;
    --skip-update) skip_update=1 ;;
    --headless) headless=ON ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (see --help)" ;;
  esac
  shift
done

require git
src=$(cd "$src" && pwd -P) || die "Set --blender-src to a Blender 5.2 checkout"
branch=albedo-blender-5.2-patched
scratch=$(mktemp -d "${TMPDIR:-/tmp}/albedo-queue.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
# Git status/diff can otherwise refresh the index or write LFS objects on a dry run.
repo() { git --no-optional-locks -c "lfs.storage=$scratch/lfs" -C "$src" "$@"; }
[[ $(repo rev-parse --show-toplevel) == "$src" ]] || die "Expected the root of a Git worktree"
grep -Eq '^#define BLENDER_VERSION[[:space:]]+502$' \
  "$src/source/blender/blenkernel/BKE_blender_version.h" || die "Expected Blender 5.2"
base=$(repo rev-parse --verify HEAD)
printf 'Blender 5.2 at %s (%s)\n' "$src" "$base"
repo diff --cached --quiet HEAD -- || die "Resolve staged changes before patching"
if repo show-ref --verify --quiet "refs/heads/$branch"; then
  [[ $(repo rev-parse "refs/heads/$branch") == "$base" ]] ||
    die "$branch already points to a different commit"
fi

queue=("$root"/patches/blender-5.2/*.patch)
(( ${#queue[@]} == 23 )) || die "Expected exactly twenty-three Blender patches"
pending=()
applied=()
for i in "${!queue[@]}"; do
  patch=${queue[i]}
  name=${patch##*/}
  printf -v number '%04d' "$((i + 1))"
  [[ $name == "$number"-*.patch || $name == "$number.patch" ]] || die "Expected patch $number"
  if repo apply --check "$patch" 2>"$scratch/check"; then
    pending+=("$patch")
    echo "Ready: $name"
  elif repo apply --reverse --check "$patch" 2>/dev/null; then
    applied+=("$patch")
    echo "Already applied: $name"
  else
    cat "$scratch/check" >&2
    die "Patch does not apply cleanly: $name"
  fi
done

# Reconstruct the expected index outside the checkout. A reverse check alone
# would also accept unrelated edits elsewhere in an already patched file.
check_worktree() (
  if (( ${#applied[@]} )); then
    local objects index
    objects=$(repo rev-parse --path-format=absolute --git-path objects)
    index=$(repo rev-parse --path-format=absolute --git-path index)
    cp "$index" "$scratch/index"
    mkdir "$scratch/objects"
    export GIT_INDEX_FILE="$scratch/index" GIT_OBJECT_DIRECTORY="$scratch/objects"
    export GIT_ALTERNATE_OBJECT_DIRECTORIES="$objects"
    for patch in "${applied[@]}"; do
      if ! repo apply --cached --check --reverse "$patch" 2>/dev/null; then
        repo apply --cached "$patch"
      fi
    done
  fi
  repo diff --quiet -- || die "Tracked changes outside the patch queue. Use a clean checkout."
)
check_worktree
if (( ${#pending[@]} )); then repo apply --check "${pending[@]}"; fi

check_space() {
  local path=$1 kb
  (( dry || apply_only )) && return 0
  while [[ ! -d $path ]]; do path=$(dirname "$path"); done
  kb=$(df -Pk "$path" | awk 'END {print $4}')
  [[ $kb =~ ^[0-9]+$ ]] || die "Cannot determine free space on $path"
  (( kb >= 20 * 1024 * 1024 )) ||
    die "Only $((kb / 1024 / 1024)) GiB free on $path. Building requires at least 20 GiB."
}

if (( ! apply_only )); then
  require python3
  build=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' \
    "${build:-$src/../build-albedo}")
  [[ $build != "$src" && ! -f $build ]] || die "Choose a separate build directory"
  check_space "$build"
  require cmake
  require "${CC:-cc}"
  require "${CXX:-c++}"
  cmake_version=$(cmake --version | awk 'NR == 1 {print $3}')
  echo "CMake $cmake_version"
  [[ $cmake_version =~ ^([0-9]+)\.([0-9]+) ]] &&
    (( BASH_REMATCH[1] > 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 21) )) ||
    die "Blender 5.2 needs CMake 3.21 or newer"
  "${CC:-cc}" --version | sed -n '1p'
  "${CXX:-c++}" --version | sed -n '1p'
  generator='Unix Makefiles'
  if command -v ninja >/dev/null; then generator=Ninja; fi
  if [[ -f $build/CMakeCache.txt ]]; then
    grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$src" "$build/CMakeCache.txt" ||
      die "CMake cache belongs to another checkout"
    generator=$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$build/CMakeCache.txt")
  fi
  case "$generator" in
    Ninja) require ninja ;;
    'Unix Makefiles') require make ;;
    *) die "Unsupported generator: $generator" ;;
  esac
  options=(-DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$build/bin"
           -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DWITH_CYCLES=ON)
  platform="$(uname -s)-$(uname -m)"
  case "$platform" in
    Darwin-arm64)
      options+=(-DCMAKE_OSX_ARCHITECTURES=arm64 -DWITH_CYCLES_DEVICE_METAL=ON
                -DWITH_METAL_BACKEND=ON "-DWITH_HEADLESS=$headless") ;;
    Linux-x86_64|Linux-aarch64|Linux-arm64)
      options+=(-DWITH_HEADLESS=ON -DWITH_INSTALL_PORTABLE=ON)
      if [[ $platform != Linux-x86_64 ]] && ! grep -q 'path = lib/linux_arm64' "$src/.gitmodules"; then
        update_libs=0
        if [[ ! -d $src/lib/linux_arm64 ]]; then
          echo 'Linux arm64: using system libraries (see build_files/build_environment/install_linux_packages.py)'
          options+=(-DWITH_LIBS_PRECOMPILED=OFF)
        fi
      fi ;;
    *) die "Unsupported platform: $platform" ;;
  esac
  if (( ! skip_update )); then
    check_space "$src"
    git lfs version || die "Install Git LFS for library updates"
    [[ -f $src/build_files/utils/make_update.py ]] || die "Missing Blender update script"
  fi
  # Use current CPU affinity and respect container memory limits on cloud hosts.
  cpus=$(getconf _NPROCESSORS_ONLN)
  if command -v nproc >/dev/null; then cpus=$(nproc); fi
  ram=$(python3 -c '
import os
from pathlib import Path
size = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    try:
        size = min(size, int(Path(path).read_text()))
    except (ValueError, OSError):
        pass
print(size)')
  limit=$((ram * 2 / (5 * 1024 * 1024 * 1024)))
  if (( limit < 1 )); then limit=1; fi
  if (( limit > cpus )); then limit=$cpus; fi
  if [[ -z $jobs ]] || (( jobs > limit )); then jobs=$limit; fi
  echo "$platform, $generator, $cpus CPUs, $((ram / 1024 / 1024)) MiB RAM, $jobs jobs"
fi

if ! repo show-ref --verify --quiet "refs/heads/$branch"; then
  run git -C "$src" branch --no-track "$branch" "$base"
fi
if repo symbolic-ref -q HEAD >/dev/null; then
  run git -C "$src" checkout --detach "refs/heads/$branch"
fi
if (( ${#pending[@]} )); then run git -C "$src" apply "${pending[@]}"; fi
if (( apply_only )); then exit 0; fi

if (( ! skip_update )); then
  # Pin the verified commit and hydrate release assets without the test corpus.
  if (( update_libs )); then
    (run cd "$src" && run python3 -B build_files/utils/make_update.py --no-blender)
  fi
  run git -C "$src" lfs pull '--exclude=tests/**'
  check_space "$build"
fi
run cmake -S "$src" -B "$build" -G "$generator" "${options[@]}"
run cmake --build "$build" --target install -j "$jobs"
if (( ! dry )); then echo "Installed under $build/bin"; fi
