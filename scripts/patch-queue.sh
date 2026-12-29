# Sourced by check.sh and build-patched-blender.sh (including macOS Bash 3).
# Only the scratch index sees new objects, even on a failed verification.
verify_queue() (
  local root=$1 src=$2 scratch=$3 mode=$4 patch name number i prefix=-1
  local objects idx base=HEAD
  objects=$(git -C "$src" rev-parse --path-format=absolute --git-path objects)
  idx=$(git -C "$src" rev-parse --path-format=absolute --git-path index)
  mkdir "$scratch/objects"
  export GIT_INDEX_FILE="$scratch/index" GIT_OBJECT_DIRECTORY="$scratch/objects"
  export GIT_ALTERNATE_OBJECT_DIRECTORIES="$objects"
  queue_git() { git --no-optional-locks -c "lfs.storage=$scratch/lfs" -C "$src" "$@"; }
  if [[ $(queue_git rev-parse HEAD) != 7ff2de0bb2c1752308c125a2c78ef6bd20d8156f ]]; then
    echo "Expected Blender 5.2.6 at 7ff2de0bb2c1" >&2
    exit 1
  fi
  if [[ $mode == prefix ]]; then
    # Caller has checked that the real index matches HEAD. Preserve its stat cache.
    # Prebuilt libraries can be plain directories occupying gitlink paths.
    # Check all tracked source files while leaving external dependencies alone.
    cp "$idx" "$GIT_INDEX_FILE"
    if queue_git diff --ignore-submodules=all --quiet --; then prefix=0; fi
  else
    queue_git read-tree HEAD
  fi
  local queue=("$root"/patches/blender-5.2/*.patch)
  if (( ${#queue[@]} < 43 )); then
    echo 'Incomplete Blender patch queue (need at least 0001..0043)' >&2
    exit 1
  fi
  for i in "${!queue[@]}"; do
    patch=${queue[i]}
    name=${patch##*/}
    printf -v number '%04d' "$((i + 1))"
    if [[ $name != "$number"-*.patch && $name != "$number.patch" ]]; then
      echo "Expected patch $number, found $name" >&2
      exit 1
    fi
    queue_git apply --cached --check "$patch"
    queue_git apply --cached "$patch"
    if [[ $mode == prefix && $prefix == -1 ]] && queue_git diff --ignore-submodules=all --quiet --; then
      prefix=$((i + 1))
      base=$(queue_git write-tree)
    fi
    printf '  OK: %s\n' "$name"
  done
  if [[ $mode == prefix ]]; then
    if (( prefix < 0 )); then
      echo 'Tracked changes do not match a clean patch prefix' >&2
      exit 1
    fi
    queue_git diff --cached --no-ext-diff --no-textconv --binary --no-renames "$base" -- > "$scratch/pending.diff"
    printf '%d\n' "$prefix" > "$scratch/prefix"
  fi
  echo "  OK: full ${#queue[@]}-patch series applies cleanly in sequence"
)
