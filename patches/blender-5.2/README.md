# Blender 5.2 C++/Metal Surgical Patch Queue

Albedo keeps its upstream Blender 5.2 modifications as a razor-thin, independently testable patch stack against `blender-v5.2-release` (commit `7ff2de0b`) so every release rebases cleanly onto Blender 5.3 / 5.4 / 6.0 and pure bug fixes can be contributed directly upstream.

## Verified Patch Queue

| Patch | File(s) in `blender-v5.2-release` | Bug / Bottleneck | Fidelity Class |
|---|---|---|---|
| `0001-eevee-opaque-async-spec-loop.patch` | `source/blender/draw/engines/eevee/eevee_shader.cc:302-310` | `handles.append(...)` sits outside `for (bool use_transmission : {false, true})`, skipping opaque deferred-light async precompilation | `E0` (bug fix) |
| `0002-cycles-chiang-hair-m0-roughness-is.patch` | `intern/cycles/kernel/closure/bsdf_principled_hair_chiang.h:388-394` | Primary lobe `p == 0` samples with `bsdf->v` instead of `bsdf->m0_roughness`, creating an estimator PDF mismatch when `Coat > 0` | `E1` (bug fix) |
| `0003-cycles-metal-sort-retry-runtime-check.patch` | `intern/cycles/kernel/integrator/state_flow.h:107-117` | Texture-miss retry checks compile-time `#if !defined(__KERNEL_LOCAL_ATOMIC_SORT__)` instead of runtime `sort_key_counter != nullptr`, risking index collision at `>= 300` shaders | `E0` (bug fix) |
| `0004-cycles-metal-state-size-volume-budget.patch` | `intern/cycles/integrator/path_trace_work_gpu.cpp:23-73` | `estimate_single_state_size()` hardcodes `KERNEL_STRUCT_VOLUME_STACK_SIZE 4` while real allocations use up to 32 (up to `1.75 GiB` unbudgeted RAM on 8 GB Apple Silicon) | `E0` (memory fix) |
| `0005-gpu-metal-memory-statistics.patch` | `source/blender/gpu/metal/mtl_context.mm:460-465`, `mtl_backend.mm:527` | Implements `MTLContext::memory_statistics_get()` using `MTLDevice.recommendedMaxWorkingSetSize` + `currentAllocatedSize` instead of returning `0` | `E0` (telemetry) |
| `0006-cycles-metal-set-accelerated-rt-and-compaction-tg.patch` | `intern/cycles/integrator/path_trace_work_gpu.cpp:371`, `intern/cycles/device/metal/kernel.mm:50-98` | Includes `BVH_LAYOUT_METAL` in `set_accelerated_rt()` and raises M3/M4 stream-compaction threadgroup size from `{64, 64}` to `{512, 512}` | `E0` (speedup) |
| `0007-cycles-hair-topology-only-rebuild-and-metal-blas-offset.patch` | `intern/cycles/blender/curves.cpp:1195-1215`, `intern/cycles/scene/geometry.cpp:413-425,1091` | Allows dynamic hair refits for position and radius edits and reuses unchanged Metal BLAS when only the primitive offset moves | `E0` (sync speedup) |
| `0008-rna-attribute-readonly-cow-fix.patch` | `rna_attribute.cc`, `RNA_types.hh`, `RNA_access.hh`, `makesrna.cc`, `rna_access.cc`, `bpy_rna.cc` | Avoids unsharing attribute arrays during the Python type probe, raw read and conversion loop of `foreach_get()` | `E0` (memory/speedup) |

## Checking the queue

Run from the Albedo root with `BLENDER_SRC` pointing to the Blender checkout.
The two checks cover independent application and the complete ordered stack.

```sh
set -eu
set -- "$PWD"/patches/blender-5.2/*.patch
test "$#" -eq 8
for patch do
  git -C "$BLENDER_SRC" apply --check "$patch"
done
git -C "$BLENDER_SRC" apply --check "$@"
```

## Build and validation notes

- **0004** uses the allocated depth of both the main and shadow volume stacks when the queue chooses its initial path capacity. The existing policy keeps that capacity across later scene updates.
- **0005** reports the Metal working set budget and remaining headroom in KiB. Allocations can exceed the recommendation, so free space saturates at zero. The Apple SDK marks `os_proc_available_memory()` unavailable on macOS. Only the iOS guard uses it. Session memory limits still need process telemetry.
- **0006** follows the existing M3/default architecture case, which also covers M4 in this revision. M1 and M2 keep their tuning. Check dispatch timings and image fidelity on hardware after building.
- **0007** compares curve shape, total key count and strand offsets before socket transfer. Static BVHs still rebuild on genuine geometry edits. Metal-only layouts refresh the TLAS for offset changes. Mixed Metal/Embree layouts also update geometry because Embree stores offsets there.
- **0008** requires regenerating RNA and rebuilding the Python bindings. Both the generic and generated collection initializers reset the iterator. They must preserve the read-only hint. Blender 5.2 stores a `void *` inside `Attribute::ArrayData`, so a const variant reference works without a cast. Indexed access, ordinary iteration and `foreach_set()` retain copy-on-write. Single-value storage still follows Blender's array materialization path.
