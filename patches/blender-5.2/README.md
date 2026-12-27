# Blender 5.2 patch queue

The 13 patches target `blender-v5.2-release` at `7ff2de0b`. Each patch applies
to that revision independently. Use numeric order for the full build.
`E0` preserves the computation or scene semantics. `E1` preserves the
light-transport integral while changing the sampling distribution.

| Patch | Upstream files | Change | Class |
|---|---|---|---|
| [0001](0001-eevee-opaque-async-spec-loop.patch) | `eevee_shader.cc` | Queue both opaque and transmission deferred-light specializations inside the EEVEE loop. | E0 |
| [0002](0002-cycles-chiang-hair-m0-roughness-is.patch) | `bsdf_principled_hair_chiang.h` | Sample the primary Chiang lobe with `m0_roughness` to match the coated-hair PDF. | E1 |
| [0003](0003-cycles-metal-sort-retry-runtime-check.patch) | `integrator/state_flow.h` | Restore the partitioned sort count on texture retries only when the global counter exists. | E0 |
| [0004](0004-cycles-metal-state-size-volume-budget.patch) | `path_trace_work_gpu.cpp` | Budget both volume stacks at the actual allocated depth when choosing initial path capacity. | E0 |
| [0005](0005-gpu-metal-memory-statistics.patch) | `mtl_context.mm`, `mtl_backend.mm` | Report Metal working-set budget and remaining headroom in KiB. | E0 |
| [0006](0006-cycles-metal-set-accelerated-rt-and-compaction-tg.patch) | `path_trace_work_gpu.cpp`, `metal/kernel.mm` | Enable accelerated tile scheduling for MetalRT and tune M3/default path compaction to 512 threads. | E0 |
| [0007](0007-cycles-hair-topology-only-rebuild-and-metal-blas-offset.patch) | `blender/curves.cpp`, `scene/geometry.cpp` | Allow dynamic hair refits and reuse unchanged Metal bottom-level acceleration structures (BLAS) on offset-only moves. | E0 |
| [0008](0008-rna-attribute-readonly-cow-fix.patch) | `rna_attribute.cc`, `RNA_types.hh`, `RNA_access.hh`, `makesrna.cc`, `rna_access.cc`, `bpy_rna.cc` | Preserve shared attribute storage during the type probe, raw read and conversion loop of Python `foreach_get()`. | E0 |
| [0009](0009-background-skip-bl-ui-registration.patch) | `bpy/utils`, `bl_ui`, bundled add-ons and Cycles registration | Skip eager UI imports, panels and associated menu hooks in opt-in background workers. | E0 |
| [0010](0010-cycles-metal-hair-ribbon-fast-path.patch) | `kernel/device/metal/bvh.h`, `device/metal/bvh.mm` | Reuse clamped ribbon keys and reserve Metal hair buffers for all strands and motion steps. | E0 |
| [0011](0011-animrig-fcurve-amortized-capacity.patch) | `animrig/intern/fcurve.cc` | Grow the key array geometrically and reuse spare slots without changing DNA. | E0 |
| [0012](0012-cycles-persistent-dynamic-bvh-optin.patch) | `cycles/blender/sync.cpp` | Allow persistent offline renders to use dynamic BVHs, including the refit path in 0007. | E0 |
| [0013](0013-cycles-metal-simd-ballot-queue-counter.patch) | `integrator/state_flow.h` | Combine uniform Metal SIMD-group queue updates across main, shadow and sorted paths. | E0 |

## Check the queue

Run from the Albedo root. Set `BLENDER_SRC` to the unpatched checkout.
These checks leave the source files untouched.

```sh
set -eu
test "$(git -C "$BLENDER_SRC" rev-parse HEAD)" = 7ff2de0bb2c1752308c125a2c78ef6bd20d8156f
set -- "$PWD"/patches/blender-5.2/*.patch
test "$#" -eq 13
for patch do
  git -C "$BLENDER_SRC" apply --check "$patch"
done
git -C "$BLENDER_SRC" apply --check "$@"
```

For a build, apply the queue to a separate disposable checkout. Regenerate
RNA, rebuild the Python bindings and install the patched startup scripts,
bundled add-ons and Cycles kernels together. On Apple Silicon enable
`WITH_METAL_BACKEND` and `WITH_CYCLES_DEVICE_METAL`. A successful patch
check alone does not compile the Metal shaders.

## Build and validation notes

- **0001–0003.** Check both EEVEE specializations, coated and uncoated Chiang hair, and texture retries with local and global sorting. Include a scene with at least 300 shaders. The retry path in 0003 and the queue updates in 0013 share a header and modify separate code.
- **0004–0006.** Compare initial path capacity at volume depths 4 and 32. Later scene updates keep that capacity. Metal headroom saturates at zero above the recommended working set. Only iOS uses `os_proc_available_memory()`. Measure process memory separately. M1 and M2 retain their compaction settings. The M3/default branch also covers M4 in this revision.
- **0007–0008.** Hair refits require matching strand offsets, key count and curve shape. Offset-only changes refresh the top-level structure on Metal. Mixed Metal/Embree layouts still update geometry. Both generated and generic RNA iterator initializers must preserve the read-only hint. Check that indexed access, normal iteration and `foreach_set()` retain copy-on-write. Single-value attributes still materialize an array.
- **0009.** Set `BLENDER_ALBEDO_HEADLESS=1` before launching Blender with `--background`. The 79 Python files in `bl_ui` include the package initializer and `utils.py`, which stays available to `bl_operators.presets`. The skipped list contains 76 modules plus optional Freestyle. Check that `bl_ui.space_view3d` is absent from `sys.modules`, `bl_operators` is loaded and `bpy.context.scene.cycles` exists. Repeat without the flag to check normal CLI imports. Third-party add-ons may explicitly import UI modules.
- **0010.** For a segment from `k0` to `k1`, `ka = max(k0 - 1, first)` equals `k0` at the root and `kb = min(k1 + 1, last)` equals `k1` at the tip. Reusing the identical radius or static `float4` keeps all four Catmull–Rom inputs in order. A one-segment strand reads two distinct keys. The derivative, tangent normalization, signed projection divided by radius, clamp and motion interpolation are unchanged. Flat ribbons and round Catmull–Rom curves retain disk caps. Switching to `MTLCurveEndCapsNone` has no established endpoint-hit equivalence. Linear thick hair keeps spherical caps. For K keys on N strands, reserve K + 2N control points per cubic step or K per linear step and K − N indices shared across steps.
- **0011.** `MEM_allocN_len(bezt) / sizeof(BezTriple)` counts whole slots in either allocator. Doubling a full allocation gives O(N) total storage work for N sorted appends. Inserting earlier still shifts the suffix, and handle recalculation can still scan the curve. The blend writer saves only `totvert` entries. Compare edits with both allocators, including arbitrary exact sizes after load or resize, deletion, cyclic replacement and save/reload.
- **0012.** Set `CYCLES_ALBEDO_DYNAMIC_BVH=1` and enable `scene.render.use_persistent_data` before the first offline render. The underlying flag is `b_scene.r.mode & blender::R_PERSISTENT_DATA`. Otherwise offline renders stay static. Viewport debug settings and device refit checks are unchanged. Compare successive deformation renders with a topology edit that forces a rebuild. Measure traversal as well as build time.
- **0013.** Active lanes vote on the first active lane's kernel ID. A unanimous group uses [Metal’s active-lane sum](https://developer.apple.com/videos/play/tech-talks/10858/?time=1268) on the signed unit changes and elects one lane to issue the atomic. For N active lanes the delta is +N or −N modulo 2³², even when lane zero is absent. A full uniform 32-lane group issues one atomic per counter update. Mixed targets use individual atomics. Test partial masks, mixed IDs and both signs. Shadow slot allocation and shader sorting still use the original atomics.

## Live turbo QA

Use a dedicated worker with both MetalFX scalers available. The optional
tiger load replaces the worker's scenes and runs last.

```sh
python3 tests/test_m3_turbo_render.py --socket "$ALBEDO_SOCKET"
python3 tests/test_m3_turbo_render.py --socket "$ALBEDO_SOCKET" \
  --tiger /path/to/panthera_tigris.blend --res 1920x1440
```

The studio uses 640×480 at 64 spp for PNG and EXR references and 8 spp at
half scale for each turbo mode. Both modes must produce a full-size PNG,
a finite `ALBEDO01` RGBA float32 frame, at least 4× pixel reduction,
positive MetalFX time and at least 26 dB RGB PSNR. The tiger defaults to
1280×960 at 64 versus 16 spp. Its projected eye region is measured in the
same full-frame PNGs. MAE uses normalized RGB. Speedup divides the stock
PNG RPC wall time by the turbo RPC wall time including shared-memory output.
The EXR render, eye projection and client-side scoring are outside that ratio.
