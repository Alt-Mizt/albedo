# Blender 5.2 patch queue

The 18 patches target `blender-v5.2-release` at `7ff2de0b`. Each patch applies
to that revision independently. Use numeric order for the full build.
`E0` preserves the computation or scene semantics. The two `E1` changes
have different error models. 0002 changes the sampling distribution while
preserving the light-transport integral. Enabling 0017 quantizes texels
and can change the rendered integral.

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
| [0014](0014-cycles-metal-unified-memory-nocopy.patch) | `device/device.h`, `device/memory.cpp`, `metal/device_impl.h` and `.mm` | Let Metal own eligible read-only host pages and skip the initial upload copy. | E0 |
| [0015](0015-cycles-metal-queue-sync-coalescing.patch) | `metal/queue.h` and `.mm` | Wait directly on the shared event and remove an empty synchronization after image setup. | E0 |
| [0016](0016-cycles-albedo-shm-direct-export.patch) | `blender/output_driver.cpp` | Read full-frame linear Combined into a mapped `ALBEDO01` file and publish it atomically. | E0 |
| [0017](0017-cycles-image-8gb-fp16-budget.patch) | `blender/image.h`, `scene/image.cpp`, `image_cache.cpp`, `image_loader.h`, `image_oiio.h`, `util/image_metadata.h` | Optionally store scene-linear float color and environment images at half precision. | E0 off, E1 on |
| [0018](0018-cycles-persistent-camera-light-fast-sync.patch) | `blender/sync.cpp`, `sync.h`, `id_map.h`, `geometry.cpp`, `light.cpp` | Reuse persistent scene data for verified camera and direct light changes. | E0 |

## Check the queue

Run from the Albedo root. Set `BLENDER_SRC` to the unpatched checkout.
These checks leave the source files untouched.

```sh
set -eu
test "$(git -C "$BLENDER_SRC" rev-parse HEAD)" = 7ff2de0bb2c1752308c125a2c78ef6bd20d8156f
set -- "$PWD"/patches/blender-5.2/*.patch
test "$#" -eq 18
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

## Wave 3 engineering and validation

### 0014 · Unified memory ownership

Set `CYCLES_ALBEDO_METAL_NOCOPY=1` before allocation. Only a direct arm64
Metal device with unified memory, outside kernel or sample capture, can
create a dedicated anonymous mapping for `MEM_READ_ONLY`. The length must
be positive, page divisible and within `maxBufferLength`. MultiDevice
keeps its ordinary allocator. An aligned heap pointer or a stolen array
has no entry in the device's mapping table and cannot be wrapped.

1. The table owns each allocation until upload or host free. Both
   `mem_alloc` and first `mem_copy_to` reach `generic_alloc`. The base, exact
   length, alignment, device and absence of an existing shared alias must
   match. Failed wrapping retains the table owner through the stock copy.
2. On success the Metal deallocator block holds a shared owner independent
   of both Cycles objects. Only after checking `buffer.contents` does the
   allocator erase the table entry. Identical pointers skip the initial
   `memcpy`. Subsequent ordinary uploads already share the same bytes.
3. Normal resize and free clear the host alias without freeing shared
   storage. `host_only_resize` allocates separate pages while the old
   buffer remains readable. The next idle upload replaces the old sole
   resident allocation. `mem_free` schedules release via `generic_free`.
   The final owner calls `munmap` once, even if GPU release is delayed.

Test lengths one byte below and above a page, foreign aligned pointers,
failure before upload, failed buffer creation, repeated resize and retained
buffers. Check that the old bytes survive until the final release.

### 0015 · Command ordering

The queue closes its encoders, appends the same monotonic event signal,
commits, then waits on the event directly. This removes the listener's
dispatch and semaphore handoff. An unavailable event or wait API, or a
timeout, requires terminal command-buffer completion before cleanup. A
timeout alone never permits CPU reads. `load_image_info` already drains
pending work before editing shared bindings and encodes no further GPU
work. Only its trailing empty wait in `init_execution` is dropped.

Check compute → blit → signal → CPU read order, back-to-back batches,
empty queues, missing events, timeouts and errors. Repeat with profiling
and per-kernel debugging. Synchronized readbacks and capture fences remain.

### 0016 · Direct frame publication

Set `CYCLES_ALBEDO_SHM_OUT` to a writable file path. An unset or empty
value skips the export after the environment check. On little-endian macOS
and Linux the final full-frame, four-channel Combined pass goes directly
into a same-directory temporary mapping before PNG or EXR encoding.
The existing copy into Blender's RenderResult remains. Preview, bake and
partial tiles skip export. A reassembled full frame qualifies. Use a
distinct path per producer. The last complete layer or view wins.

The 32-byte header has `ALBEDO01` at offset 0, little-endian u32 width,
height, 4 and 1 at offsets 8, 12, 16 and 20, then u64 `16 × width × height`
at offset 24. Payload bytes are unmodified scene-linear float32 RGBA in
Cycles row order. Space is reserved before mapping. Only a successful
pass, unmap and close permit the final `rename`. A failed export falls
back to standard output and leaves the previous file in place.

Compare against `ShmFrameHeader::to_bytes` in `crates/albedo-proto/src/shm.rs`
and compare every payload bit, including negative and HDR values. Exercise
invalid dimensions, failed reads and failed renames. Check for stale files.

### 0017 · Texture budget

Set `CYCLES_ALBEDO_HALF_FLOAT_TEXTURES=1` before loading images. The full
image cache accepts ordinary Blender and OIIO sources with scene-linear
metadata. Channel-packed, data, 3D, tiled and mipmapped sources stay on
their original paths. Mark bump, displacement and other numerical maps
**Non-Color**. Image metadata cannot distinguish every downstream use
of a shared color image.

Both loaders decode and conform the original float format into temporary
storage. Cycles' `float_to_half_image` packs each scalar with a finite
range of ±65504. Resident texel storage falls from 4 to 2 bytes for
`FLOAT` → `HALF` and from 16 to 8 for `FLOAT4` → `HALF4`. A 2048² RGBA
image thus uses 32 MiB instead of 64 MiB. Peak decode memory includes
the float staging buffer. Check scalar and RGBA images, alpha, signed
HDR limits, excluded data maps, disabled flags and failed decodes.

### 0018 · Persistent camera and light updates

Enable `scene.render.use_persistent_data` and `CYCLES_ALBEDO_FAST_SYNC=1`
before the first offline sync. This works independently of 0012. A full
sync records the evaluated camera and unshared direct lights. Later
updates must match the graph, layer, evaluation, active camera and ID
session identities. The complete set of `DEG_id_type_updated` flags over
registered Blender IDs must equal the types seen by the updated-ID walk.
Only `ID_CA`, `ID_LA` and transform-only rig objects (`ID_OB`) qualify.

`BlenderSession::render` already synchronizes the camera before each view.
The short path reuses the light converter for unchanged light classes
without node trees, applies light transforms and clears consumed recalc
tags. It never sweeps unused objects after visiting only part of the scene.
First sync, frame changes, motion, simplification, multiview, instancing,
subdivision, layer attributes and ambiguous batches use the full path.
Compare against full sync for camera motion and light energy edits. Then
add and delete objects, swap the camera, change a modifier, material,
collection, world, node tree or image, and check full synchronization.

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

## Milestone 4 roofline QA

Use a fresh, dedicated worker with EEVEE and denoised MetalFX. The suite
purges orphans and opening a blend replaces the worker's scenes. With
`exec_safe` disabled it uses local Blender to construct the temporary
memory fixture. Set `ALBEDO_BLENDER` if Blender is outside the usual paths.

```sh
python3 tests/test_m4_roofline.py --socket "$ALBEDO_SOCKET"
python3 tests/test_m4_roofline.py --socket "$ALBEDO_SOCKET" \
  --tiger /path/to/panthera_tigris.blend --res 1920x1440
```

The JSON report compares six EEVEE views, both turbo color pipelines
and an eight-frame 45° sequence with a same-resolution 64-spp Cycles
reference. Burst speedup is frame count × reference RPC time divided
by total burst RPC time. Worker frame timings exclude client PNG checks.
The report records whether lookdev averaged under 50 ms. The sequence
uses 16 samples for warm-up and four thereafter. The memory fixture
requires at least three mesh merges, texture reduction and orphan removal.
The blind four-parameter solve must more than halve loss and gain over
3 dB PSNR. The optional tiger audit and renders run last.
