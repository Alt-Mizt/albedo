# Blender 5.2 patch queue

The 47 patches target `blender-v5.2-release` at `7ff2de0bb2c1`. Patches `0001`–`0023`
apply to that revision independently. Patches `0024`–`0047` build on the earlier stack.
Use numeric order for the full build. Wave 9 adds five opt-in experiments (`0039`–`0043`).
Wave 10 adds `0044`–`0047` (default-on strict `E0` Metal PSO specialization & fast shaders,
albedo-demodulated `4× RGSS` native edge reconstruction + reactive dynamic motion, GPU-side
correlated residual control variate, and opt-in unbiased spatiotemporal ReSTIR GI).
`E0` preserves computation or scene semantics. `E1` preserves the unbiased
light-transport integral. Treat `0017` and `0021` as precision changes.
`P0` marks a preview targeting perceptual parity. Certification requires
the PSNR, LPIPS, crop and blinded verification gates in [SPEC.md](../../SPEC.md).
The class column records design targets.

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
| [0017](0017-cycles-image-8gb-fp16-budget.patch) | `blender/image.h`, `scene/image.cpp`, `image_cache.cpp`, `image_loader.h`, `image_oiio.h`, `util/image_metadata.h` | Optionally store scene-linear float color and environment images at half precision. | E0 off, reduced precision on |
| [0018](0018-cycles-persistent-camera-light-fast-sync.patch) | `blender/sync.cpp`, `sync.h`, `id_map.h`, `geometry.cpp`, `light.cpp` | Reuse persistent scene data for verified camera and direct light changes. | E0 |
| [0019](0019-cycles-metal-inprocess-metalfx-denoiser.patch) | `device/metal/albedo_metalfx_denoiser.{h,mm}`, `integrator/denoiser_gpu.{h,cpp}`, `device/CMakeLists.txt` | Run Apple `MTLFXTemporalDenoisedScaler` / `MTLFXSpatialScaler` directly on live GPU `RenderBuffers` inside one `MTLCommandBuffer` (weak-linked `MetalFX`). | E0 off, P0 on |
| [0020](0020-cycles-metal-restir-di.patch) | `kernel/light/albedo_restir_di.h`, `kernel/data_template.h`, `kernel/integrator/shade_surface.h`, `scene/integrator.cpp` | Opt-in strictly unbiased `E1` M-candidate direct-light RIS / ReSTIR-DI on Metal GPU (preserving original `ls.pdf` in MIS). | E0 off, E1 on |
| [0021](0021-cycles-metal-astc-bc7-textures.patch) | `scene/albedo_ktx2_loader.{h,cpp}`, `util/types_image.h`, `device/metal/device_impl.mm`, `scene/image*.cpp` | Opt-in zero-decompression KTX2 hardware ASTC 4×4 and BC7 texture upload directly into Metal GPU VRAM (`4×–16×` VRAM savings). | E0 off, reduced precision on |
| [0022](0022-cycles-metal-hash-radiance-cache.patch) | `kernel/integrator/albedo_nrc.h`, `kernel/types.h`, `integrator/path_trace_work_gpu.{h,cpp}`, `kernel/integrator/shade_surface.h` | Opt-in 12 MiB lock-free multi-resolution spatial hash-grid radiance cache terminating diffuse/rough-hair bounces `≥ 2` in `O(1)`. | E0 off, P0 on |
| [0023](0023-cycles-metal-wavefront-prb.patch) | `kernel/integrator/albedo_prb.h`, `integrator/albedo_prb_host.{h,cpp}`, `integrator/path_trace_work_gpu.{h,cpp}`, `kernel/integrator/shade_*.h` | Opt-in 2-pass `O(1)`-memory Wavefront Path-Replay Backpropagation differentiating Principled BSDF, Principled Hair `melanin`, UV texels, lights, and shading normals. | E0 off, Adjoint on |
| [0024](0024-cycles-metal-native-halfres-metalfx-temporal.patch) | `device/denoise.h`, `blender/sync.cpp`, `scene/integrator.cpp`, `integrator/{path_trace,denoiser_gpu}.*`, `device/metal/albedo_metalfx_denoiser.*` | Native `0.5× → 1.0×` Cycles MetalFX upscaling, real double-precision camera matrices, world-space normal rotation, write-only `trans_tex` pack (zero in-place alpha race), `PASS_MOTION_WEIGHT` normalization, sky NDC depth, and analytical orbit reprojection. | E0 off, P0 on |
| [0025](0025-cycles-metal-hair-e0-shadow-fusion-restir-nrc.patch) | `kernel/types.h`, `scene/object.cpp`, `kernel/device/metal/{bvh.h,kernel.metal}`, `kernel/geom/curve_intersect.h`, `bsdf_principled_hair_chiang.h`, `intersect_shadow.h`, `gpu/kernel.h`, `albedo_restir_di.h`, `albedo_nrc.h`, `shade_surface.h`, `path_trace_work_gpu.cpp` | Exact `E0` radius-bound `curve_ribbon_accept` bypass, self-prim ordering, per-object opaque-shadow fast-path, `curve_shader_setup` clamp reuse + deferred `curve_ribbon_v`, Horner minimax Chiang `bessel_I0`, fused unoccluded `INTERSECT_SHADOW` direct-light writeback, `INIT→INTERSECT` chaining, `0020` ReSTIR winner BSDF dedup + 1-light guard, and `0022` 4 MiB fp16 tangent-hashed NRC rebuild. | E0 / E1 / P0 |
| [0026](0026-cycles-metal-unified-ram-direct-blas-bounded-prb.patch) | `device/memory.cpp`, `device/metal/{device_impl.*,bvh.mm,queue.mm}`, `integrator/albedo_prb_host.*` | Extend `0014` NoCopy to `MEM_GLOBAL` + page-roundup, pack MetalRT hair BLAS directly into shared `MTLBuffer`s, cap `<=10 GiB` path states at 2M, bound `0023` PRB replay to `<=128 MiB` sample chunks with atomic `.meta.json` name-index sidecar, and enable persistent-worker on-demand PRB PSO switching. | E0 / RAM / Adjoint |
| [0027](0027-gpu-metal-single-finish-readback-and-uma-vbo.patch) | `source/blender/gpu/metal/{mtl_texture.mm,mtl_vertex_buffer.mm}` | Replace redundant pre-blit `GPU_finish()` in `MTLTexture::read_internal` with encoder end and enable zero-copy `MTLResourceStorageModeShared` `MTLVertBuf` backing for `GPU_USAGE_STATIC` on Apple Silicon UMA. | E0 / RAM |
| [0028](0028-cycles-ktx2-sidecar-sha256-fingerprint.patch) | `intern/cycles/scene/albedo_ktx2_loader.cpp` | FIPS 180-4 SHA-256 + KVD/`.meta` content-identity verification in `AlbedoKTX2Loader` rejecting stale or modified ASTC/BC7 sidecars. | E0 |
| [0029](0029-cycles-fix-MetalFX-hair-sky-guides-add-temporal-subf.patch) | `kernel/types.h`, `kernel/film/denoising_passes.h`, `kernel/data_template.h`, `kernel/camera/camera.h`, `scene/{film,integrator}.cpp`, `integrator/{path_trace,denoiser_gpu}.*`, `device/metal/albedo_metalfx_denoiser.*` | Gated wait-free positive-min silhouette `PASS_DENOISING_DEPTH` (`DENOISING_PASS_ALBEDO_MIN_DEPTH`), Chiang hair R vs TT/TRT albedo/roughness/normal guides, cornea refraction guides, non-specialized `pixel_jitter`, in-session Halton temporal subframes, auto-exposure toggle, and adaptive sampling with MetalFX upscaling. | E0 off, P0 on |
| [0030](0030-cycles-metal-specialize-scene-bounded-PSO-capacities.patch) | `kernel/types.h`, `kernel/svm/types.h`, `scene/svm.{h,cpp}`, `device/metal/device_impl.{h,mm}`, `bsdf_principled_hair_chiang.h`, `device/metal/bvh.mm`, `kernel/device/metal/{bvh.h,kernel.metal}` | Scene-bounded `MAX_CLOSURE` (`{4,8,16,32,64}`) and `SVM_STACK_SIZE` (`{32,64,128,255}`) specialization inside `PSO_SPECIALIZED_SHADE`, Chiang hair albedo azimuthal roughness inversion fix + unrolled hot path, `MTLCurveEndCapsNone` for ribbons, and validated speculative hardware-opaque primary MetalRT fast-path. | E0 |
| [0031](0031-cycles-add-pre-SVM-persistent-radiance-cache-early-e.patch) | `kernel/integrator/{albedo_nrc.h,shade_surface.h}`, `integrator/path_trace_work_gpu.{h,cpp}`, `kernel/light/albedo_restir_di.h` | Shader-ID keyed pre-SVM early-exit `0022` NRC on bounce `>= 2` query-only paths, cross-frame persistent 4 MiB cache hashed over lighting/geometry/materials, and opt-in unbiased fast-hair proposal for `0020` ReSTIR DI. | E0 off, E1/P0 on |
| [0032](0032-gpu-metal-reuse-UMA-readback-staging-buffer-and-add-.patch) | `source/blender/gpu/metal/mtl_texture.{hh,mm}`, `source/blender/python/gpu/gpu_py_texture.cc` | Persistent UMA `MTLStorageModeShared` staging buffer on `MTLTexture`, deferred read-routine string specialization, `SRGBA_8_8_8_8` view retain leak fix, and zero-allocation `GPUTexture.read_into(buffer, flip_y=...)`. | E0 / RAM |
| [0033](0033-cycles-metal-compact-opaque-principled.patch) | `kernel/types.h`, `kernel/data_arrays.h`, `kernel/data_template.h`, `kernel/integrator/surface_shader.h`, `scene/{devicescene.*,shader.cpp,integrator.cpp}` | Opt-in (`ALBEDO_COMPACT_OPAQUE=1`) 64 B `compact_opaque_shaders` fast-path bypassing the SVM bytecode interpreter and stack frame for constant-parameter opaque Principled BSDF materials (optional constant emission). | E0 |
| [0034](0034-cycles-metal-temporal-restir-di.patch) | `kernel/types.h`, `kernel/data_template.h`, `kernel/integrator/{state.h,shade_surface.h}`, `kernel/light/albedo_restir_di.h`, `scene/integrator.cpp`, `integrator/path_trace_work_gpu.{h,cpp}` | Opt-in (`ALBEDO_RESTIR_TEMPORAL=1`, `ALBEDO_RESTIR_RESET=1`) 48 B/pixel screen-space temporal direct-light reservoir reuse on primary opaque diffuse/rough-glossy hits (`roughness > 0.15`), with `prev_world_to_ndc` reprojection, solid-angle reconnection Jacobian, `frame_gen` ping-pong clearing, unbiased visibility candidate counting, and `M <= 8` RIS. | E0 off, E1 on |
| [0035](0035-cycles-metal-native-primary-edge-guide.patch) | `kernel/data_template.h`, `kernel/integrator/shade_surface.h`, `scene/film.cpp`, `device/metal/albedo_metalfx_denoiser.{h,mm}`, `integrator/{denoiser_gpu.*,path_trace.*,path_trace_work.h,path_trace_work_gpu.cpp}` | Opt-in (`ALBEDO_NATIVE_PRIMARY_EDGE=1`) 1 spp native-res primary-only G-buffer & direct-emission guide pass during MetalFX upscaling (reusing `PathTraceWorkGPU` via buffer swap), subtracting half-res `PASS_EMISSION` pre-upscale and compositing bilateral silhouettes and crisp native-res emission in `albedo_metalfx_pack`. | E0 off, P0 on |
| [0036](0036-cycles-metal-private-hot-tables-and-adaptive-paths.patch) | `device/metal/{device_impl.mm,queue.mm}`, `scene/{integrator.cpp,shader.cpp}` | Restrict Metal NoCopy `mmap` wrapping to buffers `>= 4 MiB` (`CYCLES_ALBEDO_METAL_NOCOPY_MIN_BYTES`) so small hot lookup tables stay in Metal's fast native buffer pool, adaptively keep `4,194,304` path states on `<= 10 GiB` Macs when `stats_.mem_used < 256 MiB` and headroom allows (dropping to `2,097,152` at `>= 256 MiB`), and enable `0033` compact opaque Principled BSDF by default (opt-out via `ALBEDO_COMPACT_OPAQUE=0`/`false`/`off`). | E0 / RAM |
| [0037](0037-cycles-metal-native-edge-guide-subframes-aa.patch) | `integrator/{path_trace.*,denoiser_gpu.*}`, `device/metal/albedo_metalfx_denoiser.{h,mm}` | Wire `0035` native-resolution primary edge & direct-emission guide into the in-session MetalFX temporal subframe loop (`SUBFRAMES >= 2`, final pack and `tile.write` early-completion pack with scoped defer cleanup), upgrade to centered zero-mean anti-aliased `2 spp` diagonal subpixel jitter (configurable `1..4` via `ALBEDO_NATIVE_PRIMARY_EDGE_SPP`), normalize accumulated native passes by `native_sample_scale` with albedo-aware bilateral silhouette refinement, and subtract half-res emission consistently across intermediate `skip_pack=true` subframes. | E0 off, P0 on |
| [0038](0038-cycles-metal-restir-temporal-offset-and-sample-fix.patch) | `kernel/light/albedo_restir_di.h`, `kernel/integrator/shade_surface.h` | Apply `integrate_surface_ray_offset` before `0034` temporal history opaque visibility traces (eliminating self-intersection darkening bias), gate temporal reservoir reuse in `shade_surface.h` on `rng_state->sample == albedo_restir_write_sample` (100% reuse at `1 spp/frame`, independent remaining samples at multi-spp), and align `albedo_restir_reconstruct_sample` / `albedo_restir_selection_pdf` `LIGHT_TRIANGLE` visibility flags, `LIGHT_BACKGROUND` shader/bounds, and `PATH_RAY_MIS_HAD_TRANSMISSION` parity with `light_sample_from_position`. | E0 off, E1 on |
| [0039](0039-cycles-sample-batch-control.patch) | `session/session.cpp` | Poll a private control file at offline sample batch boundaries on macOS. | Opt-in |
| [0040](0040-cycles-metal-correlated-residual.patch) | `integrator/path_trace_work_gpu.{cpp,h}` | Pair a global sample block with full region sampling for signed edits. | Opt-in |
| [0041](0041-cycles-metal-local-material-sort.patch) | `device/metal/queue.mm` | Test smaller M3 shader sort windows when the scene and queue qualify. | Opt-in |
| [0042](0042-cycles-metal-indirect-guiding.patch) | `kernel/integrator/{albedo_restir_guide,shade_surface}.h`, `kernel/CMakeLists.txt`, `device/metal/device_impl.mm`, `integrator/path_trace_work_gpu.cpp`, `scene/integrator.cpp` | Pilot diffuse directions and reweight later paths in 16 × 16 pixel regions. | Opt-in |
| [0043](0043-cycles-metal-sparse-atlas.patch) | `blender/python.cpp`, `device/metal/{albedo_sparse.h,device_impl.mm}` | Allocate an explicit sparse RGBA8 texture atlas for the worker pager. | Opt-in |
| [0044](0044-cycles-metal-e0-pso-strip-and-fast-shaders.patch) | `kernel/device/gpu/kernel.h`, `device/metal/device_impl.mm`, `kernel/integrator/{shade_surface,surface_shader,intersect_shadow,shade_shadow}.h`, `kernel/closure/{bsdf,bsdf_microfacet}.h`, `kernel/light/{sample,tree,triangle}.h`, `kernel/geom/triangle*.h` | Default-on strict `E0` Apple M3 Metal specialization: compile-time opt-in feature stripping (`WITH_ALBEDO_*`) on default `PSO_SPECIALIZED_SHADE` / `INTERSECT`, split intersect-only/shade-only Metal archives, extended constant-opaque Principled fast-path, and M3 hot-kernel register/instruction pruning. | E0 |
| [0045](0045-cycles-metal-demodulated-native-edge-and-reactive-motion.patch) | `device/metal/albedo_metalfx_denoiser.{h,mm}`, `integrator/{denoiser_gpu.*,path_trace.cpp}`, `kernel/film/denoising_passes.h`, `kernel/integrator/shade_surface.h` | Albedo-demodulated joint bilateral native-edge reconstruction (`4× RGSS` default, deterministic transparent pass-through for glazing) and 5×5 dilated G-buffer disocclusion + moving-boundary reactive mask (`reactiveMaskTexture`) with >60% GPU cut auto-promotion. | E0 off, P0 on |
| [0046](0046-cycles-metal-gpu-residual-control-variate.patch) | `device/metal/albedo_residual_gpu.{h,mm}`, `device/CMakeLists.txt`, `integrator/{path_trace.*,path_trace_work.h,path_trace_work_gpu.{h,cpp}}`, `blender/python.cpp` | Zero-copy Metal GPU correlated residual control-variate buffer cache (`ALBEDO_GPU_RESIDUAL=1`): single-pass base film + paired block + G-buffer capture directly in `MTLBuffer`s and GPU-side signed residual accumulation with OIDN GPU denoising. | Opt-in / E1 |
| [0047](0047-cycles-metal-spatiotemporal-restir-gi.patch) | `kernel/integrator/{albedo_restir_gi.h,albedo_restir_gi_pass.h,shade_surface.h,state.h}`, `integrator/{albedo_restir_gi_host.cpp,path_trace_work_gpu.{h,cpp}}`, `device/metal/{device_impl.mm,kernel.mm}`, `kernel/{types,data_template,features,device/gpu/kernel}.h`, `scene/integrator.cpp` | Opt-in (`CYCLES_ALBEDO_RESTIR_GI=1`, compile-guarded `WITH_ALBEDO_RESTIR_GI`) unbiased bounce-1 spatiotemporal ReSTIR GI with Pairwise MIS, symmetric geometric Jacobians, MetalRT shadow-ray visibility validation, and zero default `E0` overhead. | E0 off, E1 on |

## Check the queue

Run from the Albedo root. Set `BLENDER_SRC` to the unpatched checkout.
These checks leave the source files untouched.

```sh
BLENDER_SRC="$BLENDER_SRC" ./scripts/check.sh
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

## Wave 4 engineering and validation (Final Silicon Push)

### 0019 · In-process Cycles MetalFX denoiser
Set `CYCLES_ALBEDO_METALFX=1` (`auto`), `=denoised`, or `=spatial` before
rendering on Apple Silicon. Uses Cycles' existing `id<MTLCommandQueue>` and
live GPU `RenderBuffers` directly inside one `MTLCommandBuffer` (embedded
unpack kernel → `MTLFXTemporalDenoisedScaler` / `MTLFXSpatialScaler` HDR →
pack kernel), eliminating all EXR/SHM/subprocess I/O. Weak-links `MetalFX`
via `-weak_framework MetalFX` and compiles to clean no-op stubs on non-Apple
targets. Live Apple M3 buffer-to-buffer round-trip verified under
`MTL_DEBUG_LAYER=1` (`0` errors): `2.27 ms` (`640×360→1280×720` spatial HDR)
and `3.61–5.40 ms` (`MTLFXTemporalDenoisedScaler`, `+8.9` to `+10.0 dB`).

### 0020 · Cycles Metal GPU ReSTIR DI (strictly unbiased `E1`)
Set `CYCLES_ALBEDO_RESTIR_DI=1` (defaults to `M=8` candidates) or `2..32`.
`KernelIntegrator::albedo_restir_candidates` compiles as a Metal
`[[function_constant]]` so default `0` dead-code-eliminates RIS cleanly.
Preserves the original proposal `ls.pdf` inside NEE/forward MIS so
$w_{\text{nee}} + w_{\text{fwd}} \equiv 1$ holds identically. Verified on
Apple Metal 3.2 (`0` warnings/errors on full Cycles `kernel.metal` generic
and specialized PSOs) and 200k-trial 32-light Monte Carlo proofs (`7.71×–7.89×`
variance reduction, `0.16%–0.20%` unbiased mean error `< 1σ`).

### 0021 · Native Metal ASTC 4×4 / BC7 hardware textures (KTX2)
Set `CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES=1` to load `.ktx2` or `<stem>.ktx2`
sidecar textures directly into `MTLPixelFormatASTC_4x4_LDR`, `ASTC_4x4_sRGB`,
`BC7_RGBAUnorm`, or `BC7_RGBAUnorm_sRGB` with block-aligned `bytesPerRow =
((w + 3) / 4) * 16` and zero CPU decompression (`4.0×` VRAM cut vs RGBA8,
`16.0×` vs RGBA32F). Automatically falls back to OIIO when `IMAGE_ALPHA_IGNORE`
is requested so Cycles' alpha-to-one convention stays exact. Live Apple M3
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` verified exact hardware decode
(`maxErr <= 0.0029`) plus 17/17 malformed-KTX2 security rejections.

### 0022 · Cycles Metal online hash-grid radiance cache (`NRC`)
Set `CYCLES_ALBEDO_NRC=1` (optional `CYCLES_ALBEDO_NRC_CELL`) to allocate a
fixed `10 MiB` (`262,144 × 40 B`) spatial hash table with separated published
query fields and staged training accumulators, camera-distance LOD cascades,
4×4 octahedral normal bins, roughness buckets, and a curve/hair domain bit.
Training suffixes accumulate into staging fields and publish coherently on GPU
inside `integrator_reset` only after all main and shadow paths drain (with a
4-sample warmup barrier on single-shot renders), preventing mid-flight bias.
Primary rays (`bounce < 2`), glossy/cornea surfaces (`roughness < 0.18`),
light-group renders, and PRB passes bypass the cache automatically. Verified on
Apple Metal 3.2 full `kernel.metal` + MetalRT (`0` errors, `0` warnings) and
8-bounce fur/Cornell convergence (`2.08×–2.59×` ray reduction, `92.2%` hit
rate, `0.13%` collision rate, `40.15–43.45 dB` PSNR).

### 0023 · Cycles Metal Wavefront Path-Replay Backpropagation (`PRB`)
Set `CYCLES_ALBEDO_PRB_TARGET=<target.shm>` and
`CYCLES_ALBEDO_PRB_GRAD_OUT=<grads.bin>` to run 2-pass `O(1)`-memory
radiometric PRB using Cycles' stateless Sobol-Burley RNG. Differentiates
Principled BSDF (`base_color`, `roughness`, `metallic`, `coat_weight`),
Principled Hair (`melanin`), bilinear UV texture texels (1M+ concurrent
scatter), lights (`energy`, `color`), and shading normals (`Nx, Ny, Nz`).
Verified with Apple Metal (incl. MetalRT), ASan/UBSan, and `12,309` scalar
finite-difference checks (`4.1e-7`–`9.0e-6` max relative error; Adam MSE
`0.00964 → 1.62e-8` in 130 steps).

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

## Wave 9 experimental paths

Leave these disabled for the default baseline. Launch a separate worker when
changing the Metal feature set. Test each mode independently before combining
modes. A successful compile does not establish speed, quality or equivalence.

- **0039** uses `ALBEDO_YIELD_EVERY_SAMPLES` and `ALBEDO_YIELD_CONTROL`.
  The worker supplies a unique 16-byte mode-0600 file per offline render.
  The controller writes `R`, `P` or `C` at byte 0 to run, pause or cancel.
  Cycles acknowledges at byte 1 with eight decimal digits of tile progress
  at bytes 2–9. A `D` at byte 10 means tracing finished. Wait for the
  worker's successful output publication before reading the image. The file
  starts with spaces after the command. A paused render keeps its buffers
  and times out after 60 seconds. Wall-time-limited renders are unsupported.
  Pausing Cycles by itself does not make Blender reentrant.
- **0040** uses a worker-owned anonymous descriptor in `ALBEDO_RESIDUAL_FD`.
  The GPU traces the selected block over the full film in both renders,
  then finishes the other samples in the edited rectangle on replay.
  Outside the rectangle the native host code adds the scaled signed block
  difference to the saved base in linear RGB. Include the capture, film
  transfers and CPU reduction in cost comparisons. Use a fresh full render
  when camera, cache identity or sampling requirements change.
- **0041** sets smaller local material sort partitions when
  `ALBEDO_METAL_LOCALITY=1` and the queue supports local atomic sorting on M3.
  `CYCLES_METAL_SORT_PARTITION_ELEMENTS` takes precedence. Larger shader sets
  and unsupported path pools retain the existing policy.
- **0042** uses `CYCLES_ALBEDO_GI_GUIDE=1` at process launch on Metal.
  Set both contribution clamps to zero and disable adaptive sampling for
  the experiment. Start each render at sample offset zero to clear history.
  Persistent sample subsets are unsupported. The guide borrows radiance
  cache storage for 4 × 4 directional bins at primary diffuse hits. These
  data guide new paths with fresh visibility tests. No cached radiance
  carries into the image. On M3 at 384 × 216 and 16 spp across three seeds,
  mean linear RMSE fell from 0.03924 to 0.02936 on the indirect fixture
  versus the Wave 9 default. Jozi stayed at 0.18428 in both modes.
- **0043** exposes `_cycles.albedo_sparse_create` and
  `_cycles.albedo_sparse_sample` to Python. The caller owns a capsule with
  1–256 slots and selects mip 0 (512²) or 1 (256²) per RGBA8 tile.
  Mapping, blit and readback finish before slot reuse. This tests worker
  demand and Metal residency separately from Cycles scene texture bindings.
  It does not page arbitrary Blender geometry from an active ray kernel.
