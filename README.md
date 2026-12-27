# Albedo

**Multi-tenant, self-checking, agent-native 3D control plane for Blender 5.2 + Cycles.**

Albedo turns stock Blender 5.2 LTS into a warm, memory-guarded, sub-10ms verifiable 3D engine that lets multiple concurrent coding/3D agents build, inspect, light, bisect, and render photorealistic Cycles MetalRT scenes on an **8 GB Apple Silicon laptop** with zero loss in visual fidelity — while keeping core C++/Metal engine fixes as a clean, upstreamable patch stack.

---

## Live Measured Results (Apple M3, 8 GB Unified Memory, Blender 5.2.1 LTS)

All numbers below were measured directly on an Apple M3 (10-core MetalRT GPU, 8 GB RAM) through the compiled Rust `albedo` daemon (`target/release/albedo`):

| Workload | Stock Blender 5.2 CLI | Albedo (M3 Live Measured) | Improvement |
|---|---:|---:|---|
| Daemon + persistent MetalRT worker idle memory | `~250–350 MiB` per cold process | **`123.9 MiB`** total (`1.6 MiB` Rust daemon + `122.3 MiB` MetalRT worker, **`1.51%` of 8 GB RAM**) | Single shared GPU/OIDN context |
| 4 concurrent agents × 5 edit/verify/snapshot rounds + MetalRT render (`80` RPCs) | `1.63–2.55 s` wall · `944–965 MiB` peak RSS | **`0.58–0.62 s`** wall · **`553–605 MiB`** peak RSS · `p50` IPC **`1.10 ms`** (`apply_ir` `0.58 ms`, `verify` `0.81 ms`) | **`2.8×–4.1×`** faster · **`1.56×–1.75×`** less RAM |
| Pre-render 3D X-Ray defect check (`verify`) | Manual render + visual inspection (minutes) | **`5.26 ms`** clean control (`0` false positives) · **100% recall** on buried geometry, mesh overlap, `0.08 m` float, framing clip, `Coat` glare trap | **`>1,000×`** faster feedback |
| Tight-crop object inspection (`render_roi`) | Full-frame Cycles render | Auto-projected `R_BORDER\|R_CROP` (`132×131 px`, **`15.6%`** of frame pixels) | **`6.4×`** fewer pixels rendered |
| 512-rig inverse lighting search — procedural emissive studio (blind EXR only) | `~512` full Cycles renders | **`2.20 s`** wall · **`0.57 ms`** to score 512 rigs · **`0.198%`** weight L2 error · `additivity_max_err = 0.0` | **`253.7×`** estimated speedup |
| 512-rig inverse lighting search — **489,531-hair Royal Bengal Tiger** (`panthera_tigris.blend`, fixed `Light_Eye_Catch` + World) | **`307.61 s`** measured for just `254` brute-force renders (`~620 s` for `512`) | **`6.14 s`** total (incl. cold BVH + target synthesis) · **`1.26 ms`** to score 512 rigs · **`2.27%`** weight L2 error (vs `104%` naive single-basis fit) | **`>50.1×`** measured lower bound (`~101×` full 512-rig equivalent) |
| Regression root-cause search (`branch.bisect`) | Manual `.blend` rollback | Binary-searches commit DAG against `verify` oracles, pinpointing exact `first_bad_edit` | $O(\log N)$ automated bisect |
| Zero-LLM-turn auto-repair (`agent.optimize_until`) | Multiple VLM + render turns (minutes) | Fixes simultaneous buried eye + floating block (`25.90 -> 1.22` loss, **`0` errors**) in **`2` evaluations (`14.4 ms`)**; GN slider targets exact in `48.3 ms` | **`>1,000×`** faster repair loop |
| Compact scene graph & blast-radius (`scene.skeleton` / `scene.impact`) | Full object dump (`5k–20k` tokens) | 489,531-hair tiger compressed to **`366` tokens** in **`0.34 ms`**; depsgraph/material `impact` in **`0.02–0.07 ms`** | **`~30×`** fewer context tokens |
| Shared-scene multi-agent leases (`lease.*`) | Race conditions / clobbered edits | Atomic object-level TTL locks in Rust arbiter (`-32011` on conflict), concurrent dual-agent edits + clean handoff | Conflict-free shared-scene editing |
| Zero-copy binary frame bus (`shm_out`) | PNG/EXR disk decode overhead | Direct `mmap` 32-byte `ALBEDO01` float32/u8 RGBA frames (`137×137` ROI = `300 KB` payload) | Zero-copy Rust/Python handoff |
| **Perceptual Turbo Render (`render.turbo`) — Studio `1280×960`** | `15.26 s` (`64 spp` Cycles MetalRT + OIDN) | **`1.41 s`** (`metalfx_spatial_oidn`, `0.5×`, `16 spp`) · **`39.04 dB`** PSNR (`640×480`: **`43.99 dB`** spatial / **`41.55 dB`** denoised) | **`10.83×`** faster single-frame render |
| **Perceptual Turbo Render (`render.turbo`) — 489,531-Hair Tiger `1280×960`** | `12.02 s` (`64 spp` Cycles MetalRT + OIDN) | **`1.75 s`** (`metalfx_spatial_oidn`, `0.5×`, `16 spp`, **`31.19 dB`** PSNR) · **`2.54 s`** (`metalfx_denoised` 6-G-buffer neural RR, **`29.28 dB`** PSNR) | **`6.89×`** (`spatial`) / **`4.73×`** (`denoised`) faster |
| **Perceptual Turbo Render (`render.turbo`) — 489,531-Hair Tiger `1920×1440` (2K)** | `20.97 s` (`64 spp` Cycles MetalRT + OIDN) | **`1.91 s`** (`metalfx_denoised` + `fast_agx` 33³ OCIO LUT, **`28.40 dB`** vs `28.38 dB` `blender_exact`) · **`2.46 s`** (`spatial`, `8 spp`, **`30.13 dB`**) | **`11.00×`** (`denoised`) / **`8.35×`** (`spatial`) faster |
| **Temporal Path-Traced Turntable (`render.sequence`) — 8× 2K Tiger / Studio** | `167.8 s` (`8 × 20.97 s` stock 2K) | **489k-hair Tiger `1920×1440`:** **`14.80 s`** total (`1.50 s` steady, `1.02 s` min, GPU analytical motion + OCIO LUT) · **Studio `640×480`:** **`125.4 ms/frame` (`7.98 FPS`)** · **`1280×960`:** **`278.8 ms/frame` (`3.59 FPS`)** | **`11.33×`–`14.0×`** 2K tiger sequence (`20×` peak) |
| **Interactive EEVEE-Next Metal Lookdev (`render.lookdev`)** | `12.02–20.97 s` Cycles per angle | **Studio `1280×960`:** **`30.6 ms/frame` (`32.7 FPS`)** (`1 spp`) / **`49.3 ms/frame` (`20.3 FPS`)** (`2 spp` RT) · **489k-hair Tiger `hair_lod=fast` `1280×960`:** **`46.4–56.2 ms` steady (`18–21.6 FPS`)**, `71.9 ms` avg (`6.7 ms` proxy build) · **`1920×1440` (2K):** **`84.2–88.0 ms` steady (`11.4–11.9 FPS`)** | **`214×–259×`** (489k tiger) · **`310×–500×`** (studio) |
| **8 GB RAM Capacity Optimizer (`scene.memory_audit` / `scene.compress`)** | Uncompressed float maps & dup meshes | Lossless Blake2b mesh instancing + smart texture compression: **`92.3 MiB → 10.5 MiB`** (`153 ms`, **`8.79×`**); **`71.72 dB`** Cycles render parity on 5.63× compression | **`5.6×–8.8×`** scene RAM reduction |
| **Differentiable Blind Inverse Solver (`solve.differentiable`)** | Manual VLM trial-and-error | $O(1)$-step SPSA + Adam recovers 4 scrambled PBR/light params from blind PNG: **`17.41 → 35.73 dB` PSNR (`+18.32 dB`)** in **`2.26 s`** (`42` evals), native editable `.blend` | Automated gradient-guided lookdev |
| **Native Metal Compute + Live GPU Gram (`albedo-metalfx serve`)** | CPU PNG `568 ms` / CPU NumPy Gram `361.8 ms` (`1024×768` 3-way) | ARM64 NEON + hardware 33³ OCIO LUT + ImageIO PNG: **`27.7 ms`** 2K spatial (`1.94 ms` GPU, `51.87 dB` OCIO parity); live `solve_lighting` Knuth double-float GPU `solve_gram` **`10.35–13.2 ms`** (`4.7e-15` weight parity, automatic f64 guard on weak lights) | **`24×`** encode · **`14.8×–27.5×`** live GPU Gram |
| **Elastic `XXH3-128` FastCDC Delta Sync (`albedo sync`)** | Re-upload full `51.1 MiB` `.blend` | CLI `albedo sync serve|push|diff`: chunks real 48.7 MiB tiger `.blend` at **`912 MB/s` (`56 ms`)**; incremental TCP delta sends **`35.3 KiB`** (`163 ms`, bit-exact `XXH3-128`, `0 B` on warm push) | **`99.93%`** (`1,449×`) smaller upload |
| **Compiled 23-Patch `Blender.app` — Strict `E0/E1` A/B (`640×480`, 320 shaders + 32k Chiang hairs)** | `997.5 ms` warm · `+50.5 MiB` `foreach_get` CoW leak (`6.69 ms`) · `606 ms` cold boot | **`557.4 ms`** MetalRT (**`55.43–55.47 dB`** PSNR, zero opt-in flags) · **`0 B`** `foreach_get` RAM leak (`1.22 ms`) · **`507.3 ms`** headless boot · **`7.37×`** hair edit · **`1.45×`** hair sync | **`1.79×`** strict MetalRT · **`5.48×` / 100%** RAM leak gone |
| **Compiled 23-Patch `Blender.app` — Full-Native-Res `960×720` & 2K (`1920×1440`) 489k-Hair Tiger** | `960×720`: `3.78 s` (`7.11 s` warm) · **2K:** `35.97 s` warm / `60.53 s` steady *(8 GB OIDN swap)* | **In-process MetalFX (`0019`):** `960×720` **`984 ms`** (`16 spp`, `32.44 dB`) / **`3.33 s`** (`64 spp`, `36.36 dB`) · **2K:** **`13.12 s`** (`64 spp`, `34.49 dB`) / **`3.67 s`** (`16 spp`, `31.93 dB`) | **`3.84×`** (`960p`) · **`2.74×–16.51×`** full-res 2K (no swap!) |
| **Compiled 23-Patch `Blender.app` — Live GPU ReSTIR DI (`0020`) & Wavefront PRB (`0023`)** | 32-light `16 spp` MSE `0.3359` · No native Cycles gradients | `CYCLES_ALBEDO_RESTIR_DI=8` MSE **`0.0587`** (`1.76%` mean diff vs `512 spp` ref) · `WITH_ALBEDO_PRB=ON` emits live Metal `ALBEDOGR` shader/light/normal gradients (`dBaseRGB`, `dRough`, `dEnergy`) | **`5.72×`** GPU variance cut · Native differentiable Cycles |

---

## Architecture

Albedo strictly separates its permissive control plane from the resident Blender worker and upstream C++/Metal engine patches:

```text
  MCP Clients (stdio 2024-11-05) / CLI (`albedo ...`) / Parallel Agents
                                  │
                     NDJSON JSON-RPC 2.0 (Unix Socket)
                                  ▼
 ┌────────────────────────────────────────────────────────────────────┐
 │  Rust Control Plane (`crates/*`, Apache-2.0)                       │
 │  • `albedo-proto`   Typed NDJSON wire protocol & Unix RPC client   │
 │  • `albedo-arbiter` Single-worker supervisor, latency tracker,     │
 │                     shared-scene object lease locks (`-32011`),    │
 │                     macOS `proc_pid_rusage` (`ri_phys_footprint`)  │
 │                     OOM shield (55% soft evict / 72% hard reject)  │
 │  • `albedo-store`   Content-addressed `XXH3-128` Merkle branch DAG │
 │  • `albedo-sync`    FastCDC + `XXH3-128` TCP delta remote burst    │
 │  • `albedo-cli`     Unified `albedo` binary (`serve`, `mcp`, CLI)  │
 └────────────────────────────────────────────────────────────────────┘
                                  │
                  Unix Socket + `ALBEDO01` mmap SHM
                                  ▼
 ┌────────────────────────────────────────────────────────────────────┐
 │  Resident Blender 5.2 MetalRT Worker (`worker/albedo_worker/`)     │
 │  • Multi-session `bpy.data.scenes` isolation inside 1 GPU process  │
 │  • Declarative context-free `SceneIR` + `foreach_set` bulk ops     │
 │  • Sub-10ms X-Ray Oracles + `agent.optimize_until` inner loop      │
 │  • `<400`-token `scene.skeleton` + depsgraph `scene.impact`        │
 │  • 8 GB RAM Optimizer (`scene.memory_audit`, `scene.compress`)     │
 │  • Exact Unbiased Inverse Lighting + `solve.differentiable` (SPSA) │
 │  • Persistent Metal `GPUOffScreen` EEVEE Lookdev (`render.lookdev`)│
 │  • Perceptual `P0` Turbo & Temporal Orbits (`render.turbo`,        │
 │    `render.sequence`): half-res Cycles MetalRT + 6 G-buffers ->    │
 │    native `albedo-metalfx serve` (ARM64 NEON + Analytical Motion + │
 │    33³ OCIO 3D LUT + ImageIO PNG + Metal `solve_gram`)             │
 └────────────────────────────────────────────────────────────────────┘
                                  │
         Surgical C++/Metal Patch Queue (`patches/blender-5.2/`)
         23 independently verified patches cleanly applying to 5.2
         (0 errors / 0 warnings on unified Apple Metal 3.2 kernel build)
```

---

## Core Capabilities

### 1. Multi-Tenant Unified Memory Arbiter (`albedo-arbiter`)
- Supervises a single persistent headless Blender 5.2 MetalRT worker so Metal pipelines, OIDN weights, and persistent BVHs stay hot across concurrent sessions.
- Queries real macOS physical memory (`proc_pid_rusage` `ri_phys_footprint` + `sysctl hw.memsize`) to enforce configurable watermarks (`--soft-mem-pct 55`, `--hard-mem-pct 72`), triggering orphan datablock eviction before macOS enters swap death and rejecting runaway jobs with JSON-RPC `-32010`.

### 2. Sub-10ms X-Ray Verification Oracles (`verify`)
Before spending GPU seconds rendering, agents run deterministic C++/bmesh/BVH checks returning ranked machine-actionable issues with exact `fix_hint` vectors:
- **Geometry:** `BVHTree.overlap` mesh interpenetrations, non-manifold/degenerate counts, sharp dihedral discontinuities on smooth-shaded meshes.
- **Visibility:** 26-direction Fibonacci sphere + camera raycasts detecting buried sub-objects with `occluded_fraction`, `occluder`, and exact `escape_vector`.
- **Grounding:** Exact world-space evaluated AABB grounding vs `ground_z` (`gap_m`, `delta_z`).
- **Framing:** Active camera NDC projection flagging clipped edges and subject coverage.
- **Materials:** Static shader node audit catching missing images, `sRGB` colorspace errors on Normal/Roughness maps, `Coat` glare traps over dark albedo, and glTF2 vertex-color export traps.
- **Radiance (optional):** Fast `64×64` linear HDR probe reporting `p01/p50/p99` luminance, highlight clipping, and shadow crush.

### 3. Exact Unbiased Linear Light-Group Inverse Lighting (`solve-light`)
Instead of rendering hundreds of trial lighting rigs:
- Enforces strict Cycles linearity (`sample_clamp = 0`, adaptive sampling off, denoising off), assigns temporary ViewLayer LightGroups, and partitions fixed/ungrouped scene emission $B_0 = \text{Combined} - \sum_i B_i$.
- Renders independent Monte Carlo basis passes so the cross-Gram matrix $G_{\text{cross}} = \frac{1}{2}(A^\top W B + B^\top W A)$ eliminates squared noise bias (`E1` exact linear transport).
- For high-contrast HDR rigs (e.g., weak accent lights next to 489,531 specular hair strands and glass corneas), automatically uses a **3-way cyclic smooth-glint-rejected U-statistic** where each pass pair $(i, j)$ is weighted strictly by a smooth highlight mask derived from the third independent pass $k$ — preserving zero bias while dropping recovery error on the 489k-hair tiger from `104%` (naive single-basis fit) to **`2.27%`** (`1.5%–5.2%` across random seeds).
- Evaluates `512` candidate rigs against the compact float64 Gram matrix (`160–248` bytes) in **`~1 ms`**.

### 4. Scene DAG, `branch.bisect`, and `render_roi`
- `albedo-store` records deterministic `XXH3-128` Merkle commits alongside the worker's millisecond in-memory scene state snapshots (`branch snapshot`, `checkout`, `diff`).
- `branch bisect` binary-searches any commit range against any `verify` oracle code (`BURIED_OBJECT`, `MESH_OVERLAP`, `FLOATING_OBJECT`, etc.) to pinpoint the exact regressing edit.
- `render_roi` projects an object's evaluated vertices into camera NDC and renders only the padded `R_BORDER | R_CROP` pixel window at full optical resolution.

### 5. Native Apple Silicon MetalFX, Temporal Orbits, EEVEE Lookdev & Differentiable Optimization
- **Native Metal Compute & MetalFX (`native/albedo-metalfx/`):** Zero-dependency Objective-C++ (`C++20`, `-fobjc-arc`, ARM64 NEON SIMD + zero-copy `mmap` output) exposing `MTLFXTemporalDenoisedScaler` (persistent `session_id` history + GPU analytical camera motion vectors from depth), `MTLFXSpatialScaler` HDR, hardware-sampled `33×33×33` `PyOpenColorIO` 3D LUT tonemapping (`51.87 dB` exact Blender OCIO parity for any view transform/look/exposure) + native Apple `ImageIO` PNG/JPEG (`23.9 ms` at 2K vs `568 ms` CPU), and Knuth double-float GPU `solve_gram` (`19.6×` GPU speedup).
- **Temporal Orbits & Sub-50ms EEVEE Lookdev (`render.sequence`, `render.lookdev`):** `render.sequence` runs warm-history `16 → 4 spp` temporal MetalFX orbits (`14.8 s` for 8× 2K 489k-hair tiger frames; `125 ms/frame` studio); `render.lookdev` keeps a persistent Metal `GPUOffScreen` EEVEE-Next context warm for `30–49 ms/frame` (`20–33 FPS`) multi-angle studio bursts and `25×` faster 2K tiger turnarounds.
- **8 GB RAM Capacity & Differentiable Inverse Solving (`scene.compress`, `solve.differentiable`):** Lossless Blake2b mesh deduplication + smart texture downscaling/compaction (`5.6×–8.8×` scene RAM reduction) and $O(1)$-step SPSA + Adam inverse solving of native editable `.blend` PBR/light/pose/GN parameters directly from blind target images (`17.4 → 35.7 dB` PSNR in `2.26 s`).
- **Elastic `XXH3-128` Delta Remote-GPU Sync (`crates/albedo-sync/`):** FastCDC rolling content-defined chunking + verified `XXH3-128` TCP burst client/server cutting `.blend` re-uploads by **`99.93%`** (`35.3 KiB` for a 48.7 MiB edited tiger scene).

### 6. Surgical Blender 5.2 C++/Metal Patch Queue (`patches/blender-5.2/`)
Twenty-three minimal, upstream-ready patches verified individually, combined, sequentially, and in reverse via `git apply --check` against `blender-v5.2-release` (`7ff2de0b`), and unified-compiled with Apple Metal 3.2 (`0` errors, `0` warnings across Generic and `MetalRT + ReSTIR DI + NRC + PRB`):

| Patch | Target in Blender 5.2 | Summary | Class |
|---|---|---|---|
| `0001` | `eevee_shader.cc` | Moves `handles.append(...)` inside the `use_transmission` loop so opaque deferred-light shaders precompile asynchronously | `E0` bug fix |
| `0002` | `bsdf_principled_hair_chiang.h` | Samples primary `p == 0` coat lobe using `bsdf->m0_roughness` instead of `bsdf->v` to eliminate PDF mismatch when `Coat > 0` | `E1` bug fix |
| `0003` | `state_flow.h` | Checks runtime `sort_key_counter != nullptr` instead of compile-time macro on texture-miss retry (`>= 300` shaders) | `E0` bug fix |
| `0004` | `path_trace_work_gpu.cpp` | Accounts for real volume stack depth (`<= 32`, not hardcoded `4`) in `estimate_single_state_size()` (prevents up to `1.75 GiB` unbudgeted RAM on 8 GB Macs) | `E0` memory fix |
| `0005` | `mtl_context.mm`, `mtl_backend.mm` | Implements `MTLContext::memory_statistics_get()` via `recommendedMaxWorkingSetSize` and `currentAllocatedSize` | `E0` telemetry |
| `0006` | `path_trace_work_gpu.cpp`, `kernel.mm` | Includes `BVH_LAYOUT_METAL` in `set_accelerated_rt()` and tunes M3/M4 compaction threadgroup size to `{512, 512}` | `E0` speedup |
| `0007` | `curves.cpp`, `geometry.cpp` | Enables dynamic hair refits for position/radius edits and reuses unchanged Metal BLAS on primitive offset moves | `E0` sync speedup |
| `0008` | `rna_attribute.cc`, `bpy_rna.cc`, `makesrna.cc`, `rna_access.cc` | Avoids unsharing implicit-sharing attribute arrays during read-only `foreach_get()` probes and reads | `E0` memory/speedup |
| `0009` | `bpy/utils`, `bl_ui`, bundled add-ons, Cycles init | Opt-in `BLENDER_ALBEDO_HEADLESS=1` skips importing/registering 76+ `bl_ui` GUI modules in `--background` workers while preserving `bl_operators` and Cycles | `E0` boot/RAM |
| `0010` | `kernel/device/metal/bvh.h`, `device/metal/bvh.mm` | Reuses duplicate clamped ribbon endpoint keys in `curve_ribbon_v` and pre-reserves Metal hair control-point/index buffers | `E0` hair speedup |
| `0011` | `animrig/intern/fcurve.cc` | Geometric capacity growth (`MEM_allocN_len`) for `FCurve::bezt` keyframe edits ($O(N^2) \to O(N)$) with unchanged `.blend` DNA layout | `E0` anim speedup |
| `0012` | `cycles/blender/sync.cpp` | Opt-in `CYCLES_ALBEDO_DYNAMIC_BVH=1` enables `BVH_TYPE_DYNAMIC` for persistent offline renders, unlocking Patch `0007` MetalRT hair refits in background workers | `E0` refit unlock |
| `0013` | `integrator/state_flow.h` | Metal SIMD-group (`simd_ballot`/`simd_sum`) aggregated `queue_counter` atomics across main/shadow/sorted paths (up to `32×` fewer global atomics) | `E0` GPU speedup |
| `0014` | `device/metal/device_impl.mm`, `device/memory.h` | Opt-in Apple Silicon Unified Memory zero-copy (`newBufferWithBytesNoCopy`) with page-aligned mappings and shared GPU lifetime ownership | `E0` zero-copy RAM |
| `0015` | `device/metal/queue.mm` | Direct Metal event waits eliminating semaphore relay and redundant mid-batch sync bubbles while preserving readback fences | `E0` GPU dispatch |
| `0016` | `blender/session.cpp`, `integrator/pass_accessor.cpp` | Opt-in `CYCLES_ALBEDO_SHM_OUT` atomic `mmap` `ALBEDO01` Combined pass export directly from Cycles C++ (zero EXR/Python roundtrip) | `E0` zero-copy I/O |
| `0017` | `scene/image.cpp`, `scene/image_oiio.cpp`, `scene/image_blender.cpp` | Opt-in `CYCLES_ALBEDO_HALF_FLOAT_TEXTURES=1` FP16 color/HDR texture storage halving eligible float texture VRAM on 8 GB Macs | `E0/E1` 8 GB VRAM |
| `0018` | `cycles/blender/sync.cpp` | Opt-in `CYCLES_ALBEDO_FAST_SYNC=1` persistent camera/light incremental sync skipping full geometry/shader re-walks on camera/light edits | `E0` sync speedup |
| `0019` | `device/metal/albedo_metalfx_denoiser.{h,mm}`, `integrator/denoiser_gpu.{h,cpp}` | Opt-in `CYCLES_ALBEDO_METALFX=1` in-process single-`MTLCommandBuffer` MetalFX denoiser/scaler directly on Cycles' GPU `RenderBuffers` (weak-linked, `2.27–5.40 ms` M3 live) | `P0` in-process RR |
| `0020` | `kernel/integrator/albedo_restir_di.h`, `shade_surface.h`, `integrator.cpp` | Opt-in `CYCLES_ALBEDO_RESTIR_DI=1` strictly unbiased `E1` GPU direct-light RIS preserving exact MIS weights (`7.7×–7.9×` variance reduction, `< 1σ` mean error) | `E1` sampling |
| `0021` | `scene/albedo_ktx2_loader.{h,cpp}`, `device/metal/device_impl.mm`, `scene/image*.cpp` | Opt-in `CYCLES_ALBEDO_GPU_COMPRESSED_TEXTURES=1` native Metal `ASTC 4×4` & `BC7` KTX2 hardware textures (`4×–16×` VRAM cut, `maxErr <= 0.0029`, `IMAGE_ALPHA_IGNORE` safe) | `E0/P0` 8 GB VRAM |
| `0022` | `kernel/integrator/albedo_nrc.h`, `path_trace_work_gpu.*`, `device/gpu/kernel.h` | Opt-in `CYCLES_ALBEDO_NRC=1` fixed `10 MiB` coherent double-buffered GPU spatial hash-grid radiance cache for `O(1)` bounce `>= 2` rough/hair termination (`2.1×–2.6×` ray cut, `40–43 dB`) | `P0` multi-bounce GI |
| `0023` | `kernel/integrator/albedo_prb.h`, `integrator/albedo_prb_host.*`, `kernel/svm/*` | Opt-in `CYCLES_ALBEDO_PRB_TARGET` / `GRAD_OUT` 2-pass `O(1)`-memory Wavefront Path-Replay Backpropagation (Principled BSDF, Hair melanin, UV textures, lights, normals; `12,309` FD checks `< 9e-6`) | `E1` diff Cycles |

See [patches/blender-5.2/README.md](patches/blender-5.2/README.md) for per-patch math proofs, build, and validation notes.

---

## Quickstart

### Build
Requires Rust (`edition = 2024`), Python 3.11+, and Blender 5.2 LTS.

```sh
cargo build --release
# On Apple Silicon macOS, also build the native MetalFX Turbo engine (<2 s):
./native/albedo-metalfx/build.sh
```

This produces `target/release/albedo` and (on macOS `arm64`) `native/albedo-metalfx/bin/albedo-metalfx`.

### Start the Resident Daemon
```sh
./target/release/albedo serve
```

### Run CLI Commands
```sh
# Check Unified Memory telemetry, MetalRT state, and RPC latency
./target/release/albedo status

# Open an isolated session (empty or from an existing .blend)
./target/release/albedo open --session hero --blend /path/to/scene.blend

# Inspect compact world skeleton (AABBs, poly/curve counts, lights, cameras)
./target/release/albedo inspect --session hero

# Run sub-10ms X-Ray verification oracles
./target/release/albedo verify --session hero --ground-z 0.0

# Solve lighting weights against a linear OpenEXR target
./target/release/albedo solve-light --session hero --target-exr /path/to/target.exr --apply

# Compact <400-token scene graph & depsgraph blast-radius forecast
./target/release/albedo skeleton --session hero
./target/release/albedo impact --session hero --material Mat_Tiger_Iris

# Shared-scene collaborative object leases across parallel agents
./target/release/albedo lease acquire --session hero --agent-id agent_a --objects Body,Eye --ttl-secs 30
./target/release/albedo lease list --session hero
./target/release/albedo lease release --session hero --agent-id agent_a --objects Eye

# Zero-LLM-turn inner-loop auto-repair against X-Ray oracles
./target/release/albedo optimize --session hero --spec-json @optimize_spec.json

# Render a tightly cropped ROI around a single object (optionally emitting zero-copy SHM frame)
./target/release/albedo roi --session hero --object Eye_L --pad 1.8 --samples 48 --shm-out --out eye_roi.png

# Perceptual P0 Turbo render (half-res Cycles MetalRT + Apple Silicon MetalFX + 33³ OCIO LUT)
./target/release/albedo turbo --session hero --res 1920x1440 --samples 16 --scale 0.5 --mode denoised --color-pipeline fast_agx --out hero_turbo.png

# Temporal MetalFX path-traced orbit sequence (16 spp warmup -> 4 spp analytical motion)
./target/release/albedo sequence --session hero --res 1920x1440 --frames 8 --orbit-deg 45 --out-dir ./orbit_2k

# Sub-50ms EEVEE-Next Metal multi-angle lookdev burst (with hair_lod proxy for dense grooms)
./target/release/albedo lookdev --session hero --res 1280x960 --samples 4 --hair-lod fast --angles 0,60,120,180,240,300 --out-dir ./lookdev

# Elastic FastCDC + XXH3-128 TCP delta sync for remote GPU bursting
./target/release/albedo sync serve --bind 0.0.0.0:7420 --root ./remote_workspace
./target/release/albedo sync diff --base old.blend --file new.blend
./target/release/albedo sync push --server 10.0.0.5:7420 --file new.blend --remote-path hero.blend

# 8 GB RAM audit & lossless mesh dedup / texture compression
./target/release/albedo memory audit --session hero
./target/release/albedo memory compress --session hero --max-tex-res 1024

# Differentiable blind-target inverse PBR/light/pose/GN optimization
./target/release/albedo solve-diff --session hero --target-image target.png --params-json @params.json --apply

# Snapshot, diff, checkout, or bisect scene history
./target/release/albedo branch snapshot --session hero --label "before-tweaks"
./target/release/albedo branch bisect --session hero --commits c1,c2,c3,c4 --oracle-code BURIED_OBJECT

# Export safely to GLB, USDZ, or .blend
./target/release/albedo export --session hero --format glb --out scene.glb
```

### Connect via MCP (`2024-11-05` stdio)
Albedo exposes all **27** typed tools (`albedo_status`, `albedo_session_open`, `albedo_session_close`, `albedo_inspect`, `albedo_skeleton`, `albedo_impact`, `albedo_memory_audit`, `albedo_scene_compress`, `albedo_apply_ir`, `albedo_verify`, `albedo_optimize_until`, `albedo_solve_lighting`, `albedo_solve_constraints`, `albedo_solve_differentiable`, `albedo_render_roi`, `albedo_render`, `albedo_render_turbo`, `albedo_render_sequence`, `albedo_render_lookdev`, `albedo_branch_snapshot`, `albedo_branch_checkout`, `albedo_branch_diff`, `albedo_branch_bisect`, `albedo_lease_acquire`, `albedo_lease_release`, `albedo_lease_list`, `albedo_export`) over standard MCP stdio, with optional `--auto-start`:

```json
{
  "mcpServers": {
    "albedo": {
      "command": "/absolute/path/to/albedo/target/release/albedo",
      "args": ["mcp", "--auto-start"]
    }
  }
}
```

---

## Verification & Benchmarks

Run all static, Rust unit/integration, Python bytecode, and Blender 5.2 patch-apply gates:

```sh
./scripts/check.sh
# With a local Blender 5.2 checkout to dry-run all 23 C++/Metal patches:
BLENDER_SRC=/path/to/blender-5.2 ./scripts/check.sh
```

Run the live adversarial, multi-agent M3, inverse-lighting, MetalFX Turbo, and M4 Roofline suites against a disposable daemon (see [tests/README.md](tests/README.md)):

```sh
./target/release/albedo serve --socket /tmp/albedo-check.sock
python3 tests/test_oracles_adversarial.py --socket /tmp/albedo-check.sock
python3 tests/test_m2_features.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend
python3 tests/bench_multi_agent_m3.py --socket /tmp/albedo-check.sock
python3 tests/test_inverse_light_live.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend
python3 tests/test_m3_turbo_render.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend --res 1920x1440
python3 tests/test_m4_roofline.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend --res 1920x1440
```

### Building Patched Blender 5.2 (`0001`–`0018`)
Compile patched Blender 5.2 locally (macOS Apple Silicon or Linux) or via GitHub Actions (`.github/workflows/build-patched-blender.yml` on `macos-15`), then run the stock-vs-patched A/B fidelity & speedup benchmark:

```sh
# Dry-run patch + toolchain check (zero disk mutations)
./scripts/build-patched-blender.sh --dry-run --blender-src /path/to/blender-5.2

# Full patched build (requires >= 20 GiB free disk)
./scripts/build-patched-blender.sh --blender-src /path/to/blender-5.2 --build-dir /path/to/build-albedo

# Stock vs patched A/B regression & speedup comparison (enforces PSNR >= 42 dB with --strict)
python3 scripts/bench-ab-blender.py \
  --stock-blender /Applications/Blender.app/Contents/MacOS/Blender \
  --patched-blender /path/to/build-albedo/bin/Blender.app/Contents/MacOS/Blender \
  --blend /path/to/panthera_tigris.blend --strict
```

---

## Repository Layout

- `crates/albedo-proto` — NDJSON JSON-RPC 2.0 wire types, framing, and Unix socket client
- `crates/albedo-store` — Content-addressed `XXH3-128` blob & Merkle commit DAG store
- `crates/albedo-sync` — FastCDC + `XXH3-128` delta chunking & async TCP remote-GPU burst engine
- `crates/albedo-arbiter` — Multi-tenant daemon supervisor and macOS Unified Memory OOM shield
- `crates/albedo-cli` — Unified CLI + MCP `2024-11-05` stdio server (`albedo`, 27 typed tools)
- `native/albedo-metalfx` — Native Apple Silicon Metal Compute & MetalFX engine (ARM64 NEON, GPU analytical motion, 33³ OCIO LUT + ImageIO PNG, persistent `serve` cache, Knuth double-float GPU `solve_gram`)
- `worker/albedo_worker` — Resident Blender 5.2 MetalRT worker (oracles, inverse lighting, inverse GN, differentiable SPSA solver, 8 GB RAM optimizer, EEVEE lookdev, temporal MetalFX orbits, SceneIR, branching, ROI/export)
- `patches/blender-5.2` — Eighteen verified surgical C++/Metal patches (`0001`–`0018`) for `blender-v5.2-release`
- `tests` — Live adversarial oracle suite, 4-agent M3 concurrency benchmark, inverse-lighting, MetalFX Turbo, and M4 Roofline benchmark suites
- `SPEC.md` / `PROTOCOL.md` / `LEDGER.md` — Architecture spec, wire protocol reference, and engineering ledger

---

## Licensing

- **Rust Control Plane (`crates/*`):** Apache-2.0 (see [LICENSE](LICENSE)).
- **Blender Worker (`worker/albedo_worker/*`):** Runs in-process with Blender's `bpy` API (`GPL-2.0-or-later` compatible).
- **Blender 5.2 Patch Queue (`patches/blender-5.2/*`):** Matches the upstream license of each patched file (`Apache-2.0` under `intern/cycles/`, `GPL-2.0-or-later` under `source/blender/`).
