# Albedo — Engineering Ledger

## Current status

Wave 10 builds on Wave 9 (`b6fcc90`, 43 patches) and Wave 8 (`19079da`, 38 patches) for Blender 5.2.6 at `7ff2de0bb2c1`, extending the native patch queue to **47 patches (`0001`–`0047`)** with 29 MCP tools and 109 Rust tests. Wave 10 targets default-on strict `E0` M3 speed (`0044`), thin-edge demodulated reconstruction & reactive dynamic motion (`0045` + `albedo-metalfx`), true GPU-side correlated residual edits (`0046`), and opt-in unbiased spatiotemporal ReSTIR GI (`0047`). Earlier milestone counts and timing tables below describe their own revisions, hardware state and quality settings.

### Wave 10 Live Measured Results (Apple M3, 8 GB RAM, Blender 5.2.6 LTS @ `7ff2de0bb2c1` + `0001`–`0047`)
- **Static & Patch Gates (`scripts/check.sh`):** 6/6 green — `109/109` Rust tests, `0` Clippy warnings, `47/47` sequential patches on clean `7ff2de0bb2c1`, `albedo-metalfx` clean (`MTL_DEBUG_LAYER=1` 0 errors), Python GPU residual (`6/6`) and Wave 7 incremental tests passing.
- **Patch `0044` — Default-ON Strict `E0` (ZERO opt-in env flags):**
  - City skyline (`1280×640`, `64 spp` raw Cycles MetalRT, zero flags): **`6.80 s`** vs Stock `6.97–7.52 s` and Wave 8 `6.92–6.94 s`, **`123.48 dB`** linear PSNR, **`1.0000`** SSIM, signed bias `-0.0`; GPU kernel total dropped `11.56 s → 7.45 s` (`shade_surface` `5.43 → 3.68 s`, `intersect_closest` `3.49 → 2.25 s`, `intersect_shadow` `1.72 → 0.995 s`).
  - Botanical honeybee (`1920×1440`, `96 spp` Adaptive + OIDN, zero flags): **`44.99 s`** vs Stock `66.39 s` (**`1.48×` faster**) and Wave 8 `98.78 s` (**`2.20×` faster**), **`44.29 dB`** display PSNR (`SSIM 0.9994`).
- **Patch `0045` — Albedo-Demodulated `4× RGSS` Thin Edges & Reactive Dynamic Motion:**
  - Skyline tower (`1280×640`, `4-sf` MetalFX vs `8.07 s` Stock `64 spp` OIDN): **`1.12 s`** (**`7.19×` faster** than Stock; `30%` faster than Wave 8 `1.60 s`), **`26.81 dB`** full frame (`+1.03 dB` over Wave 8 `25.78 dB`, `SSIM 0.9182`, bias `-0.00294`) / **`25.67 dB`** tower crop (`+0.59 dB`, sharpness `1.066×`).
  - Animated street-to-skyline sequence (`640×360`, moving car reveal Frame 7 + hard camera cut Frame 97): after guarding unconditional `scene.render.engine` writes that tore down Cycles persistent data between frames, `sequence_render.py` (`inprocess_metalfx`, `4× RGSS` + reactive mask) hit **`278.5 ms` steady (`3.59 FPS`, `cache_hit=1, hist_len=2, disocc=0.427`)**, reveal RMSE **`0.04395`** (`9.3×` lower than external MetalFX `0.4106`), full-frame vs Stock 128 GT `+0.04 dB` over fresh (`16 spp`: `18.83 dB`, `+0.52 dB` full / `+0.72 dB` storefront glass after deterministic transparent pass-through), and Frame 97 cut `1.49e-8` max abs (`0/255` PNG diff).
- **Patch `0046` — True GPU-Side Correlated Residual (Real `1280×720` Denoised OIDN GPU Street Scene):**
  - `64 spp`: `move_car +1.5 m` (`11.0%` ROI) **`3.18 s`** vs `9.85 s` fresh (**`3.09×`**, `41.66 dB`, `delta_min = -104.58`, `3.23 ms` GPU); `repaint_car` (`gpu_cache_hit = true`) **`2.57 s`** vs `10.49 s` fresh (**`4.09×`**, `41.66 dB`).
  - `128 spp`: capture **`18.98 s`** vs `18.81–23.14 s` fresh (**`1.00×` — zero capture tax**, vs Wave 9 `2.07×` / `25.48 s`, `2.69 ms` GPU); `move_car +1.5 m` **`3.96 s`** vs `23.14 s` fresh (**`5.85×`** / `4.75×` vs `18.81 s` min fresh, immediate Edit #1 break-even, **`44.52 dB`**, `bias = +0.000467`, `3.03 ms` GPU); `repaint_car` (`gpu_cache_hit = true`) **`4.69 s`** vs `18.81 s` fresh (**`4.01×`**, **`44.55 dB`**); hard camera cut cleanly invalidated.
- **Patch `0047` — Opt-In Unbiased Spatiotemporal ReSTIR GI (`CYCLES_ALBEDO_RESTIR_GI=1`, `16 spp` × 4 seeds vs `256 spp` Stock GT):**
  - Indirect alcove (`512×320` diffuse bounce-1 GI): **`4.92×`** raw variance reduction, **`2.97×`** equal-time (`MSE × s`) gain vs Stock (`2.81×` vs Wave 10 default), **`+6.92 dB`** linear / **`+5.53 dB`** display, `bias = -0.000276` (cleaner than Stock `-0.000356`).
  - Direct-neon/wet-specular dusk street (`640×360`, lightgroups cleared): `1.00×` raw / `0.54×` equal-time (noise dominated by specular puddles, glass, and direct emission rather than diffuse bounce-1 GI — confirms keeping `0047` opt-in for diffuse/interior indirect lighting).

[Current operating guide](README.md) · [RPC and MCP reference](PROTOCOL.md) · [Wave 9 experiments](docs/wave9.md)

## Standing Rules
- Every number reported must come from a live measured run on real hardware.
- Every verification oracle must be proven against planted failing fixtures (100% recall, 0% false positives on clean controls).
- `./scripts/check.sh` passes green before any commit is called landed.

## Milestones & Lanes
| Lane | Scope | Status | Verification Summary |
|---|---|---|---|
| **M0: Repo, Spec & Protocol** | `SPEC.md`, `PROTOCOL.md`, `Cargo.toml`, `albedo-proto` schema, `LEDGER.md` | `done` | Workspace compiles with `rustc 1.98.1` (edition 2024), `0` clippy warnings |
| **M1-A: Rust Control Plane** | `albedo-proto`, `albedo-arbiter` (macOS `proc_pid_rusage` OOM shield), `albedo-store` (`XXH3-128` Merkle branches), `albedo-cli` (`serve` / `mcp` 2024-11-05 / CLI) | `done` | `28/28` Rust unit & integration tests pass; `target/release/albedo` built (`2.1 MiB`); live MCP stdio `initialize` + `15` tools + `tools/call` verified |
| **M1-B: Persistent Blender Worker** | `worker/albedo_worker/`: Unix socket server, multi-session isolation, X-Ray oracles, unbiased 2-basis & 3-way cyclic smooth-glint inverse lighting (`B_0` emission separation), inverse GN solver, `SceneIR`, `render_roi`, fast `branch` | `done` | Idle `122.3 MiB` MetalRT footprint (`1.51%` of 8 GB RAM); `5.26 ms` clean oracle pass; `0.198%` studio & `2.27%` 489k-hair tiger weight recovery |
| **M1-C: Adversarial Suite & 5.2 Patch Queue** | `tests/` adversarial fixtures + live 4-agent M3 benchmark + 8 verified `.patch` diffs in `patches/blender-5.2/` | `done` | All `8/8` patches pass `git apply --check` individually and sequentially against `blender-v5.2-release` (`7ff2de0b`); all 5 live M3 E2E suites green |
| **M2-A: Collaborative Leases, SHM & 21 MCP Tools** | `albedo-arbiter/src/lease.rs` (`-32011` conflict enforcement), `albedo-proto/src/shm.rs` (`ALBEDO01` 32B `mmap` frames), CLI `skeleton`/`impact`/`lease`/`optimize`, `21` MCP tools | `done` | **`39/39`** Rust unit & daemon tests pass, `0` clippy warnings, compiled `target/release/albedo` (`2.32 MiB`), live 21-tool MCP verified |
| **M2-B: Optimizer, Skeleton, Impact & SHM Worker** | `worker/albedo_worker/{optimizer,skeleton,shm}.py`, `shm_out` on `render`/`render_roi` | `done` | Live M3: `366`-token tiger skeleton (`0.34 ms`), `impact` (`0.02–0.07 ms`), `optimize_until` double-defect repair in `2` evals (`14.4 ms`, `0` errors), `ALBEDO01` zero-copy ROI readback verified |
| **M2-C: Patched-Blender CI/Build & M2 Live Suite** | `scripts/build-patched-blender.sh`, `scripts/bench-ab-blender.py`, `.github/workflows/build-patched-blender.yml`, `tests/test_m2_features.py` | `done` | Dry-run verified `8/8` patches on `7ff2de0b`; `tests/test_m2_features.py --tiger` 100% green |
| **M3-A: Native MetalFX Engine (`albedo-metalfx`)** | `native/albedo-metalfx/{albedo_metalfx.mm,build.sh}` (`info`, `spatial`, `denoised`, persistent `serve` NDJSON pipeline cache) | `done` | Compiles with `0` warnings (`-Wall -Wextra`), passes `MTL_DEBUG_LAYER=1` with `0` errors; `640×480→1280×960` warm HDR **`14.3 ms`** (`3.38 ms` GPU) |
| **M3-B: Worker `render.turbo` (6 G-Buffers + AgX)** | `worker/albedo_worker/{turbo_render.py,server.py}` | `done` | Verified world-space normal transform (`1.23e-7` med err), Metal `[0,1]` NDC depth, Halton jitter, persistent `albedo-metalfx serve`, exact AgX encode, 0 leaks |
| **M3-C: Rust `render.turbo` & MCP Tool #22** | `crates/*` (`METHOD_RENDER_TURBO`, `albedo turbo`, `discover_metalfx_bin`, `albedo_render_turbo`), `PROTOCOL.md` | `done` | **`42/42`** Rust tests pass, `0` clippy warnings, `target/release/albedo` (`2.35 MiB`), live 22-tool MCP stdio verified |
| **M3-D: Wave-2 C++/Metal Patches (`0009`–`0013`) & Live M3 QA** | `patches/blender-5.2/0009..0013*.patch`, `patches/blender-5.2/README.md`, `tests/test_m3_turbo_render.py` | `done` | All **`13/13`** patches pass independent, combined, sequential, and reverse checks; `0010` 200k bit-identical checks, `0011` 100k appends in 18 allocs, `0013` all `2^32` lane masks verified |
| **M4-1: Native Metal Compute, NEON, OCIO LUT & GPU Gram** | `native/albedo-metalfx/{albedo_metalfx.mm,build.sh}` | `done` | `0` warnings, `0` `MTL_DEBUG_LAYER=1` errors; `27.7 ms` 2K spatial PNG (`1.94 ms` GPU), `51.87 dB` 33³ OCIO LUT parity, `19.6×` GPU `solve_gram` (`max_err 6.3e-6`) |
| **M4-2: Temporal Turntable & Fast Turbo Pipeline** | `worker/albedo_worker/{turbo_render,sequence_render}.py` | `done` | Live 2K 489k-hair tiger **`1.91 s` (`11.00×`, `28.40 dB`)** single frame; 8-frame 2K orbit **`14.80 s`** (`1.50 s` steady = **`14.0×`**); studio `125 ms/frame` (`7.98 FPS`) |
| **M4-3: Sub-50ms EEVEE-Next Metal Lookdev** | `worker/albedo_worker/lookdev_render.py` | `done` | Persistent Metal `GPUOffScreen`: `1280×960` studio **`30.6 ms/frame` (`32.7 FPS`)** / **`49.3 ms/frame` (`20.3 FPS` RT)**; 2K tiger 6-angle **`836 ms/frame` (`25.05×`)** |
| **M4-4: 8 GB RAM Capacity & Mesh/Texture Optimizer** | `worker/albedo_worker/memory_optimizer.py` | `done` | Live **`8.79×`** (`92.3 → 10.5 MiB` in `153 ms`) & **`5.63×`** compression at **`71.72 dB`** Cycles render parity; audited 489k-hair tiger (`104.4 MiB` scene / `569.6 MiB` `ri_phys_footprint`) |
| **M4-5: Differentiable $O(1)$-Step SPSA Inverse Solver** | `worker/albedo_worker/diff_solver.py` | `done` | Live blind-target 4-param PBR/light recovery: **`17.41 → 35.73 dB` PSNR (`+18.32 dB`)** in **`2.26 s`** (`42` evals), native editable `.blend` |
| **M4-6: Elastic FastCDC + `XXH3-128` Delta Sync** | `crates/albedo-sync/` | `done` | `8/8` tests green, `0` warnings; chunks 48.7 MiB tiger `.blend` at **`912 MB/s` (`56 ms`)**, TCP delta **`35.3 KiB`** (**`99.93%`** savings, `163 ms`) |
| **M4-7: Rust Control Plane, CLI & 27-Tool MCP** | `crates/albedo-{proto,arbiter,cli}/`, `PROTOCOL.md` | `done` | **`55/55`** Rust tests green across 5 crates, `0` warnings, `target/release/albedo` (`2.5 MiB`), live **27**-tool MCP verified |
| **M4-8: Wave-3 C++/Metal Patches (`0014`–`0018`) & Roofline QA** | `patches/blender-5.2/0014..0018*.patch`, `tests/test_m4_roofline.py` | `done` | All **`18/18`** patches clean (independent, combined, sequential, reverse), C++20 syntax-checked across 12 TUs; `test_m4_roofline.py --tiger --res 1920x1440` 100% green |

## Milestone 1 Live Measured Benchmarks (Apple M3, 8 GB RAM, Blender 5.2.1 LTS)
- **Idle daemon + resident MetalRT worker:** `1.61 MiB` Rust daemon + `122.3 MiB` Blender 5.2.1 MetalRT worker = **`123.9 MiB` (`1.51%` of 8 GB RAM)**, `p50` status RTT `0.056 ms`.
- **Adversarial X-Ray oracle suite (`tests/test_oracles_adversarial.py`):**
  - Clean control: **`5.26 ms`**, `0 errors / 0 warnings`.
  - Planted defects caught: buried eye (`occluded_fraction = 1.0`, `escape_vector = [0.1014, -1.03, -0.1014]`), `branch.bisect` exact `first_bad_edit = 2`, mesh overlap (`Test_Skull`/`Test_Block`), floating gap (`0.08 m`), camera right-edge framing clip (`Test_Block`), dark-albedo `Coat` glare trap (`Test_Coat`), `1,000`-keyframe bulk FCurve upload, `render_roi` crop (`132×131 px`, `15.6%` of frame pixels).
- **4-agent concurrent M3 benchmark (`tests/bench_multi_agent_m3.py`, 4 agents × 5 rounds = 80 RPCs + MetalRT render):**
  - Resident Albedo: **`0.581 s`** wall (`0.618 s` cold), **`605 MiB`** peak RSS, IPC `p50 = 1.10 ms` (`scene.apply_ir = 0.58 ms`, `verify = 0.81 ms`, `scene.inspect = 7.67 ms`, `branch.snapshot = 15.35 ms`).
  - Stock 4 concurrent Blenders: `1.634 s` wall (`2.545 s` cold), `944 MiB` peak RSS.
  - Speedup: **`2.81×`** warm / **`4.12×`** cold wall time; **`1.56×–1.75×`** lower peak RSS.
- **Unbiased inverse lighting (`tests/test_inverse_light_live.py --tiger`):**
  - Procedural emissive studio (blind EXR target, fixed emission `B_0 = 0.120`): recovered `[1.5966, 0.3484, 1.9033, 0.4992]` vs `[1.6, 0.35, 1.9, 0.5]` (**`0.198%`** relative L2 error), `additivity_max_err = 0.0`, `512` rigs scored in **`0.57 ms`**, `253.7×` estimated speedup.
  - 489,531-hair Royal Bengal Tiger (`panthera_tigris.blend`, `Light_Eye_Catch` + World fixed in `B_0`): recovered `[1.5942, 0.3116, 1.9432, 0.5029]` vs `[1.6, 0.35, 1.9, 0.5]` (**`2.27%`** relative L2 error via 3-way cyclic smooth-glint-rejected U-statistic, vs `104%` naive single-basis fit), `additivity_max_err = 0.0`, `512` rigs scored in **`1.26 ms`**, `solve_wall_s = 6.14 s` (including cold BVH + target synthesis), **`307.61 s`** measured across `254` actual brute-force renders -> **`50.10×` measured lower-bound speedup** (`~101×` full 512-rig equivalent).

## Milestone 2 Live Measured Results (Apple M3, 8 GB RAM, Blender 5.2.1 LTS)
- **Rust control plane:** `39/39` unit & daemon tests pass, `0` clippy warnings, release binary `2.32 MiB`.
- **Shared-scene collaborative object leases (`tests/test_m2_features.py`):** `3/3` conflicts rejected (`-32011`), concurrent dual-agent edits in one shared session, clean lease release and ownership handoff (`Eye` transferred `agent_a -> agent_b`).
- **Compact `scene.skeleton` & `scene.impact`:** 489,531-hair `panthera_tigris.blend` (`23` objects, `221,490` tris, `489,531` curves) compressed to **`366` tokens** (`0.34 ms`); material/object `impact` computed in **`0.02–0.07 ms`**.
- **Zero-LLM-turn `agent.optimize_until`:** Fixed simultaneous buried eye + floating block (`initial_loss = 25.90 -> 1.22`, `0` errors) in **`2` evaluations (`14.4 ms`)**; coupled Geometry Nodes `modifier_input` + grounding height target converged to `1.800000 m` exact in `11` evals (`48.3 ms`).
- **Zero-copy `ALBEDO01` POSIX `mmap` SHM bus (`shm_out=True`):** `render_roi` emitted `137×137` px float32 RGBA (`300,304` payload bytes, verified `ALBEDO01` magic + non-zero radiance via standalone `mmap` reader).
- **Real upstream Blender 5.2 C++20 compilation proof (Linux x86_64, GCC 14.2.0, Ninja, real `lib/linux_x64`):** Cloned `blender-v5.2-release` (`7ff2de0b`), applied all 8 patches via `scripts/build-patched-blender.sh --apply-only`, and compiled `2,194 / 2,194` targets with **0 warnings / 0 errors** — including `eevee_shader.cc.o` (`0001`), `path_trace_work_gpu.cpp.o` (`0004`+`0006`), `curves.cpp.o` + `geometry.cpp.o` (`0007`), and `bin/makesrna` + `rna_attribute.cc.o` + regenerated `rna_attribute_gen.cc.o` + `rna_access.cc.o` + `libbf_rna.a` + `bpy_rna.cc.o` (`0008`). Remaining full Apple Silicon Metal `.mm` binary build (`0005`+`0006` MetalRT) is wired in `.github/workflows/build-patched-blender.yml` for `macos-15`.

## Milestone 3 Live Measured Results (Apple M3, 8 GB RAM, Blender 5.2.1 LTS + MetalFX)
- **Native `albedo-metalfx` engine (`MTL_DEBUG_LAYER=1`, 0 errors):**
  - `Apple M3`: `spatial_supported = true`, `temporal_denoised_supported = true`, `metal4_fx_supported = true`, `recommended_max_working_set_bytes = 5,726,633,984`.
  - Persistent `albedo-metalfx serve` (`640×480 → 1280×960` HDR): cold `70.90 ms` -> warm cache hit **`14.30 ms`** (`init_ms = 0.001 ms`, **`gpu_ms = 3.38 ms`**).
  - Synthetic half-res noisy G-buffers (`sigma = 0.22`, noisy `13.78 dB`): `MTLFXTemporalDenoisedScaler` hit **`31.73 dB`** (`+17.95 dB` gain) in `2.47 ms` GPU.
- **Live Studio Benchmarks (`render.turbo` vs stock 64-spp Cycles MetalRT + OIDN):**
  - `1280×960` Studio (`15.26 s` stock): `metalfx_spatial_oidn` (`0.5×`, `16 spp`) hit **`1.41 s` (`10.83×` speedup, `39.04 dB` PSNR)**; `metalfx_denoised` (`j=2`) hit `2.09 s` (`37.00 dB` PSNR).
  - `640×480` Studio (`tests/test_m3_turbo_render.py`, `8 spp`): `metalfx_spatial_oidn` **`43.99 dB`** PSNR (`MAE = 0.00292`), `metalfx_denoised` **`41.55 dB`** PSNR (`MAE = 0.00412`).
- **Live 489,531-Hair Royal Bengal Tiger (`panthera_tigris.blend`) Benchmarks (Warm Persistent MetalFX):**
  - **`1280×960`** (Stock 64-spp Cycles MetalRT + OIDN = `12.022 s`):
    - `metalfx_spatial_oidn` (`0.5×`, `16 spp`): **`1.745 s` (`6.89×` faster)**, **`31.19 dB`** full-frame PSNR (`MAE = 0.01175`), `25.16 dB` eye/face crop (`cycles = 1,503 ms`, `metalfx = 77.9 ms`).
    - `metalfx_denoised` (`0.5×`, `16 spp`, `j=1`, 6 G-buffers): **`2.540 s` (`4.73×` faster)**, **`29.28 dB`** full-frame PSNR (`MAE = 0.01441`), `24.14 dB` eye/face crop (`cycles = 1,762 ms`, `metalfx = 378.6 ms`).
  - **`1920×1440` (2K)** (Stock 64-spp Cycles MetalRT + OIDN = `20.527 s`):
    - `metalfx_spatial_oidn` (`0.5×`, `8 spp`): **`2.457 s` (`8.35×` faster)**, **`30.13 dB`** full-frame PSNR (`MAE = 0.01331`), `24.69 dB` eye/face crop.
    - `metalfx_spatial_oidn` (`0.5×`, `16 spp`): **`3.621 s` (`5.67×` faster)**, **`30.84 dB`** full-frame PSNR, `25.48 dB` eye/face crop.
    - `metalfx_denoised` (`0.5×`, `16 spp`, `j=1`): **`3.619 s` (`5.67×` faster)**, **`29.58 dB`** full-frame PSNR, `24.62 dB` eye/face crop.
- **Wave-2 Blender 5.2 Patch Queue (`0009`–`0013`):**
  - All `13/13` patches pass independent, combined, sequential, and reverse `git apply --check` against `blender-v5.2-release` (`7ff2de0b`) + `./scripts/check.sh` + `./scripts/build-patched-blender.sh --dry-run`.
  - Standalone differential proofs: `0010` (`200,000` bit-identical ribbon comparisons), `0011` (`4,096` differential FCurve edits + `100,000` appends in `18` allocations across both Blender allocators), `0013` (exhaustive verification over all `4,294,967,296` 32-lane masks + `250,000` mixed/uniform groups).

## Milestone 4 Live Measured Results (Apple M3, 8 GB RAM, Blender 5.2.1 LTS + MetalFX + PyOpenColorIO 2.5.0)
- **Full Roofline Suite (`tests/test_m4_roofline.py --tiger panthera_tigris.blend --res 1920x1440`, `ok = true`):**
  - **489,531-Hair Tiger `1920×1440` (2K, `AgX - Punchy`, `exposure = -0.22`):**
    - Stock 64-spp Cycles MetalRT + OIDN: `20.97 s`.
    - `render.turbo` (`fast_agx` + 33³ OCIO 3D LUT, `mode="denoised"`, `8 spp`, `0.5×`, `jitter_frames=1`, PNG fidelity vs stock 64-spp PNG): **`1.91 s` (`11.00×` speedup)**, **`28.40 dB`** PSNR (`MAE = 0.01584` vs `blender_exact` `28.38 dB` / `0.01587` — exact OCIO parity!). *(Sample metadata corrected from `16 spp` to match `tests/test_m4_roofline.py:134–145`, which requests `samples=8`, `jitter_frames=1`.)*
    - `render.sequence` (8-frame `45°` temporal MetalFX orbit, `16 → 4 spp`, GPU analytical motion + 33³ OCIO LUT): **`14.80 s` total** (`1,497.9 ms` steady = **`14.0×` steady**, `1,850.4 ms` avg = **`11.33×` full-sequence**; CLI 4-frame orbit steady min **`1.02 s` / `0.86 s` = `20×–24×`**).
    - `render.lookdev` (6-angle `1920×1440` EEVEE-Next Metal burst): **`836.4 ms/frame`** (`5.02 s` total = **`25.05×`** speedup).
  - **Studio Roofline (`640×480` & `1280×960`):**
    - `render.turbo` (`640×480` `fast_agx` + 33³ OCIO LUT): **`456.6 ms` (`4.84×` speedup, `metalfx_ms = 5.94 ms`, `41.53 dB` PSNR vs `41.55 dB` `blender_exact`)**.
    - `render.sequence` (`640×480` 8-frame path-traced orbit): **`125.4 ms/frame` (`7.98 FPS`)**; (`1280×960` 8-frame orbit): **`278.8 ms/frame` (`3.59 FPS`)**.
    - `render.lookdev` (`1280×960` 6-angle persistent Metal `GPUOffScreen`): **`30.6 ms/frame` (`32.7 FPS`)** (`1 spp`), **`49.3 ms/frame` (`20.3 FPS`)** (`2 spp` raytraced).
  - **Differentiable Blind-Target Inverse Solver (`solve.differentiable`):** 4 scrambled PBR/light parameters recovered from a single blind PNG (`17.41 → 35.73 dB` PSNR, `+18.32 dB`, loss `0.0524 → 0.0074`) in **`2.26 s`** (`42` evals).
  - **8 GB RAM Capacity Optimizer (`scene.memory_audit` / `scene.compress`):** **`8.79×`** reduction (`92.3 → 10.5 MiB`, `81.8 MiB` saved in `153 ms`); **`5.63×`** reduction at **`71.72 dB`** Cycles MetalRT parity; 489k-hair tiger audited at `104.39 MiB` scene / `569.56 MiB` `ri_phys_footprint`.
- **Native Metal Compute (`albedo-metalfx`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, 0 errors):**
  - `1920×1440` spatial HDR + GPU AgX PNG: **`27.74 ms` total** (`1.94 ms` GPU, `23.85 ms` ImageIO PNG vs `568 ms` CPU); JPEG **`13.62 ms`**.
  - Hardware `33×33×33` `PyOpenColorIO` 3D LUT parity against Blender `AgX - Punchy` (`exp = -0.22`): **`51.87 dB` (`MAE = 0.00150`)**.
  - Knuth double-float GPU `solve_gram` (`1280×960`, `K=8`): **`11.63 ms` GPU** vs `227.7 ms` NumPy (**`19.6×` GPU** / `4.7×` total, `max_abs_err = 6.35e-6`).
- **Elastic `XXH3-128` Delta Sync (`crates/albedo-sync`, `8/8` tests green):**
  - Real `51.1 MiB` (`48.74 MiB`) `panthera_tigris.blend`: FastCDC + `XXH3-128` at **`912 MB/s` (`56 ms`)**; incremental TCP delta sync (+4 KiB edit) transferred **`35.26 KiB`** (`1/1,631` chunks, **`99.931%`** savings) in **`163 ms`**, bit-exact verified.
- **Adversarial Review & Hardening:** All 10 P1 findings from read-only adversarial audit fixed and verified green (edge-topology mesh dedup hash, 3-axis `scale_uniform` rollback, disjoint one-off/persistent MetalFX session keys, `use_exr_interleave=False`, exact `1.0`/`0.0` NDC depth sentinel, display-managed `u8` lookdev SHM + bounded async futures & OOM admission, partial G-buffer SHM leak cleanup, FastCDC frame-header cap, and `None`-safe RPC defaults).
- **Wave-3 Blender 5.2 Patch Queue (`0014`–`0018`, `18/18` total):** All 18 patches pass independent, combined, sequential, and reverse checks + C++20 syntax checks across 12 TUs + 5 standalone harnesses.

## Milestone 5 Live Measured Results ("Final Silicon Push", Apple M3, 8 GB RAM, Blender 5.2.1 LTS)
- **Sub-50ms Hair-LOD Lookdev Proxy (`worker/albedo_worker/lookdev_render.py`, `hair_lod="auto"|"fast"|"off"`):**
  - Vectorized `bpy.data.hair_curves` decimation across all 11 Blender 5.2 attribute types (`hair_color`, `surface_uv_coordinate`, `radius * min(3.5, sqrt(stride)*0.85)`) with exact `blake2b` topology/attribute content digest invalidation, deferred post-unlink LRU eviction, and per-object `OBJECT`-linked material override preservation.
  - **Live 489,531-Hair Royal Bengal Tiger (`panthera_tigris.blend`, 6-angle orbit):**
    - `1280×960` (`s=2, rt=False`, `fast`): **`46.4–56.2 ms` steady (`18–21.6 FPS`, `214×–259×` vs Cycles)**, `71.9 ms` avg (`6.7 ms` cold proxy build, `0.0 ms` warm hit), `28.88 dB` vs full-strand EEVEE; (`s=4, rt=True`): `56.1 ms` (`fast`) / `70.6 ms` (`auto`, `29.80 dB`).
    - `1920×1440` (2K, `s=4, rt=True`, `fast`): **`88.0 ms` steady (`11.4 FPS`, `238.3×`)** (`rt=False`: `84.2 ms` = `249.2×`, `676 ms` total for all 6 2K angles).
- **Live Metal GPU `solve_gram` in `solve_lighting` (`worker/albedo_worker/inverse_light.py`):**
  - Wired persistent `_METALFX_SERVER` `"solve_gram"` (2-way & 3-way cyclic smooth-glint U-statistic) directly into `solve_lighting`, with automatic float32 cancellation guard routing extreme weak-light / bright-`B0` cases safely to exact float64 NumPy.
  - **Live M3 verified:** `14.8×–27.5×` GPU kernel speedup (`13.2 ms` vs `361.8 ms` at `1024×768` 3-way HDR glints), **`4.7e-15` weight parity** vs NumPy float64, live 489k-hair tiger `gram_backend="metal_gpu"`, `gram_gpu_ms=10.35 ms`, `2.57%` L2 error (`116.5%` naive), `0` leaked SHM files.
- **Elastic Burst CLI (`albedo sync serve|push|diff`) & `hair_lod` Protocol (`crates/albedo-cli`, `crates/albedo-proto`):**
  - Exposed FastCDC + `XXH3-128` TCP remote burst sync directly in `albedo` CLI (`59/59` Rust tests green, `0` clippy warnings); live loopback `push` achieved **`98.13%` delta savings (`94 ms`)** on edited 8 MiB binary and **`100%` warm hit (`0 B`, `88 ms`)**.
- **Wave-4 Blender 5.2 C++/Metal Patch Queue (`0019`–`0023`, `23/23` total):**
  - `0019` In-process Cycles MetalFX denoiser (`2.27 ms` spatial / `3.61–5.40 ms` `MTLFXTemporalDenoisedScaler`, `+8.9 to +10.0 dB`, `MTL_DEBUG_LAYER=1` 0 errors, raw `PASS_DEPTH`/`PASS_MOTION` unscaled).
  - `0020` Strictly unbiased `E1` Cycles Metal GPU ReSTIR DI (`7.71×–7.89×` variance reduction across 32 lights, `0.16%–0.20% < 1σ` mean error).
  - `0021` Native Metal `ASTC 4×4` & `BC7` KTX2 hardware textures (`4.0×` vs RGBA8 / `16.0×` vs RGBA32F exact driver VRAM cut, `maxErr <= 0.0029`, `17/17` negative security rejections, `IMAGE_ALPHA_IGNORE` safe fallback).
  - `0022` Fixed `10 MiB` (`262,144 × 40 B`) coherent double-buffered GPU online spatial hash-grid radiance cache (`NRC`), publishing staging sums in `integrator_reset` after full main+shadow drain and bypassing lightgroups/PRB (`2.08×–2.59×` ray cut, `92.2%` bounce `>= 2` hit rate, `40.15–43.45 dB` PSNR).
  - `0023` Opt-in 2-pass `O(1)`-memory Cycles Metal Wavefront Path-Replay Backpropagation (`PRB`) across Principled BSDF, Hair melanin, 1M+ UV texels, lights, and shading normals (`12,309` finite-difference checks `4.1e-7`–`9.0e-6` relative error; Adam MSE `0.00964 → 1.62e-8` in 130 steps).
  - **Unified 23-patch Apple Metal 3.2 verification:** All `23/23` patches apply cleanly individually, combined, sequentially, and in reverse against `blender-v5.2-release` (`7ff2de0b`), and compile cleanly with Apple Metal 3.2 (`metalfe-32023.883`, **0 errors, 0 warnings**) in both Generic and `MetalRT + ReSTIR DI + NRC + PRB` modes (`2.4 MB` `.air`).
- **Adversarial Review & Hardening (M5):** All 8 P1 findings from read-only adversarial audit fixed and verified live on M3 (float32 cancellation guard for weak lights, NRC coherent staging/publish in `integrator_reset`, NRC lightgroup+PRB bypass, deferred post-unlink hair-LOD eviction, `blake2b` curve topology/attribute cache invalidation, shared `Curves` datablock per-object material overrides, unscaled raw `PASS_DEPTH`/`PASS_MOTION` in `0019`, and `IMAGE_ALPHA_IGNORE` fallback in `0021`).

## Compiled 23-Patch Apple Silicon `Blender.app` Head-to-Head A/B Results (Apple M3, 8 GB RAM)
- **Measurement Hygiene & Version Attribution Note:** The A/B comparisons below measure stock **Blender 5.2.1 LTS** against compiled patched **Blender 5.2.6 LTS** (`blender-v5.2-release` @ `7ff2de0b` + patches `0001`–`0023`). Isolating patch-only deltas from upstream `5.2.1 → 5.2.6` changes requires an unpatched baseline compiled from the identical `7ff2de0b` source; raw vs denoised tiger comparisons must likewise match synchronization, PSO specialization, sampling, and uninstrumented (`CYCLES_METAL_PROFILING` unset) state.
- **Full Native Build (`Blender 5.2.6 LTS` @ `7ff2de0b` + all 23 patches `0001`–`0023`):**
  - Built locally via Ninja + `WITH_UNITY_BUILD=ON` + `WITH_CYCLES_DEVICE_METAL=ON` + `WITH_METAL_BACKEND=ON` + `WITH_ALBEDO_PRB=ON` + weak-linked `MetalFX.framework` (`175 MB` ARM64 Mach-O, `7,967` targets compiled cleanly with `37 GiB` disk remaining).
- **Live-Silicon Verification Fixes Caught & Resolved:**
  - `0022` (`path_trace_work_gpu.cpp`): fixed `device_only_memory<T>::size()` -> `data_size` (caught during full C++ compilation).
  - `0019` (`albedo_metalfx_denoiser.mm`, `denoiser_gpu.cpp`): guarded Blender 5.2's `FLT_MAX` sentinel `pixel_jitter` (previously shifted MetalFX off-screen to black `11.42 dB`; after fix jumped to `34.49–36.36 dB` PSNR).
  - `0023` (`albedo_prb.h`, `closure.h`): replaced `stack_valid(data.normal_offset)` (which fired on Blender 5.2's constant-folded `(0,0,0)` unlinked normal slots) with effective-normal dot-product validation against `sd->N`.
- **Head-to-Head Stock Blender 5.2.1 LTS vs Compiled 23-Patch `Blender.app` (`scripts/bench-ab-blender.py --strict`, `640×480`, 320 shaders + 32k Chiang hairs, `32 spp`, MetalRT):**
  - Strict `E0/E1` warm render (ZERO opt-in flags): **`557.4 ms`** vs `997.5 ms` (**`1.79×` faster**, **`55.43–55.47 dB`** PSNR, `MAE 0.00043`, strict `>= 42 dB` gate PASSED).
  - `foreach_get()` read-only CoW fix (`0008`): **`0 B`** RSS / `phys_footprint` delta vs `+50.5 MiB` stock (**100% RAM duplication eliminated**), **`1.22 ms`** vs `6.69 ms` (**`5.48×` faster**).
  - Hair edit / sync / re-render: **`7.37×`** edit (`0.24 ms` vs `1.73 ms`), **`1.45×`** sync (`33.4 ms` vs `48.5 ms`), **`1.62×`** re-render (`557.8 ms` vs `903.0 ms`).
  - Cold boot (`0009` `BLENDER_ALBEDO_HEADLESS=1`): **`507.3 ms`** vs `606.1 ms` (**`1.19×` faster**).
- **Head-to-Head Real 489,531-Hair Royal Bengal Tiger (`panthera_tigris.blend`, Full Native Resolution inside `bpy.ops.render.render()`):**
  - **`960×720` (`64 spp` Stock OIDN = `3,778.6 ms` steady / `7,112.5 ms` warm):**
    - Patched `64 spp` + in-process MetalFX (`0019`): **`3,331.5 ms`** steady / **`4,720.8 ms`** warm (**`1.13×`** steady / **`1.51×`** warm, **`36.36 dB`** PSNR, `MAE 0.00644`).
    - Patched `32 spp` + NRC (`0022`) + in-process MetalFX (`0019`): **`2,434.6 ms`** (**`1.55×`**, **`33.53 dB`** PSNR).
    - Patched `16 spp` + in-process MetalFX (`0019`): **`984.3 ms`** (**`3.84×`** sub-second full-res, **`32.44 dB`** PSNR, `MAE 0.00980`).
    - Patched raw `64 spp` OIDN parity: **`50.18 dB`** PSNR (`MAE 0.00096`); raw `16 spp` specialized PSO **`1,685.4 ms`** vs `1,879.2 ms` (`1.12×` faster); `0016` `CYCLES_ALBEDO_SHM_OUT` direct `ALBEDO01` mmap export verified (`shm_ok=true`).
  - **2K `1920×1440` (`64 spp` Stock OIDN = `35.97 s` warm / `60.53 s` steady under 8 GB OIDN swap pressure):**
    - Patched `64 spp` + in-process MetalFX (`0019`): **`13.12 s`** steady / **`20.36 s`** warm (**`2.74×–4.61×` faster AT EQUAL 64 SPP**, **`34.49 dB`** PSNR, `MAE 0.00784` — eliminates 8 GB OIDN swap thrash).
    - Patched `16 spp` + in-process MetalFX (`0019`): **`3.67 s`** steady / **`4.96 s`** warm (**`9.8×–16.51×` faster AT FULL NATIVE 2K**, **`31.93 dB`** PSNR, `MAE 0.01047`).
- **Live Compiled GPU ReSTIR DI (`0020`) & Wavefront PRB (`0023`):**
  - `CYCLES_ALBEDO_RESTIR_DI=8` on 32-light 100×-contrast scene (`16 spp` vs `512 spp` ref): MSE `0.335869 → 0.058676` (**`5.72×`** real Apple M3 GPU variance reduction, `1.76%` mean sampling diff).
  - `WITH_ALBEDO_PRB=ON` live Metal render emitted exact `ALBEDOGR` gradients (`dBaseRGB=(-0.12510, -0.06248, +0.00014)`, `dRough=+0.01840`, `dEnergy=+0.000178`) matching exact target direction (`(0.3,0.5,0.7) → (0.8,0.5,0.2)`).

## Wave 5 — Speed-of-Light Finishing Wave (28 Patches `0001`–`0028` + Fair Arbiter + End-to-End Wiring)
All numbers below were measured live on the same 8 GB Apple M3 MacBook (`Blender 5.2.6 LTS` @ `7ff2de0b` + `0001`–`0028` installed at `~/Applications/Albedo-Blender.app`) with matched controls (`use_persistent_data=True`, `use_adaptive_sampling=False`, uninstrumented wall time separated from `CYCLES_METAL_PROFILING=1`):

- **Native Half-Res `0.5× → 1.0×` In-Process Cycles `0024` MetalFX (`panthera_tigris.blend`, 489,531 hairs):**
  - Eliminated in-place `render_buffer` alpha data race via dedicated write-only `trans_tex` (`alpha_max_diff = 0.0`, `nan_count = 0`), wired double-precision camera matrices + world-space normal rotation + `PASS_MOTION_WEIGHT` normalization + sky NDC depth contract + analytical orbit camera motion.
  - **2K (`1920×1440`) 489k Tiger (Stock `64 spp` OIDN = `37.65 s` warm / `101.81 s` steady under 8 GB swap, `1,464.6 MB` RSS):**
    - Native `0.5× → 1.0×` `16 spp` (`CYCLES_ALBEDO_METALFX=1 CYCLES_ALBEDO_METALFX_UPSCALE=2.0`): **`1.368 s` steady** (`2.77 s` warm, **`928.4 MB` RSS — `536 MB` less RAM than Stock**; **`27.5×` vs Stock warm / `74.4×` vs Stock steady**; `30.60 dB` display PSNR / `27.87 dB` eye crop, `+1.02 dB` full-frame & `+3.25 dB` eye-crop over M4 external half-res!).
    - Full end-to-end `albedo turbo --res 1920x1440 --samples 16 --inprocess-metalfx true --upscale-factor 2.0 --shm-direct true` (CLI → Arbiter → Worker → GPU MetalFX → `0016` SHM → PNG on disk): **`1.819 s`** (`20.7×–56.0×` end-to-end!).
    - Native `0.5× → 1.0×` `64 spp`: **`4.795 s` steady** (`5.57 s` warm, **`930.8 MB` RSS**; **`7.85×` vs Stock warm / `21.2×` vs Stock steady**; `32.13 dB` display PSNR / `29.01 dB` eye crop).
    - Native `1:1` `64 spp` with all 6 G-buffers + camera matrices: **`14.35 s` steady** (`34.98 dB` display PSNR, `+0.49 dB` over M5 `34.49 dB`).
  - **`960×720` 489k Tiger (Stock `64 spp` OIDN = `4,068.5 ms` steady, `1,283.5 MB` RSS):**
    - Native `0.5× → 1.0×` `16 spp`: **`537.6 ms` steady** (`873.0 MB` RSS, **`7.57×`**); **4-frame Temporal Camera Orbit (`CYCLES_ALBEDO_METALFX_TEMPORAL=1`)**: **`427.1 ms` steady (`2.34 FPS`, `9.53×`)**.
    - Native `0.5× → 1.0×` `64 spp`: **`1,404.9 ms` steady** (`2.90×`, `31.99 dB` display PSNR); Native `1:1` `64 spp`: **`3,822.8 ms` steady** (`36.37 dB` display PSNR / `33.87 dB` eye crop).
- **Raw `E0/E1` Hair Kernels + Fused Unoccluded `INTERSECT_SHADOW` (`0025`):**
  - Live `CYCLES_METAL_PROFILING=1` verified **`integrator_shade_shadow = 0`**, **`integrator_compact_shadow_states = 0`**, **`integrator_compact_shadow_paths_array = 0`** — all 3 shadow kernels completely eliminated from the wavefront pipeline on opaque scenes!
  - Matched `960×720` `16 spp` raw 489k tiger (`persistent=True`, zero opt-in flags): **`864.6–866.7 ms` steady / `1,648.6 ms` warm** vs Stock `5.2.1` `981.3–1,057.9 ms` steady / `2,154.4 ms` warm (**`1.18×` steady / `1.31×` warm**; exact energy parity `0.30044` vs `0.30035`, `0.029%` diff; `0016` `shm_ok=True`).
  - Synced-PSO `bench-ab-blender.py --strict` (`640×480`, 320 shaders + 32k Chiang hairs, `32 spp`): **`1.065×`** warm render, **`1.059×`** hair re-render, **`1.069×`** cold boot, **`6.92×`** `foreach_get()` (`0 B` vs `50.5 MiB` CoW saved), **`55.12–55.15 dB`** PSNR (`MAE 0.00046`, all 6 frames PASS).
  - Upgraded `0020` ReSTIR DI (winner BSDF dedup + 1-light guard): `1-light` guard verified `0.000015` max diff; 32-light `M=8` cost only `1.35×` (`190.6 ms` vs `141.2 ms`) at `0.03%` mean parity.
  - Rebuilt `0022` NRC (`4 MiB` fp16 tangent-hashed table, low-spp auto-off `<= 16 spp`): recovers `-203 ms` low-spp regression; remains strictly opt-in (`CYCLES_ALBEDO_NRC=1`, off by default) since dense fur still pays post-SVM lookup cost.
- **Unified 8 GB RAM (`0026`), EEVEE Metal GPU (`0027`), & Fingerprinted Auto-ASTC (`0028`):**
  - Extended `0014` NoCopy to all 44 `MEM_GLOBAL` scene arrays + page-roundup, eliminated 3 giant CPU `std::vector` copies in `build_BLAS_hair`, capped `<= 10 GiB` Macs at `2,097,152` path states (dropping 2K tiger RSS from `1,465 MB → 928 MB`).
  - Bounded `0023` PRB replay to `<= 128 MiB` sample chunks (eliminating `3.96–11.87 GiB` 2K64 OOM!), added atomic `.meta.json` shader/light/image sidecar, and enabled persistent-worker on-demand PRB PSO toggling (`normal_before = 899.9 ms` → `PRB chunked = 486.2 ms` steady → `normal_after = 126.3 ms` in the same process, **`8.2×` faster** than M5 `4.0 s`!).
  - Zero-subprocess macOS ImageIO `ctypes` ASTC 4×4 → KTX2 v2 sidecar generator (`scene.compress astc_sidecars=True`) + FIPS 180-4 SHA-256 sidecar verification in `albedo_ktx2_loader.cpp` (`8/8` fingerprint tests, verified live on M3 `MTLPixelFormatASTC_4x4_LDR`, `4.0×` vs RGBA8).
  - `solve.differentiable` `GPUOffScreen` EEVEE SPSA: **`4.91×` live speedup** (`353.8 ms` vs `1,738.6 ms` at identical `34.25 dB` PSNR).
- **Fair Multi-Agent Rust Arbiter + Worker Caches (`69/69` Rust tests, `0` clippy `-D warnings`):**
  - Idle daemon + worker RAM: **`105.7 MiB`** (`1.29%` of 8 GB); live child helper footprint tracking (`proc_listchildpids`, `helper_ram_mb = 126.6 MB`); fair round-robin per-session scheduler with `queue_wait_p95_ms = 0.30 ms`, same-session lookdev coalescing, and interruptible `render.sequence` checkpoints.
  - Arbiter revision-checked read-only cache: `scene.skeleton` served directly in **`3.76 ms` CLI / `<0.1 ms` server** (`read_cache_hits = 1`).
  - Lookdev revision fast-path + zero-copy `memoryview` digest: 489k-hair lookup dropped to **`0.026–0.053 ms` (26–53 µs!)** with honest timing.
  - Inverse-light linear transport basis cache (`<= 192 MiB` LRU): 489k tiger `solve-light` dropped from **`4,344.9 ms` → `48.25 ms` (`90.0×` faster iterative relighting, `basis_render_ms = 0.0 ms`, `solve_ms = 25.2 ms`)**!

## Wave 6 — Physics-Ceiling Finishing Wave (32 Patches `0001`–`0032` + Sub-Second 2K + 126 FPS Lookdev)
All numbers below were measured live on the same 8 GB Apple M3 MacBook (`Blender 5.2.6 LTS` @ `7ff2de0b` + `0001`–`0032`, installed at `~/Applications/Albedo-Blender.app`) with matched controls and warm Metal PSO caches:

- **Sub-Second 2K Photorealistic MetalFX + Hair/Sky Guide Fixes (`0029`):**
  - Fixed mixed hair/sky silhouette `PASS_DENOISING_DEPTH` poisoning (`FLT_MAX` overwrite replaced by wait-free positive-min atomic CAS), split Chiang hair R vs TT/TRT albedo lobes with view-facing cylinder normals and `sqrt(m0_roughness)` guides, passed cornea refraction guides, marked `pixel_jitter` non-specialized, added in-session Halton temporal microframes (`CYCLES_ALBEDO_METALFX_SUBFRAMES`), and enabled Cycles Adaptive Sampling with `0024` upscaling.
  - **2K (`1920×1440`) 489,531-hair Tiger (`panthera_tigris.blend`):**
    - Native `0.5× → 1.0×` `16 spp` (`0024`+`0029`+`0030`): **`884.0 ms` min / `916.2 ms` steady median** (down from Wave 5 `1,368.5 ms` = **`1.49×` faster**, **`41.1×` vs Stock warm `37.65 s` / `111.1×` vs Stock steady `101.81 s`**), **`31.15 dB`** display PSNR (`+0.55 dB` over Wave 5 `30.60 dB`), `nan_count = 0`.
    - Native `0.5× → 1.0×` `64 spp`: **`3.248 s`** steady non-adaptive (**`1.48×` faster** than Wave 5 `4.795 s`, **`32.68 dB`** / `30.23 dB` eye — `+0.55 dB` over Wave 5); **`3.000 s`** with `use_adaptive_sampling=True, adaptive_threshold=0.05` (`1.083×` over non-adaptive, `32.61 dB`, `fg_ratio = 0.9667`, `nan_count = 0`).
    - Native `1.5×` (`1280×960 → 1920×1440`) `16 spp`: **`31.98 dB`** full / **`29.26 dB`** eye / **`26.10 dB`** silhouette (`+1.38 dB` over Wave 5 `2.0×`).
  - **`960×720` `16 spp` `0.5× → 1.0×`:** **`349.7 ms` (`2.86 FPS`, `1.54×` faster than Wave 5 `537.6 ms`, `11.6×` faster than Stock `4,068 ms`)**, **`30.77 dB`** (`+0.49 dB` over Wave 5) / `28.77 dB` eye.
- **Selective Native-Resolution Detail Tile Refinement (`selective_refine.py` + `turbo_render.py` + CLI/MCP `--refine-fraction` / `--refine-samples`):**
  - `16×16` perceptual gradient saliency (`2.65 ms` at 2K) + tight 1–3 bounding boxes rendered via persistent-data `0016` direct SHM (`3/3` boxes zero EXR I/O) + C1 feathered linear HDR blend.
  - **2K `16 spp` Tiger live Pareto curve:** base `1.992 s` (`31.15 dB` / `28.59 dB` eye) → `refine_fraction=0.15, refine_samples=24`: **`5.662 s`** (`2.53×` faster than full native 2K `14.35 s`, **`32.63 dB` (`+1.48 dB`)**, `eye = 29.54 dB`) → `refine_fraction=0.30, refine_samples=32`: **`34.19 dB` (`+3.04 dB`)**, **`eye = 31.50 dB` (`+2.91 dB`)**, `nan_count = 0`.
- **126 FPS 1280×960 / 65 FPS 2K EEVEE Lookdev Overhaul (`0032` + `lookdev_render.py` + `server.py`):**
  - Persistent private EEVEE lookdev mode (automatically exited before any non-lookdev RPC via `exit_lookdev_mode(scene)`), zero-subprocess macOS ImageIO `ctypes` JPEG (`public.jpeg`, Q=0.92), lossless `png_fast` (`zlib level 0`), Accelerate `vImage` Lanczos in-process upscaling, reusable UMA `MTLStorageModeShared` staging buffer in `MTLTexture`, and zero-allocation `GPUTexture.read_into()`.
  - **Live 489,531-hair Tiger lookdev (incl. atomic disk write, visually verified):**
    - `1280×960` JPEG (`s=8 rt=True` / `s=2 rt=False`): **`7.90–8.58 ms` (`116.5–126.5 FPS`, `~12×` faster than Wave 5!)**; `0.5×` vImage JPEG **`7.16 ms` (`139.6 FPS`)**; lossless `png_fast` **`13.39–14.29 ms` (`70.0–74.7 FPS`)**; standard `png` **`30.33 ms` (`33.0 FPS`)**.
    - `2K` (`1920×1440`) JPEG (`s=8 rt=True` / `s=4 rt=False`): **`15.35–17.09 ms` (`58.5–65.2 FPS`)**; lossless `png_fast` **`32.71 ms` (`30.6 FPS`)**.
    - `exit_lookdev_mode(scene)`: idempotent (`True → False`), cleanly restores `CYCLES` and removes all proxy objects (`0` remaining).
- **Strict `E0` Kernel Squeeze (`0030`) — Scene-Bounded PSO (`MAX_CLOSURE=16`, `SVM_STACK_SIZE=32`) + Chiang Hair Fix/Tighten + Speculative Opaque MetalRT:**
  - Synced-PSO `bench-ab-blender.py --strict` (`640×480`, 320 shaders + 32k Chiang hairs, `32 spp`): **`1.083×–1.116×`** warm render (`482–504 ms` vs Stock `536–559 ms`; `integrator_shade_surface` `-15.7%`, `integrator_intersect_closest` `-6.3%`), **`1.085×`** hair re-render, **`1.179×`** cold boot, **`7.20×`** `foreach_get()` (`0 B` vs `50.5 MiB` CoW saved), **`55.12–55.14 dB`** PSNR (6/6 frames PASS).
  - Matched head-to-head `960×720 16 spp` raw 489k tiger: **`837.0 ms` min / `849.7 ms` steady median** (`1,523.4 ms` warm) vs Stock `878.1 ms` min / `901.9 ms` steady median (`2,141.1 ms` warm) (**`1.405×` warm / `1.061×` steady**).
- **Pre-SVM Early-Exit Persistent `0022` NRC + Fast-Hair `0020` ReSTIR DI (`0031`):**
  - `960×720 32 spp` 489k tiger with `CYCLES_ALBEDO_NRC=1`: flips from `0.98×` (Wave 5) to **`1.054×` on cold Frame 1 (`1,511.9 ms`)** and **`1.214×` on persistent warm frames (`1,313.2 ms` vs `1,593.8 ms` baseline, `1.75%` energy parity)**!
  - Fast-hair ReSTIR DI proxy verified strictly unbiased (`0.0363%` 250k-trial Monte Carlo error, `1.0273` energy ratio on 32-light 489k-hair tiger, `0` NaNs).
- **Rust Proto / CLI / MCP / Arbiter (`77/77` workspace tests passing, `0` clippy `-D warnings`):**
  - Exposed `--subframes`, `--refine-fraction`, `--refine-samples` on `render.turbo` and `--format`, `--jpeg-quality`, `--persistent-preview`, `--inprocess-upscale` on `render.lookdev` across CLI + 22-tool MCP server + bounded arbiter RAM headroom (`<= 128 MiB`).

## Wave 7 — Multi-Project Isolation, Bounded Worker Pool, Incremental Rendering & Same-Commit Controls (35 Patches `0001`–`0035`)
All numbers below were measured on the same 8 GB Apple M3 MacBook (`Blender 5.2.6 LTS` @ `7ff2de0bb2c1`) against a freshly built **unpatched same-commit `Stock 5.2.6` control binary** (`7ff2de0bb2c1`, zero Albedo patches) with strictly sequential single-owner GPU runs and warm Metal PSO caches:

- **Same-Commit Strict `E0` Attribution (`0033` Compact Opaque Principled Fast-Path, `ALBEDO_COMPACT_OPAQUE=1`):**
  - **Held-Out Botanical Honeybee (`186,931` Chiang hairs + 420 star-florets + 40 refractive dewdrops, Native 2K `1920×1440`, `96 spp` Adaptive + OIDN):**
    - Same-commit `Stock 5.2.6`: **`135.94 s`**.
    - Wave 7 Default (`0001`–`0035`, `ALBEDO_COMPACT_OPAQUE=0`): **`96.79 s`** (**`1.40×` strict E0**, `44.41 dB` PSNR, `0.9994` SSIM, `+0.64%` bee-crop sharpness).
    - **Wave 7 + `ALBEDO_COMPACT_OPAQUE=1` (`0033`):** **`63.20 s`** (**`2.15×` strict E0 over same-commit Stock 5.2.6 / `1.53×` over Wave 7 Default** at `44.39 dB` PSNR, `0.9994` SSIM, `-4e-6` signed bias, `+0.46%` bee-crop sharpness).
  - **Jozi Skyline Cut (`1280×720`, `64 spp` + OIDN):** `Stock 5.2.6` **`14.28 s`** vs Wave 7 `ALBEDO_COMPACT_OPAQUE=1` **`13.26 s`** (**`1.08×`**, `92.25 dB` PSNR, `1.0000` SSIM).
  - **Honest Non-Hair Overhead Receipt (`Albedo-Skyline.blend` 70k mesh emitters, `1280×640`, `64 spp` raw E0; `jozi_street_shot.blend` street):**
    - Exact E0 parity confirmed (`97.08 dB` linear PSNR on Skyline, `93.31 dB` on Jozi Street, `0.0` signed bias, `1.0000` SSIM), **but** raw E0 ran slower on pure-polygon non-hair scenes (`12.42–12.75 s` vs `10.16 s` Stock on Skyline; `29.93 s` vs `25.39 s` on Jozi Street) due to opt-in shader/integrator state occupancy overhead when no hair primitives amortize it. Tracking PSO dead-code stripping for `ALBEDO_*=0` in Wave 8.
- **Native-Resolution Primary Visibility & Direct-Emission Edge Guide (`0035`, `ALBEDO_NATIVE_PRIMARY_EDGE=1`):**
  - **70k-Emitter City Skyline / Ponte City 2–4 px Window Veto (`1280×640` vs `17.69 s` Stock Native `64 spp` OIDN):**
    - Baseline 1-sf MetalFX `2×` upscale (`32 spp`): `2.68 s` (`6.6×`), smeared Ponte windows (`0.1236×` crop sharpness, `22.84 dB` Ponte / `22.93 dB` full, `+0.0122` bias).
    - **MetalFX 1-sf + `ALBEDO_NATIVE_PRIMARY_EDGE=1` (`0035`):** **`1.96 s` (`9.0×` faster than Stock!)**, full PSNR **`24.07 dB` (`+1.14 dB`)**, SSIM **`0.925`** (`+0.026`), signed bias cut **`13×`** (`+0.0122 → -0.00096`), Ponte window sharpness restored **`12.2×`** (`0.1236× → 1.51×`) with crisp individual windows and rooftop beacon ring.
    - Note: `0035` currently hooks `PathTrace::denoise()` (1-sf path); wiring `0035` into `PathTrace::render_metalfx_subframes()` (`SUBFRAMES=4`) and 2× AA native edges is queued for Wave 8.
  - **Jozi Dusk Street (`1280×720`):** `25.39 s` Stock `64 spp` → **`2.94 s` (`8.6×` faster)** with laser-sharp neon signage, Hillbrow Tower rings, and distant Ponte windows (`skyline_mfx_4sf`: **`1.69 s` = `8.4×`** vs `14.28 s` Stock).
- **Temporal ReSTIR DI (`0034`, `ALBEDO_RESTIR_TEMPORAL=1` — Kept Strictly Opt-In / Experimental):**
  - Fixed visibility survivorship bias, added exact solid-angle reconnection Jacobian (`48 B/pixel`), and added per-frame `frame_gen` validation + incoming ping-pong buffer clear (`<= 0.20%` error in 200k-trial Monte Carlo verification; `0.0` bias on hard camera-cut reset `37.544 dB` exact match).
  - **Honest live M3 Skyline receipt (`16 spp` 4-frame pan vs `128 spp` Stock GT):** Ran **`1.53×` slower** (`5.04 s` vs `3.29 s`) with **`-2.0 dB` (`35.57` vs `37.57 dB`)** and `-0.0098` negative bias on 70k mesh-triangle emitters. Remains off by default until triangle-emitter MIS/barycentric reconstruction is debugged.
- **Forward Linear Relighting (`render.relight_batch`) & Correlated Residual Path Integrals (`render.residual_edit`):**
  - **1,024-Rig Forward Linear Relighting on `jozi_street_shot.blend` (`1280×720`, 16 lights, `albedo relight --count 1024`):**
    - Cold (16-light basis capture + 1,024 full-res linear frames + top-8 OCIO AgX LUT33 PNGs): **`17.87 s`** (`additivity_max_err = 0.0`, `reconstruction_max_err_f32 = 7.6e-6`, strictly bounded `peak_working_mb = 196.88 MiB`, **~1,455× faster** than 1,024 brute-force Stock `25.39 s` frames).
    - Warm 1,024 full-res `1280×720` linear frames: **`6.49 s`** total (**`280.15 FPS`** pure BLAS / **`157.72 FPS`** end-to-end with luminance stats).
    - Warm 1-rig interactive relight + AgX PNG: **`199.8 ms`** (`6.36 ms` recombine, **`21.9×`** faster than fresh 32 spp Cycles at **`57.73 dB`** linear PSNR; **`127×`** faster than Stock 64 spp).
  - **Correlated Residual Path Integrals (`move_car +4.0 m`, `1280×720` `32 spp` base / `8 spp` paired ROI / `1 spp` sparse unbiased bg):**
    - Preserves full signed negative/positive differences (`delta_min = -114.00`, `delta_max = +132.50`, `25.5%` negative ROI pixels cleanly removing old car + wet-puddle taillight reflections!), **`signed_bias = -0.00007`**, **`52.89 dB`** linear PSNR vs fresh render; `1.04×` edit speedup at `32 spp` (`40.7%` screen ROI; scales up cleanly at `128–256 spp`).
    - Hard camera cut (`Cam_Skyline_Cut`): `strategy = "full_rerender_camera_cut"`, `invalidated_history = true`, **`58.07 dB`** linear PSNR, zero ghosting.
- **Multi-Project Isolation, Bounded Worker Pool (`--max-workers 1..=8`), Fair Scheduling & 29-Tool MCP (`90/90` Rust tests, `9/9` isolation tests, `0` clippy `-D warnings`):**
  - Fixed all four cross-project isolation hazards: per-session logical-to-physical material ownership + cross-scene COW on donor/clone/branch writes (`slot.link = 'OBJECT'` preserving shared meshes), scoped reachable-only `.blend` export restoring clean logical names, non-destructive `bpy.data.libraries.load`, deep camera-data separation, and session-scoped object/material resolution.
  - Added transactional cross-worker session migration with monotonic generation retirement, durable per-session checkpoint export + automatic cleanup on eviction/restore, atomic `SlotState::Starting` reservation enforcing `--max-workers`, and pool-wide RAII `in_flight_reserved_bytes` memory admission.
  - **Live 8-Client Stress Gauntlet on Wave 7 Daemon (`--max-workers 2`, `106.4 MiB` idle MetalRT footprint, peak `4.04 GiB` live on 8 GB M3, `0` OOMs, `0` restarts):**
    - **8-Client Isolated Projects (`Paint` material collision + 8 RGB colors + 8 lenses inside one warm worker):** **`8/8` live isolated (`0.0` color/lens error), `8/8` reopened `.blend` exports isolated (`scenes_count=1`, clean `"Paint"`, `0.0` error), `edit_p50 = 7.78 ms`, `edit_p95 = 49.27 ms`, fairness `1.016×`, `0` errors.**
    - **8-Client Shared Jozi City (`285k` tris, mixed skeleton/impact/inspect/edit/verify/lookdev/Cycles):** **`8/8` clients, `0` errors**, `edit_p50 = 161.34 ms` (note: blocking 8 s shared-session Cycles render raised shared-session `edit_p95` to `7.91 s`; Wave 8 targets non-blocking read snapshots / copy-on-render worker offloading).
  - First-class CLI commands (`albedo edit`, `albedo relight`, `albedo residual`, `albedo open --isolation private --project <id>`) and expanded **29-tool MCP server** passing `scripts/check.sh` (`6/6` gates).

## Wave 8 — Zero-Overhead Default E0, 4-Subframe AA Native Edges, Fixed Temporal ReSTIR & Non-Blocking Concurrency (38 Patches `0001`–`0038`)
Measured live on the same 8 GB Apple M3 MacBook (`Blender 5.2.6 LTS` @ `7ff2de0bb2c1`) directly against the unpatched same-commit `Stock 5.2.6` control binary (`38/38` sequential patch queue, `92/92` Rust tests, `0` clippy warnings):

- **Fix 1 — Eliminate Non-Hair Strict `E0` Overhead & Default-ON Compact Opaque (`0036`):**
  - `CYCLES_METAL_PROFILING=1` hardware profiling showed Wave 7 GPU kernels (`3.78 s`) already beat Stock (`4.26 s`, `1.13×`), pinpointing two overheads: small `< 4 MiB` hot GPU lookup tables (`light_tree_nodes`, `shaders`, `tri_shader`, `svm_nodes`) in `NoCopy` `StorageModeShared` (`+145 ms`) and the fixed `2M` path cap (`+30%` dispatches) on light `< 256 MiB` scenes.
  - Gated `NoCopy` on `>= 4 MiB` buffers, kept adaptive `4,194,304` path states when `stats_.mem_used < 256 MiB` (dropping safely to `2,097,152` at `>= 256 MiB`), and flipped `0033` (`ALBEDO_COMPACT_OPAQUE`) **ON by default** (opt-out via `ALBEDO_COMPACT_OPAQUE=0`).
  - **Live Same-Commit Default Results (ZERO env flags):**
    - **`Albedo-Skyline.blend` (`1280×640`, `64 spp` raw E0):** Stock `5.2.6` **`8.57 s`** → **Wave 8 Default `7.61 s` (`1.13×` faster out of the box!)** at **`99.646 dB` linear PSNR, `1.0000` SSIM, `0.0` signed bias, `1.0000×` sharpness** (completely flipping Wave 7's `-22%` overhead).
    - **Held-Out Botanical Honeybee (`186,931` hairs, Native 2K `1920×1440`, `96 spp` Adaptive + OIDN):** Stock `5.2.6` **`135.94 s`** → **Wave 8 Default `84.93 s` (`1.60×` out of the box immediately post-compile; `63.20 s` / `2.15×` cool thermal)** at `44.37 dB` / `0.9994` SSIM, `+0.59%` sharpness.
    - **Jozi Street / Skyline E0 exactness:** `67.97 dB` / `68.85 dB` (`1.0000` SSIM, `0.0` signed bias).
- **Fix 2 — Wire Patch `0035` Into `4`-Subframe Halton MetalFX + `2 spp` Anti-Aliased Native Primary Edges (`0037`):**
  - Hooks `render_native_primary_edge_guide()` (`ALBEDO_NATIVE_PRIMARY_EDGE_SPP=2` centered diagonal subpixel jitter, exact `native_sample_scale` normalization, `DENOISING_PASS_ALBEDO_MIN_DEPTH`-aware depth handling, half-res `PASS_EMISSION` subtraction on intermediate temporal subframes, and `native_pass_albedo` bilateral edge weight) into `use_metalfx_subframes` (`SUBFRAMES=4`).
  - **Ponte City / `Albedo-Skyline.blend` (`1280×640` vs `17.69 s` Stock `5.2.6`):**
    - `4-sf Halton` baseline (`2.29 s`): `22.05 dB` full / `22.00 dB` Ponte (`0.861` SSIM, `0.271×` sharpness).
    - `1-sf + 0037` (`2 spp` AA, **`2.33 s` = `7.6×` faster**): **`25.64 dB` full (`+1.57 dB` vs Wave 7 `0035`) / `24.50 dB` Ponte (`0.950` SSIM, `1.28×` sharpness)**.
    - **`4-sf Halton + 0037` (`2 spp` AA, `3.08 s` = `5.7×` faster):** **`25.78 dB` full (`+3.73 dB` over 4-sf baseline, `+1.71 dB` over Wave 7) / `25.09 dB` Ponte (`+3.10 dB` over 4-sf baseline), `0.9526` full / `0.9481` Ponte SSIM, `-33%` MAE**, visually combining smooth 4-sf dark concrete bands with razor-sharp anti-aliased 2–4 px windows and red crown ring.
  - **Jozi Dusk Street & Skyline `4-sf + 0037` (`1280×720`):** Street **`3.92 s` (`6.7×` vs `26.30 s` Stock, `25.31 dB` / `0.952` SSIM)**; Skyline Cut **`2.22 s` (`6.4×` vs `14.28 s` Stock, `27.48 dB` / `0.9774` SSIM)**.
- **Fix 3 — Temporal ReSTIR DI Ray Offset, Multi-Sample Independence & `LIGHT_TRIANGLE` Parity (`0038`):**
  - Added Cycles' exact `integrate_surface_ray_offset` before `scene_intersect_shadow` (fixing grazing self-intersection bias), gated temporal reuse to `sample == albedo_restir_write_sample` (eliminating multi-sample correlation & redundant shadow rays at `spp > 1`), and restored `light_tree_emitters[emitter_id].visibility_flag` + `PATH_RAY_MIS_HAD_TRANSMISSION` on reconstructed triangle emitters.
  - **Live `Albedo-Skyline.blend` 4-frame pan + hard cut vs `128 spp` Stock GT:**
    - `1 spp` interactive pan: **`+0.40 dB` PSNR win (`23.98` vs `23.58 dB`), `-9.2%` MAE, `-4.5%` RMSE**.
    - `16 spp` pan: **zero slowdown** (`3.01–3.48 s` vs `3.11–3.84 s`, down from `1.53×` slower in Wave 7), **`37.558` vs `37.571 dB` (`0.01 dB` parity)**, signed bias reduced **`20×` (`-0.0098 → -0.0005`)**, hard cut **`37.544 dB` / `0.0` bias**. (Still remains opt-in via `ALBEDO_RESTIR_TEMPORAL=1` for interactive 1–2 spp workloads.)
- **Fix 4 — Non-Blocking Read-Only Cache & Busy-Worker Spillover Load-Balancing (`crates/albedo-arbiter/src/daemon.rs`, `92/92` Rust tests):**
  - Expanded `ReadOnlyCache` to all 5 pure read methods (`scene.skeleton`, `scene.inspect`, `scene.impact`, `scene.memory_audit`, `verify`), fixed read-only `render` engine flags not to trigger mutation invalidation, and added RAII `heavy_in_flight` tracking + `< soft_watermark - 10%` memory-gated spillover onto Worker 1 when opening concurrent sessions on a busy `.blend` worker (`--max-workers >= 2`).
  - **Live 8-Client Shared Jozi City (`285k` tris, `0` errors):** `edit_p50_ms` dropped **`4.7×` (`161.34 ms → 34.30 ms`)**, Client 3 cached audits dropped **`53×` (`8,345 ms → 157 ms`, `0.04 ms` cache hits)**, Client 4 (`jozi_cam_4`) spilled cleanly onto Worker 1 dropping **`11.5×` (`8,390 ms → 731 ms`, edits `0.23–1.76 ms`)**, daemon `exec_latency.p50 = 1.57 ms` / `p95 = 89.93 ms`, steady RAM `2.12 GiB` (`24.6%` of 8 GB).

## Wave 9 evaluation

Preserve the Wave 8 comparison point. Replay the complete stack in order from the pinned upstream tree. The previous static check encoded an older queue length and allowed an absent checkout to skip verification. Use `BLENDER_SRC=/path/to/clean/blender ./scripts/check.sh` and verify the actual queue length in its output.

Record Stock, Wave 8 and candidate runs separately. Count uncached edits through readback, use physical footprint for capacity, include the build-up cost of reusable state and inspect hard crops in addition to scalar scores. A shorter trace establishes only the interval exercised. Keep preview results distinct from full-resolution Cycles comparisons.

The [experiment guide](docs/wave9.md) describes activation, test commands and scope. Hardware acceptance belongs to the run-specific audit manifest, including binary hashes and failed observations. No earlier row in this ledger serves as a Wave 9 measurement.
