# Albedo — Engineering Ledger

## Current Status
**Milestone 3: COMPLETE (Verified live on Apple M3, 8 GB Unified Memory, Blender 5.2.1 LTS + macOS 27.0.1 MetalFX).**

Delivered native Apple Silicon MetalFX Turbo Render Engine (`native/albedo-metalfx/albedo_metalfx.mm` with `MTLFXTemporalDenoisedScaler` 6-G-buffer neural ray reconstruction, `MTLFXSpatialScaler` HDR, and persistent `serve` pipeline cache), `render.turbo` worker + Rust control plane + `albedo turbo` CLI + **22** typed MCP tools (`albedo_render_turbo`), and Wave-2 deep C++/Metal Blender 5.2 patches (`0009`–`0013`) bringing the verified upstream patch queue to **13/13** clean patches (`0001`–`0013`).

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

## Next Milestone Candidates (Milestone 4)
1. Trigger `.github/workflows/build-patched-blender.yml` (`compile_blender=true` on `macos-15`) to compile the full 13-patch Apple Silicon Blender 5.2 binary and run `scripts/bench-ab-blender.py --strict`.
2. Upstream pure bug-fix PRs (`0001`–`0005`, `0008`, `0011`, `0013`) to `projects.blender.org`.
3. Direct Metal/MPS GPU Gram reduction for `solve_lighting` + elastic remote GPU overflow (`XXH3-128` Merkle delta sync).
