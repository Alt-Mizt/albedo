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
| **Perceptual Turbo Render (`render.turbo`) — 489,531-Hair Tiger `1920×1440` (2K)** | `20.53 s` (`64 spp` Cycles MetalRT + OIDN) | **`2.46 s`** (`metalfx_spatial_oidn`, `0.5×`, `8 spp`, **`30.13 dB`** PSNR) · **`3.62 s`** (`metalfx_denoised`, `16 spp`, **`29.58 dB`** PSNR) | **`8.35×`** (`spatial`) / **`5.67×`** (`denoised`) faster |
| Native Apple M3 MetalFX GPU stage (`albedo-metalfx serve`) | Cold subprocess `1.12–3.84 s` | Persistent NDJSON scaler cache: **`14.3 ms`** warm (`3.38 ms` GPU) for `640×480 → 1280×960` HDR, `0` `MTL_DEBUG_LAYER=1` warnings | **`78×`** faster MetalFX stage |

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
 │  • Exact Unbiased Inverse Lighting (2-basis & 3-way cyclic smooth  │
 │    glint-rejected U-statistic with `B_0` fixed-emission split)     │
 │  • Inverse Geometry Nodes / transform Gauss-Newton solver          │
 │  • In-memory `branch` snapshot/checkout/diff/bisect + `render_roi` │
 │  • Perceptual `P0` Turbo Render (`render.turbo`): half-res Cycles  │
 │    MetalRT + 6 G-buffers -> native `albedo-metalfx serve` daemon   │
 │    (`MTLFXTemporalDenoisedScaler` + `MTLFXSpatialScaler` HDR)      │
 └────────────────────────────────────────────────────────────────────┘
                                  │
         Surgical C++/Metal Patch Queue (`patches/blender-5.2/`)
         13 independently verified patches cleanly applying to 5.2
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

### 5. Native Apple Silicon MetalFX Turbo Render Engine (`native/albedo-metalfx/` + `render.turbo`)
For fast photoreal previews and single-frame `P0` renders on Apple Silicon:
- Native compiled Objective-C++ (`C++20`, `-fobjc-arc`, zero external dependencies) binary `albedo-metalfx` exposes both **`MTLFXTemporalDenoisedScaler`** (macOS 26+ hardware neural ray reconstruction consuming Cycles' `Image`, `Denoising Albedo`, `Denoising Specular Albedo`, `Denoising Normal` transformed to world space, `Denoising Roughness`, NDC `Depth`, and `worldToView`/`viewToClip` camera matrices) and **`MTLFXSpatialScaler`** (HDR upscaling paired with Cycles GPU OIDN).
- Runs in a persistent NDJSON **`albedo-metalfx serve`** mode inside the worker with bounded scaler/texture caching, collapsing MetalFX turnaround from `1.12–3.84 s` cold down to **`14.3 ms`** warm (`3.38 ms` GPU) over our zero-copy `ALBEDO01` `mmap` SHM bus, then encodes final PNG/EXR/JPEG through Blender's exact active View Transform (AgX).
- Falls back cleanly to standard Cycles MetalRT on non-macOS or unsupported hosts.

### 6. Surgical Blender 5.2 C++/Metal Patch Queue (`patches/blender-5.2/`)
Thirteen minimal, upstream-ready patches verified individually, combined, sequentially, and in reverse via `git apply --check` against `blender-v5.2-release` (`7ff2de0b`):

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

# Perceptual P0 Turbo render (half-res Cycles MetalRT + Apple Silicon MetalFX upscaling/ray reconstruction)
./target/release/albedo turbo --session hero --res 1920x1440 --samples 16 --scale 0.5 --mode spatial --out hero_turbo.png
./target/release/albedo turbo --session hero --res 1920x1440 --samples 16 --scale 0.5 --mode denoised --out hero_denoised.png

# Snapshot, diff, checkout, or bisect scene history
./target/release/albedo branch snapshot --session hero --label "before-tweaks"
./target/release/albedo branch bisect --session hero --commits c1,c2,c3,c4 --oracle-code BURIED_OBJECT

# Export safely to GLB, USDZ, or .blend
./target/release/albedo export --session hero --format glb --out scene.glb
```

### Connect via MCP (`2024-11-05` stdio)
Albedo exposes all **22** typed tools (`albedo_status`, `albedo_session_open`, `albedo_session_close`, `albedo_inspect`, `albedo_skeleton`, `albedo_impact`, `albedo_apply_ir`, `albedo_verify`, `albedo_optimize_until`, `albedo_solve_lighting`, `albedo_solve_constraints`, `albedo_render_roi`, `albedo_render`, `albedo_render_turbo`, `albedo_branch_snapshot`, `albedo_branch_checkout`, `albedo_branch_diff`, `albedo_branch_bisect`, `albedo_lease_acquire`, `albedo_lease_release`, `albedo_lease_list`, `albedo_export`) over standard MCP stdio, with optional `--auto-start`:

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
# With a local Blender 5.2 checkout to dry-run all 13 C++/Metal patches:
BLENDER_SRC=/path/to/blender-5.2 ./scripts/check.sh
```

Run the live adversarial, multi-agent M3, inverse-lighting, and MetalFX Turbo suites against a disposable daemon (see [tests/README.md](tests/README.md)):

```sh
./target/release/albedo serve --socket /tmp/albedo-check.sock
python3 tests/test_oracles_adversarial.py --socket /tmp/albedo-check.sock
python3 tests/test_m2_features.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend
python3 tests/bench_multi_agent_m3.py --socket /tmp/albedo-check.sock
python3 tests/test_inverse_light_live.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend
python3 tests/test_m3_turbo_render.py --socket /tmp/albedo-check.sock --tiger /path/to/panthera_tigris.blend --res 1920x1440
```

### Building Patched Blender 5.2 (`0001`–`0013`)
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
- `crates/albedo-arbiter` — Multi-tenant daemon supervisor and macOS Unified Memory OOM shield
- `crates/albedo-cli` — Unified CLI + MCP `2024-11-05` stdio server (`albedo`)
- `native/albedo-metalfx` — Native Apple Silicon MetalFX engine (`MTLFXTemporalDenoisedScaler` + `MTLFXSpatialScaler` HDR + persistent `serve` mode)
- `worker/albedo_worker` — Resident Blender 5.2 MetalRT worker (oracles, inverse lighting, inverse GN, SceneIR, branching, ROI/export, `render.turbo`)
- `patches/blender-5.2` — Thirteen verified surgical C++/Metal patches (`0001`–`0013`) for `blender-v5.2-release`
- `tests` — Live adversarial oracle suite, 4-agent M3 concurrency benchmark, inverse-lighting validation, and MetalFX Turbo render benchmark
- `SPEC.md` / `PROTOCOL.md` / `LEDGER.md` — Architecture spec, wire protocol reference, and engineering ledger

---

## Licensing

- **Rust Control Plane (`crates/*`):** Apache-2.0 (see [LICENSE](LICENSE)).
- **Blender Worker (`worker/albedo_worker/*`):** Runs in-process with Blender's `bpy` API (`GPL-2.0-or-later` compatible).
- **Blender 5.2 Patch Queue (`patches/blender-5.2/*`):** Matches the upstream license of each patched file (`Apache-2.0` under `intern/cycles/`, `GPL-2.0-or-later` under `source/blender/`).
