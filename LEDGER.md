# Albedo — Engineering Ledger

## Current Status
**Milestone 2: COMPLETE (Verified live on Apple M3, 8 GB Unified Memory, Blender 5.2.1 LTS).**

Delivered compiled Rust `albedo` v0.2 binary (`21` typed MCP tools, shared-scene collaborative object leases with `-32011` enforcement, zero-copy `ALBEDO01` `mmap` SHM frame bus, `skeleton`/`impact`/`optimize`/`lease` CLI subcommands), resident persistent Blender 5.2 MetalRT worker (`agent.optimize_until`, `scene.skeleton`, `scene.impact`, `shm_out`, X-Ray oracles, unbiased 2-basis & 3-way inverse lighting), turnkey macOS/Linux patched-Blender build & A/B benchmark harness (`.github/workflows/build-patched-blender.yml`, `scripts/build-patched-blender.sh`, `scripts/bench-ab-blender.py`), and 8 verified surgical C++/Metal patches for `blender-v5.2-release`.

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

## Next Milestone Candidates (Milestone 3)
1. Compile patched Blender 5.2 (`0001..0008`) on ephemeral Linux VM (cross-platform C++ verification) and Apple Silicon `macos-15` runner (full Metal/MetalRT binary), then run `scripts/bench-ab-blender.py --strict`.
2. Upstream pure bug-fix PRs (`0001`, `0002`, `0003`, `0004`, `0005`) to `projects.blender.org`.
3. Direct Metal/MPS GPU Gram reduction for `solve_lighting` + elastic remote GPU overflow (`XXH3-128` Merkle delta sync).
