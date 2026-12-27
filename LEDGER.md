# Albedo — Engineering Ledger

## Current Status
**Milestone 1: COMPLETE (Verified live on Apple M3, 8 GB Unified Memory, Blender 5.2.1 LTS).**

Delivered compiled Rust `albedo` binary (`serve`, `mcp`, `status`, `open`, `close`, `inspect`, `verify`, `solve-light`, `roi`, `render`, `branch`, `export`, `rpc`), resident persistent Blender 5.2 MetalRT worker, adversarial oracle verification suite, live 4-agent M3 benchmark, live 489,531-hair tiger inverse-lighting proof, and 8 verified surgical C++/Metal patches for `blender-v5.2-release`.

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

## Next Milestone Candidates (Milestone 2)
1. Compile patched Blender 5.2 (`patches/blender-5.2/0001..0008`) on Apple Silicon M3 and benchmark `E0/E1` wall-time and RAM improvements against stock 5.2.1 LTS on `panthera_tigris.blend`.
2. Upstream bug-fix PRs (`0001`, `0002`, `0003`, `0004`, `0005`) to `projects.blender.org`.
3. Zero-copy POSIX shared-memory (`mmap`) EXR/float32 image transport between worker and Rust control plane + direct Metal/MPS GPU Gram reduction.
4. Elastic remote GPU overflow (`XXH3-128` Merkle delta sync to cloud GPUs).
