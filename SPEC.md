# Albedo — Hard Specification Sheet (v0.1 → v1.0)

**Mission:** Turn Blender 5.2 + Apache-2.0 Cycles into a multi-tenant, self-checking, 10×–100× faster agent-native 3D engine that runs multiple concurrent agents smoothly on an **8 GB Apple Silicon laptop** with zero loss in visual fidelity, while staying cleanly rebasable onto upstream Blender.

## 1. Target Hardware & Envelope
- **Baseline local machine:** Apple M3 (10-core GPU with MetalRT, 18 TOPS ANE, **8 GB Unified Memory**).
- **Hard local RAM ceiling (Multi-Tenant Arbiter):**
  - Soft watermark: `55%` of physical RAM (`~4.4 GiB` on 8 GB Mac) -> evict cold scene/cache chunks & trigger GC.
  - Hard watermark: `72%` of physical RAM (`~5.75 GiB` on 8 GB Mac) -> reject/pause heavy new jobs & prevent macOS swap death.
- **Elastic cloud overflow (Milestone 3):** Content-addressed `XXH3-128` delta sync to remote GPUs (Pegasus / Colab / Spot) streaming only changed chunks.

## 2. Hard Performance & Accuracy Gates

| Capability | Baseline (Stock Blender 5.2 CLI) | Milestone 1 Target (Zero Compile) | Milestone 2–3 Target (C++/Metal Core) | Fidelity Class |
|---|---:|---:|---:|---|
| Cold-to-ready agent action RTT | `~1,514 ms` (loads 79 `bl_ui` modules) | **`< 15 ms`** warm IPC RTT (`>100×`) | **`< 80 ms`** cold `--headless-engine` boot | `E0` |
| Concurrent agents on 8 GB M3 | 3–4 processes → swap death (`>9 GB`) | **4+ concurrent sessions**, 1 shared MetalRT worker, **`< 4.5 GiB` peak RSS** | Multi-worker shared GPU/texture pool | `E0` |
| 512-rig lighting search (489k-hair tiger) | `~399 s` warm / `~1,675 s` cold | **`< 6 s` total** (`~1 ms` solve, **`≥50×` speedup**), **`< 5%`** recovered weight L2 error | Zero-copy `RenderPass` GPU reduction | `E1` |
| Pre-render bug detection (`verify`) | Minutes (manual render + VLM loop) | **`< 50 ms`** structured JSON oracle catching buried parts, shelves, grounding, shader/GLB lint (100% recall on planted adversarial fixtures) | `< 5 ms` unified MetalRT TLAS | `E0` |
| Tight-crop object inspection (`render_roi`) | Full-frame render (`~6–10 s`) | Auto-projected padded `R_BORDER|R_CROP` rendering **only target pixels** (`2×–8×` faster) | Zero-copy `IOSurface` / `shm` readback | `E0` |
| Scene checkpoint & rollback (`branch`) | Full `.blend` disk save/load (`~500 ms+`) | **`< 50 ms`** in-memory snapshot/restore + `XXH3-128` Merkle diff + automated `bisect` | `< 2 ms` `ImplicitSharingInfo` C++ CoW DAG | `E0` |
| Single-frame Cycles MetalRT render | `14.10 s` (2 cams, 489k hairs) | **`≤ 12.6 s`** (`≥90 dB` PSNR, bit-equivalent via persistent MetalRT + scrambling) | **`2.5×–5×` `E0/E1`**, **`10×–20×` `P0`** (`>42 dB` PSNR, `LPIPS < 0.01`) | `E0`/`E1`/`P0` |

## 3. Fidelity Contract
- **`E0` (Exact):** Bit-identical computation or exact lossless geometry/scene semantics.
- **`E1` (Equivalent Physics):** Exact same underlying light-transport integral (unbiased two-basis cross-matrix solver, unbiased RR, fixed IS PDF).
- **`P0` (Perceptual Equivalence):** `> 42 dB` PSNR, `LPIPS < 0.01`, separate high-contrast eye/hair/edge crop gates + blinded verification.

## 4. Architecture Boundaries (Clean Separation & License Hygiene)
- **Control Plane (`crates/*`, Rust, MIT/Apache-2.0):** Standalone compiled `albedo` binary — CLI, MCP stdio server, Unix-socket RPC router, multi-tenant scheduler, macOS `phys_footprint` memory arbiter, `XXH3-128` Merkle branch/delta store. Talks to Blender strictly over Unix Domain Socket + mmap/POSIX shared memory.
- **Resident Engine Worker (`worker/albedo_worker/`, Python inside Blender 5.2, GPL-compatible):** Runs inside a single warm Blender 5.2 MetalRT process (no GUI, `use_persistent_data=True`), executing multi-scene isolation, `<10 ms` X-Ray oracles, unbiased inverse lighting, inverse Geometry Nodes constraints, declarative `SceneIR` reconciliation, fast bulk NumPy ops, and ROI rendering.
- **Surgical C++/Metal Patch Queue (`patches/blender-5.2/`, GPL/Apache-2.0 matching upstream):** Razor-thin, independently testable upstreamable fixes against `blender-v5.2-release` so Albedo stays cleanly rebasable on Blender 5.3/5.4/6.0.

## 5. Single Gate Command
`./scripts/check.sh` must exit `0` before every commit:
1. `cargo fmt --check` + `cargo clippy --all-targets -- -D warnings` + `cargo test --workspace`
2. Python syntax/lint check on `worker/albedo_worker/` & `tests/`
3. Live adversarial verification suite (`tests/test_oracles_adversarial.py`) proving every oracle catches real planted 3D defects
4. Live end-to-end daemon + inverse lighting + multi-agent M3 smoke test
