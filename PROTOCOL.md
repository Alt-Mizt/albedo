# Albedo Wire Protocol (`v1`)

All communication between the Rust control plane (`albedo` daemon / CLI / MCP server) and the resident Blender 5.2 engine worker uses **newline-delimited JSON-RPC 2.0 (NDJSON)** over a local **Unix Domain Socket** (`$XDG_RUNTIME_DIR/albedo.sock` or `/tmp/albedo-<uid>.sock`), paired with **file-backed `mmap` / shared-memory buffers** under `/tmp/albedo-shm-<uid>/` for bulk float32 images and arrays.

## Framing
- One UTF-8 JSON object per line (`\n`-terminated, max 16 MiB control message).
- Request: `{"jsonrpc":"2.0","id":1,"method":"<method>","params":{...}}`
- Response: `{"jsonrpc":"2.0","id":1,"result":{...}}` or `{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"...","data":{...}}}`

### Reserved Application Error Codes
- `-32000`: Generic worker execution error (`ERR_WORKER_ERROR`)
- `-32010`: Physical memory hard watermark exceeded (`ERR_MEMORY_BUDGET`)
- `-32011`: Shared-scene collaborative lease conflict (`ERR_LEASE_CONFLICT`, carries `data.conflicts`)
- `-32012`: Referenced session does not exist (`ERR_SESSION_NOT_FOUND`)
- `-32013`: Resident worker unavailable or disconnected mid-request (`ERR_WORKER_UNAVAILABLE`)

## Required Worker & Control-Plane Methods (`albedo-arbiter` + `albedo_worker`)
Every scene-mutating or querying method accepts an optional `"session": "<session_id>"` (default `"default"`). Each session maps to an isolated `bpy.data.scenes["albedo_sess_<id>"]` inside the single persistent Blender MetalRT process, keeping GPU context, OIDN weights, and compiled kernels resident with zero cold boots. Mutating methods (`scene.apply_ir`, `solve_constraints`, `solve_lighting`, `solve.differentiable` when `apply` is `true`/omitted, `agent.optimize_until`, `branch.checkout`, `scene.compress`) also accept an optional `"agent_id": "<id>"` (default `"anonymous"`) checked by the Rust arbiter against active collaborative object leases before forwarding to the worker.

1. **`ping`** -> `{"ok": true, "blender_version": [5, 2, 1], "metalrt": true, "pid": 12345, "sessions": ["default"]}`
2. **`health`** -> `{"pid": 12345, "blender_mem_bytes": ..., "blender_peak_bytes": ..., "sessions": [...], "active_session": "...", "loaded_blend": "..."}`
3. **`session.open`** (`{"session": "s1", "blend_path": "/abs/path.blend" | null, "reset": true}`)
   - Loads a `.blend` or creates a clean empty scene in the named session, enables `MetalRT = ON`, `use_persistent_data = True`, `auto_scrambling_distance = True`.
   - Returns `{"session": "s1", "scene_name": "...", "objects": N, "elapsed_ms": ...}`.
4. **`session.close`** (`{"session": "s1"}`) -> frees session scene + orphan datablocks + returns freed stats.
5. **`scene.inspect`** (`{"session": "s1", "include_materials": true}`)
   - Returns compact structured world skeleton (`<500` tokens typical): objects with `name`, `type`, `world_aabb`, `dims`, `verts`, `polys`, `curves`, `materials`, `lights`, `cameras`, `total_tris`, `total_curves`.
6. **`scene.apply_ir`** (`{"session": "s1", "ops": [...]}`)
   - Declarative, context-free (zero `bpy.ops`!) scene mutations:
     - `create_primitive` (`mesh`: cube/sphere/plane/cylinder + `location`, `rotation`, `scale`, `material`)
     - `set_transform` (`object`, `location`, `rotation_euler`, `scale`)
     - `set_light` (`object`, `energy`, `color`, `size`, `light_type`)
     - `set_camera` (`object`, `location`, `target`, `lens`, `fstop`)
     - `set_material_pbr` (`material`, `base_color`, `roughness`, `metallic`, `coat_weight`, `coat_roughness`, `emission_strength`)
     - `create_mesh_bulk` (`name`, `verts_flat`, `faces`, `material`) — direct `foreach_set` bulk C++ upload
     - `set_fcurve_bulk` (`object`, `data_path`, `index`, `frames`, `values`) — avoids $O(N^2)$ `fcurve.cc` reallocation!
     - `delete_object` (`object`)
     - `exec_safe` (`code`) — optional explicit opt-in escape hatch when needed (disabled by default in strict sandbox mode).
7. **`verify`** (`{"session": "s1", "camera": null, "checks": ["geometry","visibility","grounding","framing","materials","radiance"], "ground_z": 0.0, "radiance_probe": false}`)
   - Runs the sub-10ms X-Ray Verification Suite and returns:
     - `passed`: bool (`errors == 0`)
     - `summary`: `{errors, warnings, elapsed_ms}`
     - `geometry`: interpenetrating mesh pairs (via `BVHTree.overlap`), non-manifold/degenerate counts, sharp dihedral "shelf" discontinuities on smooth-shaded meshes
     - `visibility`: buried/occluded sub-objects (Fibonacci + camera raycasts reporting `occluded_fraction`, `occluder`, `escape_vector`)
     - `grounding`: floating/sunk objects vs `ground_z` with exact `gap_m` & `delta_z`
     - `framing`: active camera projected NDC bounds, `clipped_edges`, `subject_coverage_pct`
     - `materials`: static `InlineShaderNodes` audit — missing/unpacked images, colorspace mismatches (`sRGB` on Normal/Roughness), `Coat` glare traps over dark albedo, disconnected nodes, and glTF2 dropped-vertex-color lint
     - `radiance` (optional 64×64 probe): `p01/p50/p99` linear luminance, `clipped_pct`, `crushed_pct`
     - `issues`: flat ranked list `[{"severity": "error"|"warning", "code": "...", "object": "...", "message": "...", "fix_hint": {...}}]`
8. **`solve_lighting`** (`{"session": "s1", "camera": null, "lights": [...] | null, "target_exr": "...", "target_weights": [...] | null, "res": [512, 384], "basis_samples": 16, "candidates": 512, "region_mask": null, "min_weight": 0.0, "max_weight": 5.0, "apply_solution": false}`)
   - Exact Unbiased Two-Basis Linear Light-Group Inverse Solver:
     - Automatically assigns light groups, disables clamping/adaptive/denoising for exact linearity, separates fixed emission $B_0 = \text{Combined} - \sum B_i$, renders independent basis passes $A$ & $B$ (`seed_a`, `seed_b`), builds unbiased cross-Gram matrix $G_{\text{cross}} = \frac{1}{2}(A^\top W B + B^\top W A)$, solves box-constrained quadratic objective, scores `candidates` rigs in ~1 ms, and optionally applies the optimal energies to the live scene.
     - Returns `{lights, solved_weights, naive_weights, basis_a_s, basis_b_s, solve_ms, score_candidates_ms, candidate_speedup_est, additivity_max_err, condition_number, gram_bytes, weight_l2_err_pct (if target_weights given)}`.
9. **`solve_constraints`** (`{"session": "s1", "object": "...", "targets": [{"metric": "height"|"width"|"depth"|"min_z"|"center_z", "value": 1.0}], "params": [{"kind": "modifier_input"|"transform", "target": "...", "min": 0.1, "max": 5.0}], "max_iters": 12}`)
   - Inverse procedural/geometry constraint solver using finite-difference sparse Jacobian + damped Gauss-Newton with automatic rollback if residual worsens.
10. **`render`** (`{"session": "s1", "camera": null, "res": [960, 720], "samples": 64, "output_path": "...", "engine": "CYCLES"|"BLENDER_EEVEE", "curve_shape": "RIBBONS"|"THICK", "shm_out": false}`)
    - Persistent MetalRT Cycles or EEVEE render, returning `{output_path, elapsed_ms, res, samples, metalrt}` (plus optional `shm_path` when `shm_out: true`).
11. **`render_roi`** (`{"session": "s1", "object": "...", "camera": null, "pad": 1.8, "res": [1024, 768], "samples": 48, "output_path": "...", "shm_out": false}`)
    - Projects target object's evaluated vertices into camera NDC, pads by `pad`, renders **only** that `R_BORDER | R_CROP` box at full optical resolution, returning `{output_path, border_ndc, crop_px, pixel_fraction, elapsed_ms}` (plus optional `shm_path` when `shm_out: true`).
12. **`branch.snapshot`** (`{"session": "s1", "label": "..."}`) -> captures fast in-memory scene state (transforms, lights, cameras, materials, modifier inputs + optional mesh digest) and returns `{commit_id, root_hash, elapsed_ms}`.
13. **`branch.checkout`** (`{"session": "s1", "commit_id": "..."}`) -> restores state atomically in milliseconds.
14. **`branch.diff`** (`{"session": "s1", "from": "...", "to": "..."}`) -> returns exact typed delta of mutated objects/lights/materials.
15. **`branch.bisect`** (`{"session": "s1", "commits": [...], "oracle_code": "..."}`) -> binary-searches commit list against `verify` to identify the exact first commit that introduced an oracle failure!
16. **`export`** (`{"session": "s1", "format": "glb"|"usdz"|"blend", "output_path": "..."}`) -> auto-wires `CoatColor` vertex color attribute safely for glTF2 export, saves cleanly, returns `{output_path, bytes, elapsed_ms}`.
17. **`lease.acquire`** (`{"session": "s1", "agent_id": "agent_a", "objects": ["Hero", "Key"], "ttl_secs": 60.0}`) — *handled directly in the Rust arbiter*
    - Atomically checks whether any requested object is actively leased by a different `agent_id` in `session` (after pruning expired leases).
    - If any conflict exists, mutates **no** lease state and returns JSON-RPC error `-32011` (`ERR_LEASE_CONFLICT`) with `data: {"conflicts": [{"session", "object", "owner", "remaining_secs"}]}`.
    - If uncontested (or renewing leases already owned by `agent_id`), grants/refreshes TTLs and returns `{"ok": true, "session": "s1", "agent_id": "agent_a", "acquired": [...], "expires_in_secs": 60.0}`.
18. **`lease.release`** (`{"session": "s1", "agent_id": "agent_a", "objects": ["Hero"] | null}`) — *handled directly in the Rust arbiter*
    - Releases the specified objects owned by `agent_id` in `session` (or all objects owned by `agent_id` in `session` when `objects` is omitted/`null`). Never releases leases owned by another agent.
    - Returns `{"ok": true, "session": "s1", "agent_id": "agent_a", "released": [...]}`. Closing a session via `session.close` automatically clears all leases in that session.
19. **`lease.list`** (`{"session": "s1" | null}`) — *handled directly in the Rust arbiter*
    - Prunes expired leases and returns all active leases (scoped to `session` when provided): `{"ok": true, "leases": [{"session", "object", "owner", "remaining_secs"}]}`.
20. **`scene.skeleton`** (`{"session": "s1", "max_objects": 32}`)
    - Returns an ultra-compact bounded world skeleton (scene counts, key spatial bounds, and at most `max_objects` prioritized objects) designed for tight-token-budget multi-agent orientation.
21. **`scene.impact`** (`{"session": "s1", "object": "..." | null, "material": "..." | null}`)
    - Computes the static dependency and blast-radius graph for a target object or material (parent/child hierarchy, modifier/constraint references, shared meshes/materials, and affected renderables) before mutation.
22. **`agent.optimize_until`** (`{"session": "s1", "agent_id": "agent_a", "object": "...", "camera": null, "ground_z": 0.0, "checks": [...], "targets": [...], "params": [...], "max_iters": 12, "rollback_on_fail": true}`)
    - Executes a bounded autonomous optimization loop inside the resident worker combining constraint/parameter updates with sub-10ms `verify` checks until targets and verification gates pass, rolling back automatically on regression. Guarded by arbiter lease checks across `object` and every `p["object"]` in `params`.
23. **`render.turbo`** (`{"session": "s1", "camera": null, "res": [1280, 960], "samples": 16, "scale": 0.5, "mode": "auto"|"denoised"|"spatial", "jitter_frames": 1, "output_path": "...", "shm_out": false, "curve_shape": "RIBBONS"|"THICK"|null, "color_pipeline": "blender_exact"|"fast_agx"|null, "session_history": false|true|null, "reset_history": false|true|null}`)
    - Apple Silicon hardware-accelerated turbo rendering pipeline: renders Cycles MetalRT at scaled internal resolution (`round(res * scale)`) and upscales/denoises to full target `res` via the native `albedo-metalfx` helper (auto-discovered by the Rust arbiter from `ALBEDO_METALFX_BIN` or `native/albedo-metalfx/bin/albedo-metalfx` and passed into the worker environment).
    - **Hardware MetalFX modes:**
      - `metalfx_denoised` (`mode: "denoised"` or `"auto"` when supported on macOS / Apple Silicon): Apple `MTLFXTemporalDenoisedScaler` fed with Cycles linear radiance + diffuse/specular albedo + world normals + depth/motion AOVs and optional sub-pixel Halton `jitter_frames` for simultaneous hardware denoising and upscaling.
      - `metalfx_spatial_oidn` (`mode: "spatial"` or `"auto"` fallback): Cycles OIDN denoising at internal resolution followed by Apple `MTLFXSpatialScaler` HDR upscaling to target `res`.
    - **Color pipeline & temporal session history:**
      - `color_pipeline`: `"blender_exact"` runs full Blender OCIO AgX; `"fast_agx"` uses native Metal GPU AgX tonemapping for minimal post-process latency.
      - `session_history` / `reset_history`: retains persistent MetalFX temporal denoiser history across consecutive `render.turbo` calls in the same session (`session_history: true, reset_history: false`) or resets the history buffer before rendering (`reset_history: true`).
    - Returns `{output_path, res, render_res, scale, samples, mode, backend, jitter_frames, cycles_ms, metalfx_ms, elapsed_ms, metalrt}` (plus optional `shm_path` when `shm_out: true`).
24. **`render.sequence`** (`{"session": "s1", "camera": null, "res": [1280, 960], "frames": 8, "orbit_deg": 45.0, "warmup_samples": 16, "samples": 4, "scale": 0.5, "mode": "denoised"|"auto"|"spatial", "output_dir": "...", "shm_out": false, "color_pipeline": "fast_agx"|"blender_exact", "curve_shape": "RIBBONS"|"THICK"|null}`)
    - Multi-frame temporal camera-orbit rendering pipeline on Apple Silicon: renders frame 0 at `warmup_samples` to prime persistent MetalFX temporal history and subsequent frames at `samples` along the `orbit_deg` sweep with motion vectors, writing frame outputs into `output_dir` (and optional `ALBEDO01` SHM frames when `shm_out: true`).
    - Subject to arbiter Unified Memory admission control (budgeted for internal AOVs + persistent full-res FP16 temporal history).
25. **`render.lookdev`** (`{"session": "s1", "camera": null, "res": [1280, 960], "samples": 8, "angles": [0, 60, 120, 180, 240, 300]|null, "scale": 1.0, "output_path": "..."|null, "output_dir": "..."|null, "shm_out": false, "raytracing": true, "hair_lod": "auto"|"fast"|"off"|null}`)
    - Lightweight EEVEE Next Metal lookdev renderer for rapid single-frame (`output_path`) or multi-angle turntable (`angles` + `output_dir`) inspection with optional screen-space raytracing (`raytracing: true|false`) and cached decimated hair-strand viewport LOD (`hair_lod: "auto"|"fast"|"off"`, keeping custom hair color/UV attributes and widening radius for dense fur > 50k strands).
    - Subject to arbiter Unified Memory admission control with a lightweight EEVEE framebuffer budget (`< render.turbo`).
26. **`scene.memory_audit`** (`{"session": "s1"}`)
    - Returns a structured breakdown of scene datablock memory usage (meshes, packed/unpacked images, curves, materials, and orphan datablocks) to guide optimization and compression decisions.
    - Exempt from hard memory watermark admission so agents can always diagnose memory pressure.
27. **`scene.compress`** (`{"session": "s1", "agent_id": "agent_a", "dedup_meshes": true, "max_tex_res": 2048|null, "purge_orphans": true, "curve_shape": "RIBBONS"|"THICK"|null}`)
    - Active memory-reclamation pass: deduplicates identical mesh datablocks, clamps oversized texture images to `max_tex_res`, optionally sets Cycles `curve_shape`, and purges unreferenced orphan datablocks.
    - **Never blocked by the hard memory watermark** (always admissible as a memory-reclamation control), and guarded by exclusive-session collaborative lease checks so it cannot mutate datablocks locked by another agent.
28. **`solve.differentiable`** (`{"session": "s1", "agent_id": "agent_a", "target_image": "...", "parameters": [...], "max_steps": 24, "res": [160, 120], "mode": "eevee"|"cycles"|"hybrid", "apply": true, "camera": null, "seed": null}`)
    - Differentiable visual inverse rendering solver optimizing continuous scene parameters (`parameters` array specifying `target` object/material/light, kind, and bounds) against `target_image` across `max_steps` at internal resolution `res`.
    - Subject to arbiter Unified Memory admission control (mode-aware budget for `eevee`, `cycles`, or `hybrid`). When `apply` is `true` or omitted, guarded by collaborative object leases across every `"target"` in `parameters`; dry-run evaluations (`"apply": false`) are not lease-blocked.

## Binary Shared-Memory (`shm_out`) Frame Format (`ALBEDO01`)

When `render`, `render_roi`, `render.turbo`, `render.sequence`, or `render.lookdev` is invoked with `"shm_out": true`, bulk pixel buffers are written atomically (write temp file + `rename`) under `/tmp/albedo-shm-<uid>/` (or `ALBEDO_SHM_DIR`) using the fixed **32-byte little-endian `ALBEDO01`** binary frame header followed by contiguous row-major pixel data, enabling zero-copy `mmap` readback in Rust (`albedo_proto::shm::ShmFrame`):

| Byte Offset | Size | Field | Encoding / Validation |
|---:|---:|---|---|
| `0..8` | 8 B | `magic` | Exact ASCII bytes `b"ALBEDO01"` |
| `8..12` | 4 B | `width` | `u32` little-endian (`1..=65536`) |
| `12..16` | 4 B | `height` | `u32` little-endian (`1..=65536`) |
| `16..20` | 4 B | `channels` | `u32` little-endian (`1..=64`, e.g. `4` for RGBA) |
| `20..24` | 4 B | `dtype` | `u32` little-endian: `1` = IEEE-754 `f32` (4 B/elem), `2` = `u8` (1 B/elem) |
| `24..32` | 8 B | `byte_len` | `u64` little-endian; MUST equal `width * height * channels * elem_bytes` |
| `32..32+byte_len` | `byte_len` | `payload` | Contiguous row-major little-endian pixel bytes (32-byte header preserves 4-byte `f32` alignment under page-aligned `mmap`) |

Readers MUST validate `magic`, positive dimension bounds, supported `dtype`, exact `byte_len` match against `width * height * channels * elem_bytes`, and exact total file length `32 + byte_len`.
