# Albedo

Albedo keeps Blender 5.2 workers warm between edits. A Rust daemon routes requests from a CLI, 29 MCP tools or a Unix socket to named scenes. You can check geometry, change lighting, render a crop and export an editable project without launching Blender for each request.

Stock Blender can run the worker. The [native patch queue](patches/blender-5.2/) targets Blender **5.2.6 at `7ff2de0bb2c1`**. Wave 8 (`19079da`, patches `0001`–`0038`) is the comparison build, Wave 9 (`b6fcc90`) extends the queue to 43 patches, and **Wave 10 extends the queue to 47 patches (`0001`–`0047`)** with default-on strict `E0` Metal kernel pruning, `4× RGSS` albedo-demodulated thin-edge reconstruction, reactive dynamic motion, GPU-side correlated residual edits, and opt-in spatiotemporal ReSTIR GI. Use an explicit executable path to choose the build under test. See [the protocol](PROTOCOL.md) for the CLI, MCP and RPC names, [the ledger](LEDGER.md) for historical measurements and [the specification](SPEC.md) for quality targets.

## Render a first scene

Use Rust 1.89 or newer (edition 2024 and `File::lock`), Python 3.11+ for the test scripts and a Blender 5.2 executable with its bundled Python. The optional MetalFX helper requires Apple Silicon, macOS and the Apple build tools. Run these commands at the repository root.

```sh
cargo build --workspace --release --locked
# On Apple Silicon, build the separate MetalFX helper for previews.
./native/albedo-metalfx/build.sh
./native/albedo-metalfx/bin/albedo-metalfx info
```

In one terminal, start the daemon in the foreground. Change the executable path if necessary. A running daemon keeps using its original Blender even if you change the environment in another terminal.

```sh
export ALBEDO_BLENDER="$HOME/Applications/Albedo-Wave9-Blender.app/Contents/MacOS/Blender"
./target/release/albedo serve --blender "$ALBEDO_BLENDER" --worker-dir "$PWD/worker" --max-workers 2
```

In a second terminal, create a small studio from scratch. Use a fresh session name and output directory. Opening an existing session resets it by default.

```sh
A="$PWD/target/release/albedo"
OUT="$(mktemp -d)"
"$A" status
"$A" open --session studio
"$A" edit --session studio --ops '[
  {"op":"set_material_pbr","material":"Paint","base_color":[0.03,0.21,0.44],"roughness":0.25},
  {"op":"create_primitive","mesh":"sphere","name":"Hero","material":"Paint","location":[0,0,1]},
  {"op":"create_primitive","mesh":"plane","name":"Ground","size":20},
  {"op":"set_light","object":"Key","location":[-2,-3,5],"target":[0,0,1],"energy":700,"size":3},
  {"op":"set_camera","object":"Camera","location":[3,-5,3],"target":[0,0,1],"lens":50}
]'
"$A" skeleton --session studio
"$A" verify --session studio --checks grounding,materials --ground-z 0
"$A" render --session studio --res 640x480 --samples 16 --out "$OUT/studio.png"
"$A" export --session studio --format blend --out "$OUT/studio.blend"
printf 'Saved studio files in %s\n' "$OUT"
```

Inspect `passed`, `summary` and `issues` in the verification result. The checks cover only the requested failure modes. A successful RPC can still report a scene defect.

### Try another light or move the subject

Keep the studio session open. Relighting reweights the lights in a cached linear basis. It works when the camera, geometry, materials and light shapes stay fixed. By default the batch returns statistics. Here `--export-frames` saves selected PNGs. Check `saved_files` to see exactly which rigs reached disk.

```sh
"$A" relight --session studio --res 640x480 --samples 16 --count 8 --out-dir "$OUT/rigs" --export-frames
"$A" branch snapshot --session studio --label before-move
"$A" residual --session studio --res 640x480 --base-samples 32 --samples 8 \
  --ops '[{"op":"set_transform","object":"Hero","location":[0.25,0,1]}]' \
  --out "$OUT/moved.png" --compare-ref
"$A" roi --session studio --object Hero --pad 1.4 --samples 16 --out "$OUT/hero.png"
"$A" close --session studio
```

The residual command **applies the edit** and estimates a signed change in linear light. A camera cut calls for a fresh render. Read `strategy`, `wall_ms`, `edit_only_ms` and `ref_wall_ms` together. The extra reference render is a separate cost. The original `.blend` in the output directory still holds the starting scene. Stop the daemon with Ctrl-C when finished.

## Share the machine

- **One scene, several editors.** Open the session once. Other clients should address the same session directly. Use `lease acquire` and `lease release` with a consistent `--agent-id` on edits. A competing lease returns `-32011`. Renew before the TTL expires.
- **Independent projects.** Choose different session and project IDs. For example, run `"$A" open --session shot-b --isolation private --project film-b --blend "$OUT/studio.blend"`. Sessions in the same project can share a process. Process isolation depends on pool capacity. Use trusted files and clients.
- **Memory pressure.** The pool accepts 1–8 workers and defaults to 2. The daemon defaults to a 55% soft watermark for eviction and a 72% hard watermark for rejecting heavy requests. On macOS it measures physical footprints. Run `"$A" status --skip-worker-health` for queue and memory telemetry or `"$A" memory audit --session shot-b` for scene data. Texture resizing and hair previews can discard detail.
- **Long jobs.** Wave 8 can return matching cached reads during a render, split sequences between frames and route a new project to a spare worker when memory permits. An uncached change to the rendering scene can still wait. Measure wall time through the completed edit response.

## Connect an MCP client

The stdio bridge speaks MCP `2024-11-05`. Replace the executable path with the absolute path in this checkout. The example uses the foreground daemon. Add `--auto-start`, `--blender` and the chosen executable path to `args` if you want the bridge to start a missing daemon. Set `--socket` on both processes to use a different socket.

```json
{
  "mcpServers": {
    "albedo": {
      "command": "/path/to/albedo/target/release/albedo",
      "args": ["mcp"]
    }
  }
}
```

List the tools and their input schemas without starting Blender.

```sh
./target/release/albedo mcp <<'JSON'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"quickstart","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
JSON
```

With a daemon running, a client can send this request after initialization.

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"albedo_status","arguments":{"skip_worker_health":true}}}
```

Look for `result.isError` before parsing `result.content[0].text`. The [method table](PROTOCOL.md#cli-mcp-and-rpc-names) includes relighting and residual edits.

## What the M3 measured

These are historical observations on an 8 GB Apple M3 with a 10-core GPU. Stock and Wave 8 share the same upstream Blender commit. Each row identifies its own reference. Thermal state, scene settings and the cost of cached work affect timings.

| Task | Comparison | Wave 10 (M3 8 GB) | What to look for |
|---|---:|---:|---|
| City skyline, 1280×640, 64 samples, raw Cycles (zero flags) | Stock 6.97–7.52 s | **6.80 s** | `123.48 dB` linear PSNR, `1.0000` SSIM, `-0.0` bias; GPU kernel total `11.56 → 7.45 s` |
| High-detail hair macro, 1920×1440, 96 samples, adaptive + OIDN (zero flags) | Stock 66.39 s / W8 98.78 s | **44.99 s** (`1.48×` / `2.20×`) | `44.29 dB` display PSNR, `0.9994` SSIM |
| Thin architectural edges, 1280×640, 4 MetalFX subframes + `4× RGSS` edge guide | Stock native denoised 8.07 s | **1.12 s** (`7.19×`) | Preview mode (`0045`): `26.81 dB` full (`+1.03 dB` vs W8), `25.67 dB` tower crop, `1.066×` sharpness |
| Animated reveal + hard cut sequence, 640×360, reactive MetalFX | External helper `0.4106` reveal RMSE | **278.5 ms** (`3.59 FPS`) | `0.04395` reveal RMSE (`9.3×` lower), `hist_len=2` (`cache_hit=1`), `0/255` cut leak |
| Localized object edit, 1280×720, 128 spp denoised OIDN GPU (`11%` ROI) | Fresh render 18.81–23.14 s | **3.96–4.69 s** (`4.01×–5.85×`) | `1.00×` capture (`18.98 s`, zero capture tax), `44.52–44.55 dB`, `3.0 ms` GPU kernel |
| Indirect diffuse alcove, 512×320, 16 spp vs 256 spp GT (`0047` opt-in) | Stock 16 spp equal-time | **2.97× equal-time** (`4.92×` VarRed) | `+6.92 dB` linear / `+5.53 dB` display, `-0.00028` bias; opt-in for diffuse indirect GI |
| Eight–sixteen concurrent editors sharing scenes | Wave 7 median 161.34 ms | **21.48–42.47 ms p95** | `222,866` verified edits across 15-min trials, `0` lost edits |

Wave 7 also recorded **8/8** independent projects with the same material name, eight colors and eight camera lenses surviving clean export and reopen. Its Jozi relight test took **17.87 s** to build a basis, evaluate 1,024 rigs and save eight PNGs. The **6.49 s** warm run evaluated linear frames and statistics. Neither time measures writing 1,024 files. See [the ledger](LEDGER.md) for conditions, earlier builds and losses.

**Choosing an image path.** Use full-resolution Cycles for a reference. `lookdev` uses EEVEE, `turbo` reconstructs a lower-resolution image and `sequence` can reuse temporal history. Treat all three as previews. PSNR measures error and cannot prove exact bits or unbiased transport. The [perceptual target](SPEC.md) also requires LPIPS, difficult crops and blinded review.

## Wave 9 experiments

[Run the experiments](docs/wave9.md) for sample-boundary pause and cancellation, isolated snapshot rendering, native residual replay, Metal material sorting, indirect guiding, paged city traversal, immutable checkpoints, distributed sample ranges and animated Jozi previews. The guide distinguishes CPU, GPU and file-level tests. It covers the sustained 16-client trace and explains the limits of the image comparison proxy. The locked workspace build produces both `target/release/albedo` and `target/release/albedo-checkpoint`.

## Verify and build

Point `BLENDER_SRC` at an existing clean checkout at `7ff2de0bb2c1`. The patch gate replays the numbered queue in order using a temporary Git index and object directory. Later patches depend on earlier ones.

```sh
export BLENDER_SRC=/path/to/clean/blender
./scripts/check.sh
./scripts/build-patched-blender.sh --dry-run --blender-src "$BLENDER_SRC"
```

The six checks cover Rust formatting, Clippy, Rust tests, Python compilation, the native helper on Apple Silicon and patch application. Run the [opt-in hardware tests](docs/wave9.md) separately. A skipped native check on another platform cannot establish Metal compatibility. For a full build, use a separate **disposable build source** at the pinned revision. The build script detaches HEAD, modifies that source and installs under the build directory. Keep comparison sources and app bundles separate. Allow space for dependencies, compilation and at least 15 GiB of free disk throughout.

```sh
./scripts/build-patched-blender.sh --blender-src /path/to/build-source --build-dir /path/to/build --jobs 2
```

Run the Blender tests one at a time. Use `--python-exit-code 1` so a Python exception fails the command. The [live suites](tests/README.md) require a separate disposable daemon.

```sh
"$ALBEDO_BLENDER" --background --factory-startup --python-exit-code 1 --python tests/test_isolation_wave7.py
"$ALBEDO_BLENDER" --background --factory-startup --python-exit-code 1 --python tests/test_incremental_wave7.py
```

For a hardware comparison, use one GPU job at a time. Alternate Stock, Wave 8 and candidate order. Record cold startup, repeated warm observations, median and spread, peak physical footprint, errors and the exact binary hashes. Match scene, camera, device, seed, sampling, denoising and color settings. Save linear RGB for error analysis and matched crops for visual inspection. Keep any change with uncertain benefit explicitly experimental.

## Source map

| Component | Responsibility |
|---|---|
| [CLI and MCP](crates/albedo-cli/) · [protocol](crates/albedo-proto/) | Commands, schemas, NDJSON and `ALBEDO01` frame mapping |
| [Arbiter](crates/albedo-arbiter/) | Worker routing, leases, fair scheduling, cache and memory admission |
| [Store](crates/albedo-store/) · [sync](crates/albedo-sync/) | Content-addressed history and FastCDC delta transfer |
| [Blender worker](worker/albedo_worker/) | Scene operations, checks, inverse solvers, render paths and export |
| [MetalFX helper](native/albedo-metalfx/) | Reconstruction, color conversion, encoding and lighting calculations |
| [Blender patches](patches/blender-5.2/README.md) | Native Cycles and Metal changes with per-patch controls |

The Rust workspace uses [Apache-2.0](LICENSE). The worker runs inside Blender under GPL-compatible terms. Patches follow the upstream file licenses, including Apache-2.0 in Cycles and GPL-2.0-or-later in Blender.
