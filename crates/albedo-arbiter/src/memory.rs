//! Unified Memory telemetry (`proc_pid_rusage` on macOS) and hard OOM admission guard.

use std::collections::{HashSet, VecDeque};

use albedo_proto::{
    METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_EXPORT, METHOD_RENDER, METHOD_RENDER_LOOKDEV,
    METHOD_RENDER_RELIGHT_BATCH, METHOD_RENDER_RESIDUAL_EDIT, METHOD_RENDER_ROI,
    METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SESSION_OPEN, METHOD_SOLVE_CONSTRAINTS,
    METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, MemoryPressure, MemoryStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ArbiterError;

/// Default soft watermark percentage of total physical RAM (evict/GC trigger).
pub const DEFAULT_SOFT_WATERMARK_PCT: f64 = 55.0;
/// Default hard watermark percentage of total physical RAM (reject heavy jobs).
pub const DEFAULT_HARD_WATERMARK_PCT: f64 = 72.0;

/// Soft and hard Unified Memory watermarks enforced by the arbiter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MemoryPolicy {
    pub soft_watermark_pct: f64,
    pub hard_watermark_pct: f64,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            soft_watermark_pct: DEFAULT_SOFT_WATERMARK_PCT,
            hard_watermark_pct: DEFAULT_HARD_WATERMARK_PCT,
        }
    }
}

impl MemoryPolicy {
    pub fn new(soft_watermark_pct: f64, hard_watermark_pct: f64) -> Result<Self, ArbiterError> {
        let policy = Self {
            soft_watermark_pct,
            hard_watermark_pct,
        };
        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> Result<(), ArbiterError> {
        if !self.soft_watermark_pct.is_finite() || !self.hard_watermark_pct.is_finite() {
            return Err(ArbiterError::InvalidMemoryPolicy(
                "watermarks must be finite numbers".into(),
            ));
        }
        if self.soft_watermark_pct <= 0.0 || self.hard_watermark_pct > 100.0 {
            return Err(ArbiterError::InvalidMemoryPolicy(format!(
                "watermarks must satisfy 0 < soft ({}) <= hard ({}) <= 100",
                self.soft_watermark_pct, self.hard_watermark_pct
            )));
        }
        if self.soft_watermark_pct > self.hard_watermark_pct {
            return Err(ArbiterError::InvalidMemoryPolicy(format!(
                "soft watermark ({}) must not exceed hard watermark ({})",
                self.soft_watermark_pct, self.hard_watermark_pct
            )));
        }
        Ok(())
    }

    pub fn soft_limit_bytes(&self, total_ram_bytes: u64) -> u64 {
        ((total_ram_bytes as f64) * (self.soft_watermark_pct / 100.0)) as u64
    }

    pub fn hard_limit_bytes(&self, total_ram_bytes: u64) -> u64 {
        ((total_ram_bytes as f64) * (self.hard_watermark_pct / 100.0)) as u64
    }
}

/// Admission verdict returned before scheduling a heavy job on the worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdmissionDecision {
    Allow,
    AllowWithEvict {
        current_bytes: u64,
        soft_limit_bytes: u64,
        reason: String,
    },
    Reject {
        current_bytes: u64,
        limit_bytes: u64,
        reason: String,
    },
}

/// Evaluates real physical memory pressure and makes admission decisions.
#[derive(Debug, Clone)]
pub struct MemoryGuard {
    policy: MemoryPolicy,
    system_total_ram_bytes: u64,
}

impl MemoryGuard {
    /// Create a guard backed by real host physical RAM size.
    pub fn new(policy: MemoryPolicy) -> Result<Self, ArbiterError> {
        policy.validate()?;
        Ok(Self {
            policy,
            system_total_ram_bytes: system_total_ram_bytes(),
        })
    }

    /// Create a guard with an explicit total RAM ceiling (useful for tests or cgroup caps).
    pub fn with_total_ram_bytes(
        policy: MemoryPolicy,
        system_total_ram_bytes: u64,
    ) -> Result<Self, ArbiterError> {
        policy.validate()?;
        if system_total_ram_bytes == 0 {
            return Err(ArbiterError::InvalidMemoryPolicy(
                "system_total_ram_bytes must be non-zero".into(),
            ));
        }
        Ok(Self {
            policy,
            system_total_ram_bytes,
        })
    }

    pub fn policy(&self) -> MemoryPolicy {
        self.policy
    }

    pub fn system_total_ram_bytes(&self) -> u64 {
        self.system_total_ram_bytes
    }

    /// Sample live physical footprints for the daemon, optional worker PID,
    /// and any active child helper processes spawned by the worker (e.g. `albedo-metalfx serve`).
    pub fn sample(&self, daemon_pid: u32, worker_pid: Option<u32>) -> MemoryStatus {
        match worker_pid {
            Some(pid) if pid > 0 => self.sample_pool(daemon_pid, &[pid]),
            _ => self.sample_pool(daemon_pid, &[]),
        }
    }

    /// Sample live unified physical footprints across the daemon, ALL active worker PIDs in the
    /// pool, and ALL active descendant helper processes spawned by those workers.
    pub fn sample_pool(&self, daemon_pid: u32, worker_pids: &[u32]) -> MemoryStatus {
        let daemon_bytes = process_phys_footprint_bytes(daemon_pid).unwrap_or(0);
        let mut seen = HashSet::new();
        if daemon_pid > 0 {
            seen.insert(daemon_pid);
        }
        let mut worker_bytes = 0u64;
        let mut helper_bytes = 0u64;
        for &pid in worker_pids {
            if pid == 0 || !seen.insert(pid) {
                continue;
            }
            if let Ok(bytes) = process_phys_footprint_bytes(pid) {
                worker_bytes = worker_bytes.saturating_add(bytes);
            }
            helper_bytes =
                helper_bytes.saturating_add(descendant_phys_footprint_bytes(pid, Some(daemon_pid)));
        }
        self.status_from_bytes_with_helpers(daemon_bytes, worker_bytes, helper_bytes)
    }

    /// Build a [`MemoryStatus`] snapshot from measured daemon and worker byte counts.
    pub fn status_from_bytes(&self, daemon_bytes: u64, worker_bytes: u64) -> MemoryStatus {
        self.status_from_bytes_with_helpers(daemon_bytes, worker_bytes, 0)
    }

    /// Build a [`MemoryStatus`] snapshot including active child helper footprint bytes.
    pub fn status_from_bytes_with_helpers(
        &self,
        daemon_bytes: u64,
        worker_bytes: u64,
        helper_bytes: u64,
    ) -> MemoryStatus {
        let total = daemon_bytes
            .saturating_add(worker_bytes)
            .saturating_add(helper_bytes);
        let soft_limit = self.policy.soft_limit_bytes(self.system_total_ram_bytes);
        let hard_limit = self.policy.hard_limit_bytes(self.system_total_ram_bytes);
        let usage_pct = if self.system_total_ram_bytes > 0 {
            (total as f64 / self.system_total_ram_bytes as f64) * 100.0
        } else {
            0.0
        };
        let pressure = if total >= hard_limit {
            MemoryPressure::HardExceeded
        } else if total >= soft_limit {
            MemoryPressure::SoftExceeded
        } else {
            MemoryPressure::Normal
        };

        MemoryStatus {
            daemon_phys_footprint_bytes: daemon_bytes,
            worker_phys_footprint_bytes: worker_bytes,
            helper_phys_footprint_bytes: helper_bytes,
            total_phys_footprint_bytes: total,
            system_total_ram_bytes: self.system_total_ram_bytes,
            usage_pct,
            soft_watermark_pct: self.policy.soft_watermark_pct,
            hard_watermark_pct: self.policy.hard_watermark_pct,
            soft_limit_bytes: soft_limit,
            hard_limit_bytes: hard_limit,
            pressure,
        }
    }

    /// Check whether a job requiring `estimated_extra_bytes` can be admitted given live footprints.
    pub fn check_admission_for_pids(
        &self,
        daemon_pid: u32,
        worker_pid: Option<u32>,
        estimated_extra_bytes: u64,
    ) -> AdmissionDecision {
        let status = self.sample(daemon_pid, worker_pid);
        self.check_admission(status.total_phys_footprint_bytes, estimated_extra_bytes)
    }

    /// Check admission across the daemon plus ALL active workers and helpers in the pool.
    pub fn check_admission_for_pool(
        &self,
        daemon_pid: u32,
        worker_pids: &[u32],
        estimated_extra_bytes: u64,
    ) -> (MemoryStatus, AdmissionDecision) {
        let status = self.sample_pool(daemon_pid, worker_pids);
        let decision =
            self.check_admission(status.total_phys_footprint_bytes, estimated_extra_bytes);
        (status, decision)
    }

    /// Check admission against `current_total_bytes` plus `estimated_extra_bytes`.
    pub fn check_admission(
        &self,
        current_total_bytes: u64,
        estimated_extra_bytes: u64,
    ) -> AdmissionDecision {
        let soft_limit = self.policy.soft_limit_bytes(self.system_total_ram_bytes);
        let hard_limit = self.policy.hard_limit_bytes(self.system_total_ram_bytes);
        let projected = current_total_bytes.saturating_add(estimated_extra_bytes);

        if current_total_bytes >= hard_limit || projected >= hard_limit {
            return AdmissionDecision::Reject {
                current_bytes: current_total_bytes,
                limit_bytes: hard_limit,
                reason: format!(
                    "projected memory footprint ({} MiB = {} MiB current + {} MiB est.) exceeds hard limit ({} MiB, {:.1}% of {} MiB RAM)",
                    bytes_to_mib(projected),
                    bytes_to_mib(current_total_bytes),
                    bytes_to_mib(estimated_extra_bytes),
                    bytes_to_mib(hard_limit),
                    self.policy.hard_watermark_pct,
                    bytes_to_mib(self.system_total_ram_bytes),
                ),
            };
        }

        if current_total_bytes >= soft_limit || projected >= soft_limit {
            return AdmissionDecision::AllowWithEvict {
                current_bytes: current_total_bytes,
                soft_limit_bytes: soft_limit,
                reason: format!(
                    "projected memory footprint ({} MiB) crossed soft watermark ({} MiB, {:.1}% of {} MiB RAM); triggering cache eviction",
                    bytes_to_mib(projected),
                    bytes_to_mib(soft_limit),
                    self.policy.soft_watermark_pct,
                    bytes_to_mib(self.system_total_ram_bytes),
                ),
            };
        }

        AdmissionDecision::Allow
    }
}

/// Return whether a method allocates substantial GPU/scene memory and must pass admission control.
///
/// Note: `scene.memory_audit` and `scene.compress` are intentionally excluded so memory diagnostics
/// and reclamation can always run even above the hard watermark.
pub fn is_heavy_method(method: &str) -> bool {
    matches!(
        method,
        METHOD_RENDER
            | METHOD_RENDER_ROI
            | METHOD_RENDER_TURBO
            | METHOD_RENDER_SEQUENCE
            | METHOD_RENDER_LOOKDEV
            | METHOD_RENDER_RELIGHT_BATCH
            | METHOD_RENDER_RESIDUAL_EDIT
            | METHOD_SOLVE_LIGHTING
            | METHOD_SOLVE_CONSTRAINTS
            | METHOD_SOLVE_DIFFERENTIABLE
            | METHOD_AGENT_OPTIMIZE_UNTIL
            | METHOD_SESSION_OPEN
            | METHOD_EXPORT
    )
}

/// Estimate incremental Apple Silicon unified-memory high-water mark bytes for a heavy RPC request.
///
/// Models real Cycles wavefront path-state pools, multi-channel float film & guide buffers,
/// MetalFX explicit + internal temporal history textures (`42 B/in_px + 8 B/out_px` explicit,
/// e.g. `~48.78 MiB` at half-res 2K and `~131.84 MiB` at native 2K), helper staging, EEVEE
/// offscreen rings + hair proxy headroom, A/B/C lighting basis sets, and bounded PRB chunks.
pub fn estimate_request_extra_bytes(method: &str, params: &Value) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const CYCLES_PATH_STATE_POOL_CAP: u64 = 192 * MIB;
    let res_pixels = extract_resolution_pixels(params);

    match method {
        METHOD_RENDER => {
            let out_pixels = res_pixels.unwrap_or(960 * 720);
            let engine = params
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or("CYCLES");
            if engine.eq_ignore_ascii_case("BLENDER_EEVEE") || engine.eq_ignore_ascii_case("EEVEE")
            {
                return out_pixels.saturating_mul(32).max(24 * MIB);
            }

            let inprocess_mfx = params.get("inprocess_metalfx").and_then(Value::as_bool);
            let upscale = params
                .get("upscale_factor")
                .and_then(Value::as_f64)
                .filter(|u| u.is_finite() && *u >= 1.0)
                .map(|u| u.clamp(1.0, 2.0));

            if inprocess_mfx != Some(false)
                && (inprocess_mfx == Some(true) || upscale.is_some_and(|u| u > 1.001))
            {
                let u = upscale.unwrap_or(1.0);
                let in_pixels = ((out_pixels as f64) / (u * u)).ceil() as u64;
                // Cycles allocates `render_buffer` at full output resolution (`out_w x out_h`)
                // even when native `0024` MetalFX traces rays at `1/u` (`0.5x`) resolution.
                let cycles_film = out_pixels.saturating_mul(68);
                let path_state = in_pixels.saturating_mul(64).min(CYCLES_PATH_STATE_POOL_CAP);
                // MetalFX denoised explicit textures: color(8) + diff_alb(8) + spec_alb(8) +
                // normal(8) + depth(4) + motion(4) + roughness(2) = 42 B/in_px, plus RGBA16F output (8 B/out_px).
                let mfx_explicit = in_pixels
                    .saturating_mul(42)
                    .saturating_add(out_pixels.saturating_mul(8));
                let mfx_internal = out_pixels.saturating_mul(16);
                return cycles_film
                    .saturating_add(path_state)
                    .saturating_add(mfx_explicit)
                    .saturating_add(mfx_internal)
                    .max(32 * MIB);
            }

            // Native full-res Cycles: 16 float channels film/guides (64 B/px) + resolution-scaled
            // wavefront path-state pool (capped at 192 MiB) + OIDN guide/scratch buffers (48 B/px).
            let film_and_guides = out_pixels.saturating_mul(64);
            let path_state = out_pixels
                .saturating_mul(64)
                .min(CYCLES_PATH_STATE_POOL_CAP);
            let oidn_working = out_pixels.saturating_mul(48);
            film_and_guides
                .saturating_add(path_state)
                .saturating_add(oidn_working)
                .max(32 * MIB)
        }
        METHOD_RENDER_ROI => {
            let pixels = res_pixels.unwrap_or(1024 * 768);
            let film = pixels.saturating_mul(48);
            let path_state = pixels.saturating_mul(32).min(96 * MIB);
            film.saturating_add(path_state).max(24 * MIB)
        }
        METHOD_RENDER_TURBO => {
            let out_pixels = res_pixels.unwrap_or(1280 * 960);
            estimate_turbo_peak_bytes(out_pixels, params, CYCLES_PATH_STATE_POOL_CAP, MIB)
        }
        METHOD_RENDER_SEQUENCE => {
            let out_pixels = res_pixels.unwrap_or(1280 * 960);
            let base_turbo =
                estimate_turbo_peak_bytes(out_pixels, params, CYCLES_PATH_STATE_POOL_CAP, MIB);
            let frames = params
                .get("frames")
                .or_else(|| params.get("frame_count"))
                .and_then(Value::as_u64)
                .unwrap_or(8)
                .clamp(1, 64);
            // Persistent MetalFX temporal ping-pong history + previous-frame analytical motion buffers.
            let temporal_history = out_pixels.saturating_mul(24);
            let frame_queue_bytes = frames.min(16).saturating_mul(512 * 1024);
            base_turbo
                .saturating_add(temporal_history)
                .saturating_add(frame_queue_bytes)
                .max(48 * MIB)
        }
        METHOD_RENDER_LOOKDEV => {
            // EEVEE Next Metal offscreen framebuffer + 2-3 slot RGBA8/FP32 readback ring + hair proxy headroom.
            let out_pixels = res_pixels.unwrap_or(1280 * 960);
            let scale = params
                .get("scale")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0)
                .clamp(0.25, 1.0);
            let eff_pixels = ((out_pixels as f64) * scale * scale).ceil() as u64;
            let raytracing = params
                .get("raytracing")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let multi_angle = params
                .get("angles")
                .and_then(Value::as_array)
                .map(|a| a.len() > 1)
                .unwrap_or(false);
            let shm_out = params
                .get("shm_out")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let hair_lod_off = params
                .get("hair_lod")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("off"));

            let uses_float = scale < 0.999;
            let host_slot_bpx: u64 = if uses_float { 16 } else { 4 };
            let readback_ring_slots: u64 = if multi_angle { 3 } else { 2 };
            let fb_bpx: u64 = if raytracing { 20 } else { 12 };
            let proxy_headroom: u64 = if hair_lod_off { 24 * MIB } else { 12 * MIB };
            let shm_extra: u64 = if shm_out {
                out_pixels.saturating_mul(host_slot_bpx)
            } else {
                0
            };
            let min_bytes = if raytracing { 24 * MIB } else { 16 * MIB };
            eff_pixels
                .saturating_mul(
                    fb_bpx.saturating_add(host_slot_bpx.saturating_mul(readback_ring_slots)),
                )
                .saturating_add(proxy_headroom)
                .saturating_add(shm_extra)
                .max(min_bytes)
        }
        METHOD_SOLVE_DIFFERENTIABLE => {
            // Visual inverse rendering: target + rendered/gradient buffers, plus bounded PRB chunk when active.
            const DEFAULT_PRB_MAX_MEM_MB: u64 = 128;
            let pixels = res_pixels.unwrap_or(160 * 120);
            let mode = params
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("eevee");
            let backend = params
                .get("backend")
                .and_then(Value::as_str)
                .unwrap_or("auto");
            let prb_max_mem_mb = params.get("prb_max_mem_mb").and_then(|v| {
                v.as_u64().or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite() && *f > 0.0)
                        .map(|f| f.round() as u64)
                })
            });

            // Match `diff_solver.py`: `backend="prb"`, `mode="prb"`, and `backend="auto"` on
            // Cycles activate bounded PRB with default `CYCLES_ALBEDO_PRB_MAX_MEM_MB=128` even
            // when `prb_max_mem_mb` is omitted.
            let uses_prb = backend.eq_ignore_ascii_case("prb")
                || mode.eq_ignore_ascii_case("prb")
                || (backend.eq_ignore_ascii_case("auto")
                    && (mode.eq_ignore_ascii_case("cycles")
                        || (prb_max_mem_mb.is_some() && !mode.eq_ignore_ascii_case("eevee"))));

            if uses_prb {
                // Bounded PRB replay chunk (prevents 3.96-11.87 GiB unbounded 2K64 totals blowup)
                // plus target image, scratch film, and Cycles gradient arrays.
                let prb_cap_bytes = prb_max_mem_mb
                    .unwrap_or(DEFAULT_PRB_MAX_MEM_MB)
                    .clamp(16, 2048)
                    .saturating_mul(MIB);
                let uncap_prb_need = pixels.saturating_mul(1536).max(32 * MIB);
                let prb_chunk = uncap_prb_need.min(prb_cap_bytes);
                let target_and_film = pixels.saturating_mul(64).max(16 * MIB);
                return prb_chunk.saturating_add(target_and_film);
            }

            if mode.eq_ignore_ascii_case("eevee") {
                pixels.saturating_mul(32).max(16 * MIB)
            } else {
                pixels.saturating_mul(96).max(48 * MIB)
            }
        }
        METHOD_SOLVE_LIGHTING => {
            // Independent A/B/C 3-way basis passes across active lights + fixed ambient group,
            // plus Gram matrix & staging headroom.
            let pixels = res_pixels.unwrap_or(512 * 384);
            let light_count = params
                .get("lights")
                .and_then(Value::as_array)
                .map(|arr| arr.len().max(1) as u64)
                .unwrap_or(6);
            let basis_groups = light_count.saturating_add(1);
            pixels
                .saturating_mul(16)
                .saturating_mul(basis_groups)
                .saturating_mul(3)
                .saturating_add(16 * MIB)
                .max(64 * MIB)
        }
        METHOD_RENDER_RELIGHT_BATCH => {
            // Forward linear relighting batch:
            // - Light-group basis matrix `(K, H*W*3)` f32 (`pixels * 12 * lights`)
            // - Fixed ambient/emission pass `(H*W*3)` f32 (`pixels * 12`)
            // - Optional contiguous RGB channel split (`vary_color: true`) doubling basis bytes
            // - Recombination chunk buffer + stats scratch (`max_working_mb` in [16, 256] MiB,
            //   default 128 MiB, or at least one full f32 RGB output frame + stats scratch)
            // Intentionally uncapped on the high end so giant `res * lights` batches exceed the
            // 72% hard watermark on 8 GB Macs instead of sneaking under a low 320 MiB cap.
            let pixels = res_pixels.unwrap_or(1280 * 960);
            let light_count = params
                .get("lights")
                .and_then(Value::as_array)
                .map(|arr| arr.len().max(1) as u64)
                .unwrap_or(16);
            let vary_color = params
                .get("vary_color")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let working_budget_mb = params
                .get("max_working_mb")
                .and_then(|v| {
                    v.as_u64().or_else(|| {
                        v.as_f64()
                            .filter(|f| f.is_finite() && *f > 0.0)
                            .map(|f| f.round() as u64)
                    })
                })
                .unwrap_or(128)
                .clamp(16, 256);
            let rig_count = params
                .get("weights")
                .and_then(Value::as_array)
                .map(|arr| arr.len().max(1) as u64)
                .or_else(|| {
                    params
                        .get("count")
                        .and_then(Value::as_u64)
                        .map(|c| c.max(1))
                })
                .unwrap_or(8);

            let frame_bytes = pixels.saturating_mul(12);
            let basis_bytes = frame_bytes.saturating_mul(light_count);
            let fixed_emission_bytes = frame_bytes;
            let channel_split_bytes = if vary_color { basis_bytes } else { 0 };
            let stats_scratch_bytes = pixels.saturating_mul(8);
            let chunk_frames = rig_count.min(4);
            let chunk_buffer_bytes = frame_bytes.saturating_add(stats_scratch_bytes).max(
                working_budget_mb.saturating_mul(MIB).min(
                    frame_bytes
                        .saturating_mul(chunk_frames)
                        .saturating_add(16 * MIB),
                ),
            );

            basis_bytes
                .saturating_add(fixed_emission_bytes)
                .saturating_add(channel_split_bytes)
                .saturating_add(chunk_buffer_bytes)
                .max(32 * MIB)
        }
        METHOD_RENDER_RESIDUAL_EDIT => {
            // Correlated residual path integral: base buffer + residual edit buffer + scratch film.
            let pixels = res_pixels.unwrap_or(1280 * 960);
            pixels
                .saturating_mul(96)
                .saturating_add(16 * MIB)
                .clamp(32 * MIB, 384 * MIB)
        }
        METHOD_SOLVE_CONSTRAINTS => 16 * MIB,
        METHOD_AGENT_OPTIMIZE_UNTIL => 32 * MIB,
        METHOD_SESSION_OPEN => {
            for key in ["blend_path", "blend", "file", "path", "filepath"] {
                if let Some(path) = params.get(key).and_then(Value::as_str)
                    && let Ok(meta) = std::fs::metadata(path)
                {
                    return meta.len().saturating_mul(2).clamp(16 * MIB, 512 * MIB);
                }
            }
            16 * MIB
        }
        METHOD_EXPORT => 32 * MIB,
        _ => 0,
    }
}

fn estimate_turbo_peak_bytes(
    out_pixels: u64,
    params: &Value,
    path_state_pool_cap: u64,
    mib: u64,
) -> u64 {
    let mode = params.get("mode").and_then(Value::as_str).unwrap_or("auto");
    let is_spatial = mode.eq_ignore_ascii_case("spatial");
    let backend = params
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    let inprocess_opt = params.get("inprocess_metalfx").and_then(Value::as_bool);
    let inprocess_mfx = inprocess_opt.unwrap_or_else(|| {
        backend.eq_ignore_ascii_case("inprocess_metalfx")
            || backend.eq_ignore_ascii_case("inprocess")
    });
    let upscale_param = params
        .get("upscale_factor")
        .and_then(Value::as_f64)
        .filter(|u| u.is_finite() && *u >= 1.0)
        .map(|u| u.clamp(1.0, 2.0));
    let uses_native_mfx =
        inprocess_mfx || (inprocess_opt != Some(false) && upscale_param.is_some());

    let scale = if let Some(u) = upscale_param {
        (1.0 / u).clamp(0.5, 1.0)
    } else {
        let min_scale = if uses_native_mfx { 0.5 } else { 0.25 };
        params
            .get("scale")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(0.5)
            .clamp(min_scale, 1.0)
    };
    let in_pixels = ((out_pixels as f64) * scale * scale).ceil() as u64;
    let shm_direct = params
        .get("shm_direct")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // 1) Cycles internal film + G-buffer passes (68 B/px for 6 denoised guides; 36 B/px spatial).
    //    Native `0024` MetalFX allocates Cycles `render_buffer` at full output resolution
    //    (`out_w x out_h`) even when tracing rays at `1/upscale_factor` (`0.5x`), whereas the
    //    external helper configures Cycles to render at `in_w x in_h`.
    let cycles_film_pixels = if uses_native_mfx {
        out_pixels
    } else {
        in_pixels
    };
    let cycles_film = cycles_film_pixels.saturating_mul(if is_spatial { 36 } else { 68 });
    // 2) Resolution-scaled Cycles MetalRT wavefront path-state pool.
    let path_state = in_pixels.saturating_mul(64).min(path_state_pool_cap);
    // 3) MetalFX explicit input/output textures + internal history/driver working textures.
    let (mfx_explicit, mfx_internal) = if is_spatial {
        let explicit = in_pixels
            .saturating_mul(40) // FP16 input + OIDN input scratch
            .saturating_add(out_pixels.saturating_mul(8));
        (explicit, out_pixels.saturating_mul(8))
    } else {
        // Exact MetalFX denoised explicit layout: 42 B/in_px + 8 B/out_px
        // (~48.78 MiB at half-res 2K, ~131.84 MiB at native 2K).
        let explicit = in_pixels
            .saturating_mul(42)
            .saturating_add(out_pixels.saturating_mul(8));
        (explicit, out_pixels.saturating_mul(16))
    };
    // 4) External `albedo-metalfx` helper SHM/NumPy staging (eliminated when `inprocess_metalfx=true`).
    let helper_staging = if uses_native_mfx {
        0
    } else {
        let in_stage_bpx: u64 = match (is_spatial, shm_direct) {
            (true, true) => 8,
            (true, false) => 16,
            (false, true) => 16,
            (false, false) => 32,
        };
        out_pixels
            .saturating_mul(16)
            .saturating_add(in_pixels.saturating_mul(in_stage_bpx))
    };

    // 5) Selective native-resolution border refinement pass headroom
    //    (`out_pixels * refine_fraction * 32 B`), bounded by a clean tile-scratch cap.
    let refine_fraction = params
        .get("refine_fraction")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite() && *f > 0.0)
        .map(|f| f.clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let refine_headroom_cap = 128 * mib;
    let refine_headroom = if refine_fraction > 0.0 {
        let raw_f64 = (out_pixels as f64) * refine_fraction * 32.0;
        if !raw_f64.is_finite() || raw_f64 >= refine_headroom_cap as f64 {
            refine_headroom_cap
        } else {
            raw_f64.ceil() as u64
        }
    } else {
        0
    };

    cycles_film
        .saturating_add(path_state)
        .saturating_add(mfx_explicit)
        .saturating_add(mfx_internal)
        .saturating_add(helper_staging)
        .saturating_add(refine_headroom)
        .max(32 * mib)
}

fn extract_resolution_pixels(params: &Value) -> Option<u64> {
    let arr = params.get("res")?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let w = arr[0].as_u64()?;
    let h = arr[1].as_u64()?;
    Some(w.saturating_mul(h))
}

fn bytes_to_mib(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

/// Query total physical RAM installed on the host in bytes.
#[cfg(target_os = "macos")]
pub fn system_total_ram_bytes() -> u64 {
    let mut mib = [libc::CTL_HW, libc::HW_MEMSIZE];
    let mut memsize: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `mib` has length 2, `memsize` points to valid `u64` storage of size `len`.
    let rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            mib.len() as libc::c_uint,
            (&raw mut memsize).cast::<libc::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && memsize > 0 {
        memsize
    } else {
        8 * 1024 * 1024 * 1024
    }
}

/// Query total physical RAM installed on Linux via `/proc/meminfo`.
#[cfg(target_os = "linux")]
pub fn system_total_ram_bytes() -> u64 {
    if let Ok(contents) = std::fs::read_to_string("/proc/meminfo") {
        for line in contents.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    8 * 1024 * 1024 * 1024
}

/// Fallback total physical RAM estimate on unsupported platforms.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn system_total_ram_bytes() -> u64 {
    8 * 1024 * 1024 * 1024
}

/// Query real physical memory footprint (`ri_phys_footprint`) for `pid` on macOS.
#[cfg(target_os = "macos")]
pub fn process_phys_footprint_bytes(pid: u32) -> Result<u64, ArbiterError> {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is valid zero-initialized `rusage_info_v4` matching `RUSAGE_INFO_V4`.
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V4,
            (&raw mut info).cast::<libc::rusage_info_t>(),
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        return Err(ArbiterError::MemoryTelemetry {
            pid,
            message: format!("proc_pid_rusage failed (rc={rc}): {err}"),
        });
    }
    Ok(info.ri_phys_footprint)
}

/// Query resident set size (`VmRSS`) for `pid` on Linux.
#[cfg(target_os = "linux")]
pub fn process_phys_footprint_bytes(pid: u32) -> Result<u64, ArbiterError> {
    let path = format!("/proc/{pid}/status");
    let contents = std::fs::read_to_string(&path).map_err(|err| ArbiterError::MemoryTelemetry {
        pid,
        message: err.to_string(),
    })?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            return Ok(kb.saturating_mul(1024));
        }
    }
    Err(ArbiterError::MemoryTelemetry {
        pid,
        message: "VmRSS field not found".into(),
    })
}

/// Fallback footprint query on other platforms.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn process_phys_footprint_bytes(_pid: u32) -> Result<u64, ArbiterError> {
    Ok(0)
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn proc_listchildpids(
        ppid: libc::pid_t,
        buffer: *mut libc::c_void,
        buffersize: libc::c_int,
    ) -> libc::c_int;
}

/// List immediate child process IDs of `ppid` on macOS via `libproc::proc_listchildpids`.
#[cfg(target_os = "macos")]
pub fn child_pids(ppid: u32) -> Vec<u32> {
    if ppid == 0 {
        return Vec::new();
    }
    let mut cap = 64usize;
    for _ in 0..4 {
        let mut buf: Vec<libc::pid_t> = vec![0; cap];
        let byte_len = (buf.len() * std::mem::size_of::<libc::pid_t>()) as libc::c_int;
        // SAFETY: `buf` is valid writable storage of `byte_len` bytes; `proc_listchildpids`
        // writes up to `cap` `pid_t` entries and returns the number of PIDs written.
        let count = unsafe {
            proc_listchildpids(
                ppid as libc::pid_t,
                buf.as_mut_ptr().cast::<libc::c_void>(),
                byte_len,
            )
        };
        if count <= 0 {
            return Vec::new();
        }
        let n = count as usize;
        if n < buf.len() || cap >= 2048 {
            return buf
                .into_iter()
                .take(n.min(cap))
                .filter(|&p| p > 0)
                .map(|p| p as u32)
                .collect();
        }
        cap = (cap * 2).min(2048);
    }
    Vec::new()
}

/// List immediate child process IDs of `ppid` on Linux via `/proc/<ppid>/task/*/children`.
#[cfg(target_os = "linux")]
pub fn child_pids(ppid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let task_dir = format!("/proc/{ppid}/task");
    let Ok(entries) = std::fs::read_dir(&task_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let children_path = entry.path().join("children");
        if let Ok(contents) = std::fs::read_to_string(children_path) {
            for tok in contents.split_whitespace() {
                if let Ok(pid) = tok.parse::<u32>()
                    && pid > 0
                {
                    out.push(pid);
                }
            }
        }
    }
    out
}

/// Fallback child PID enumeration on unsupported platforms.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn child_pids(_ppid: u32) -> Vec<u32> {
    Vec::new()
}

/// Sum physical memory footprints of all active descendant helper processes of `root_pid`
/// (e.g. persistent `albedo-metalfx serve` or `astcenc` subprocesses), bounded in depth and count.
pub fn descendant_phys_footprint_bytes(root_pid: u32, exclude_pid: Option<u32>) -> u64 {
    if root_pid == 0 {
        return 0;
    }
    const MAX_DEPTH: usize = 4;
    const MAX_PROCESSES: usize = 64;

    let mut visited = HashSet::new();
    visited.insert(root_pid);
    if let Some(ex) = exclude_pid {
        visited.insert(ex);
    }

    let mut queue = VecDeque::new();
    queue.push_back((root_pid, 0usize));

    let mut total_bytes = 0u64;
    let mut counted = 0usize;

    while let Some((pid, depth)) = queue.pop_front() {
        if depth >= MAX_DEPTH || counted >= MAX_PROCESSES {
            continue;
        }
        for child in child_pids(pid) {
            if !visited.insert(child) {
                continue;
            }
            if let Ok(bytes) = process_phys_footprint_bytes(child) {
                total_bytes = total_bytes.saturating_add(bytes);
            }
            counted += 1;
            if counted >= MAX_PROCESSES {
                break;
            }
            queue.push_back((child, depth + 1));
        }
    }

    total_bytes
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const EIGHT_GIB: u64 = 8 * 1024 * 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn real_host_telemetry_reports_positive_ram_and_self_footprint() {
        let total_ram = system_total_ram_bytes();
        assert!(
            total_ram >= GIB,
            "expected >= 1 GiB physical RAM, got {total_ram}"
        );

        let self_footprint =
            process_phys_footprint_bytes(std::process::id()).expect("query self phys_footprint");
        assert!(
            self_footprint > 0,
            "expected positive physical footprint, got {self_footprint}"
        );
    }

    #[test]
    fn policy_validation_rejects_invalid_bounds() {
        assert!(MemoryPolicy::new(0.0, 72.0).is_err());
        assert!(MemoryPolicy::new(80.0, 72.0).is_err());
        assert!(MemoryPolicy::new(55.0, 105.0).is_err());
        assert!(MemoryPolicy::new(55.0, 72.0).is_ok());
    }

    #[test]
    fn admission_transitions_across_normal_soft_and_hard_watermarks() {
        let guard = MemoryGuard::with_total_ram_bytes(MemoryPolicy::default(), EIGHT_GIB)
            .expect("valid guard");

        // 2 GiB current + 64 MiB extra -> well below 55% (4.4 GiB).
        assert_eq!(
            guard.check_admission(2 * GIB, 64 * 1024 * 1024),
            AdmissionDecision::Allow
        );

        // 4.5 GiB current + 64 MiB extra -> crosses 55% soft (4.4 GiB) but under 72% hard (5.76 GiB).
        let soft = guard.check_admission(4_500 * 1024 * 1024, 64 * 1024 * 1024);
        assert!(matches!(soft, AdmissionDecision::AllowWithEvict { .. }));

        // 5.75 GiB current + 128 MiB extra -> crosses 72% hard watermark.
        let hard = guard.check_admission(5_888 * 1024 * 1024, 128 * 1024 * 1024);
        assert!(matches!(hard, AdmissionDecision::Reject { .. }));
    }

    #[test]
    fn request_extra_bytes_estimates_heavy_methods() {
        assert!(is_heavy_method(METHOD_RENDER));
        assert!(is_heavy_method(METHOD_SOLVE_LIGHTING));
        assert!(!is_heavy_method("ping"));
        assert!(!is_heavy_method("session.close"));

        let render_est = estimate_request_extra_bytes(METHOD_RENDER, &json!({"res": [1920, 1080]}));
        assert!(render_est >= 90 * 1024 * 1024);

        let light_est = estimate_request_extra_bytes(
            METHOD_SOLVE_LIGHTING,
            &json!({"res": [512, 384], "lights": ["A", "B", "C", "D", "E"]}),
        );
        assert!(light_est >= 64 * 1024 * 1024);

        assert!(is_heavy_method(METHOD_RENDER_TURBO));
        let turbo_1080 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": [1920, 1080], "scale": 0.5, "mode": "denoised"}),
        );
        let turbo_1080_spatial = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": [1920, 1080], "scale": 0.5, "mode": "spatial"}),
        );
        assert!(turbo_1080 > 20 * 1024 * 1024);
        assert!(
            turbo_1080 < render_est,
            "half-res turbo ({turbo_1080}) should budget less than full-res render ({render_est})"
        );
        assert!(
            turbo_1080_spatial < turbo_1080,
            "spatial mode ({turbo_1080_spatial}) should budget less than denoised ({turbo_1080})"
        );

        let full_1280 = estimate_request_extra_bytes(METHOD_RENDER, &json!({"res": [1280, 960]}));
        let turbo_1280 =
            estimate_request_extra_bytes(METHOD_RENDER_TURBO, &json!({"res": [1280, 960]}));
        assert!(turbo_1280 < full_1280);
    }

    #[test]
    fn milestone4_memory_budgets_and_reclamation_exemptions() {
        use albedo_proto::{METHOD_SCENE_COMPRESS, METHOD_SCENE_MEMORY_AUDIT};

        // Heavy M4 roofline methods must be gated by memory admission.
        assert!(is_heavy_method(METHOD_RENDER_SEQUENCE));
        assert!(is_heavy_method(METHOD_RENDER_LOOKDEV));
        assert!(is_heavy_method(METHOD_SOLVE_DIFFERENTIABLE));

        // Memory audit and compression must NEVER be blocked by the hard watermark.
        assert!(!is_heavy_method(METHOD_SCENE_MEMORY_AUDIT));
        assert!(!is_heavy_method(METHOD_SCENE_COMPRESS));
        assert_eq!(
            estimate_request_extra_bytes(METHOD_SCENE_MEMORY_AUDIT, &json!({"session": "s1"})),
            0
        );
        assert_eq!(
            estimate_request_extra_bytes(
                METHOD_SCENE_COMPRESS,
                &json!({"session": "s1", "max_tex_res": 2048})
            ),
            0
        );

        // Verify Apple Silicon buffer ordering: lookdev < turbo < sequence <= full render.
        for res in [[1280, 960], [1920, 1080]] {
            let lookdev_no_rt = estimate_request_extra_bytes(
                METHOD_RENDER_LOOKDEV,
                &json!({"res": res, "raytracing": false}),
            );
            let lookdev_rt = estimate_request_extra_bytes(
                METHOD_RENDER_LOOKDEV,
                &json!({"res": res, "raytracing": true}),
            );
            let turbo = estimate_request_extra_bytes(
                METHOD_RENDER_TURBO,
                &json!({"res": res, "scale": 0.5, "mode": "denoised"}),
            );
            let sequence = estimate_request_extra_bytes(
                METHOD_RENDER_SEQUENCE,
                &json!({"res": res, "scale": 0.5, "mode": "denoised", "frames": 8}),
            );
            let full_render = estimate_request_extra_bytes(METHOD_RENDER, &json!({"res": res}));

            assert!(lookdev_no_rt < lookdev_rt);
            assert!(
                lookdev_rt < turbo,
                "lookdev ({lookdev_rt}) should budget less than turbo ({turbo}) at {res:?}"
            );
            assert!(
                turbo < sequence,
                "turbo ({turbo}) should budget less than temporal sequence ({sequence}) at {res:?}"
            );
            assert!(
                sequence <= full_render,
                "sequence ({sequence}) should stay within full render budget ({full_render}) at {res:?}"
            );
        }

        // Differentiable solver budgets scale with backend mode and resolution.
        let diff_eevee = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [160, 120], "mode": "eevee"}),
        );
        let diff_cycles = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [160, 120], "mode": "cycles"}),
        );
        let diff_hybrid = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [160, 120], "mode": "hybrid"}),
        );
        assert!(diff_eevee >= 16 * 1024 * 1024);
        assert!(diff_eevee < diff_cycles);
        assert_eq!(diff_cycles, diff_hybrid);
    }

    #[test]
    fn realistic_2k_apple_silicon_peak_reservations() {
        const MIB: u64 = 1024 * 1024;
        let res_2k = [1920, 1440];

        // 1) Half-res 2K Turbo must reflect Cycles G-buffers + path states + MetalFX textures
        //    + helper staging (much higher than the old naive ~68.55 MiB estimate).
        let turbo_2k_half_ext = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised"}),
        );
        let turbo_2k_half_inproc = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "inprocess_metalfx": true}),
        );
        let turbo_2k_native_inproc = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 1.0, "mode": "denoised", "inprocess_metalfx": true}),
        );
        let turbo_2k_upscale2 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "upscale_factor": 2.0, "mode": "denoised", "inprocess_metalfx": true}),
        );
        assert!(
            turbo_2k_half_ext >= 200 * MIB,
            "half-res 2K external turbo peak ({} MiB) should account for Cycles path states + MetalFX + staging",
            turbo_2k_half_ext / MIB
        );
        let turbo_2k_native_ext = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 1.0, "mode": "denoised"}),
        );
        assert!(
            turbo_2k_half_inproc >= 300 * MIB,
            "half-res 2K in-process MetalFX ({} MiB) must reserve full output-res Cycles render_buffer",
            turbo_2k_half_inproc / MIB
        );
        assert_eq!(turbo_2k_half_inproc, turbo_2k_upscale2);
        assert!(
            turbo_2k_native_inproc >= 480 * MIB && turbo_2k_native_inproc < turbo_2k_native_ext,
            "native 1:1 2K MetalFX peak ({} MiB) must reflect full film + path states + 131.84 MiB MetalFX while eliminating staging ({} MiB)",
            turbo_2k_native_inproc / MIB,
            turbo_2k_native_ext / MIB
        );

        // 2) Native 2K render with in-process MetalFX 2x upscale budgets less than native full Cycles.
        let render_2k_native = estimate_request_extra_bytes(METHOD_RENDER, &json!({"res": res_2k}));
        let render_2k_mfx2x = estimate_request_extra_bytes(
            METHOD_RENDER,
            &json!({"res": res_2k, "inprocess_metalfx": true, "upscale_factor": 2.0}),
        );
        assert!(render_2k_native >= 400 * MIB);
        assert!(render_2k_mfx2x >= 300 * MIB && render_2k_mfx2x < render_2k_native);

        // 3) 2K temporal sequence adds persistent history over turbo.
        let seq_2k = estimate_request_extra_bytes(
            METHOD_RENDER_SEQUENCE,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "frames": 8}),
        );
        assert!(seq_2k >= turbo_2k_half_ext + 50 * MIB);
        assert!(seq_2k <= render_2k_native);

        // 4) 2K lookdev reflects offscreen RGBA8 ring + hair proxy headroom.
        let lookdev_2k = estimate_request_extra_bytes(
            METHOD_RENDER_LOOKDEV,
            &json!({"res": res_2k, "raytracing": true}),
        );
        let lookdev_2k_no_lod = estimate_request_extra_bytes(
            METHOD_RENDER_LOOKDEV,
            &json!({"res": res_2k, "raytracing": true, "hair_lod": "off"}),
        );
        assert!(lookdev_2k >= 70 * MIB && lookdev_2k < turbo_2k_half_inproc);
        assert!(lookdev_2k_no_lod > lookdev_2k);

        // 5) Solve lighting models A/B/C 3-way basis buffers + ambient.
        let light_8 = estimate_request_extra_bytes(
            METHOD_SOLVE_LIGHTING,
            &json!({"res": [1024, 768], "lights": ["L1","L2","L3","L4","L5","L6","L7","L8"]}),
        );
        assert!(
            light_8 >= 300 * MIB,
            "8-light 1024x768 A/B/C basis solve should reserve >= 300 MiB, got {} MiB",
            light_8 / MIB
        );

        // 6) Bounded PRB solve defaults to 128 MiB cap (`CYCLES_ALBEDO_PRB_MAX_MEM_MB=128`)
        //    and respects explicit `prb_max_mem_mb` overrides instead of multi-GiB blowup.
        let prb_2k_default = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "prb"}),
        );
        let prb_2k_capped_128 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "prb", "prb_max_mem_mb": 128}),
        );
        let prb_2k_capped_256 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "prb", "prb_max_mem_mb": 256}),
        );
        let prb_2k_capped_64 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "prb", "prb_max_mem_mb": 64}),
        );
        assert_eq!(prb_2k_default, prb_2k_capped_128);
        assert!((280 * MIB..360 * MIB).contains(&prb_2k_default));
        assert!(prb_2k_capped_64 < prb_2k_default);
        assert!(prb_2k_default < prb_2k_capped_256);
        assert!(prb_2k_capped_256 < 1024 * MIB);
    }

    #[test]
    fn native_metalfx_upscale_cap_full_render_buffer_and_auto_prb_admission() {
        const MIB: u64 = 1024 * 1024;
        let res_2k = [1920, 1440];
        let out_pixels: u64 = 1920 * 1440;

        // 1) Native `0024` MetalFX clamps `upscale_factor` to `[1.0, 2.0]` on both `render`
        //    and `render.turbo`, and clamps native `scale` to `[0.5, 1.0]`.
        let render_u2 = estimate_request_extra_bytes(
            METHOD_RENDER,
            &json!({"res": res_2k, "inprocess_metalfx": true, "upscale_factor": 2.0}),
        );
        let render_u4 = estimate_request_extra_bytes(
            METHOD_RENDER,
            &json!({"res": res_2k, "inprocess_metalfx": true, "upscale_factor": 4.0}),
        );
        assert_eq!(
            render_u4, render_u2,
            "render must clamp upscale_factor to 2.0 matching native 0024 MetalFX"
        );

        let turbo_u2 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "inprocess_metalfx": true, "upscale_factor": 2.0, "mode": "denoised"}),
        );
        let turbo_u4 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "inprocess_metalfx": true, "upscale_factor": 4.0, "mode": "denoised"}),
        );
        let turbo_s025 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "inprocess_metalfx": true, "scale": 0.25, "mode": "denoised"}),
        );
        assert_eq!(turbo_u4, turbo_u2);
        assert_eq!(turbo_s025, turbo_u2);
        assert_eq!(turbo_u2, render_u2);

        // 2) Full output-resolution Cycles `render_buffer` (`out_w * out_h * 68`) must be
        //    reserved even when tracing rays at `0.5x` (`upscale_factor = 2.0`).
        let full_render_buf_bytes = out_pixels * 68;
        assert!(
            render_u2 > full_render_buf_bytes + 100 * MIB,
            "native 2x MetalFX reservation ({} MiB) must include full out_w*out_h render_buffer ({} MiB) + path states + MetalFX textures",
            render_u2 / MIB,
            full_render_buf_bytes / MIB
        );

        // 3) `solve.differentiable` with `backend="auto"` (or omitted) on Cycles reserves
        //    the bounded 128 MiB PRB budget even when `prb_max_mem_mb` is omitted.
        let auto_cycles_512 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [512, 384], "mode": "cycles"}),
        );
        let explicit_auto_512 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [512, 384], "mode": "cycles", "backend": "auto"}),
        );
        let prb_128_512 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [512, 384], "mode": "cycles", "backend": "prb", "prb_max_mem_mb": 128}),
        );
        let spsa_512 = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": [512, 384], "mode": "cycles", "backend": "spsa"}),
        );
        assert_eq!(auto_cycles_512, explicit_auto_512);
        assert_eq!(auto_cycles_512, prb_128_512);
        assert!(
            auto_cycles_512 >= 128 * MIB + 16 * MIB,
            "auto Cycles solve.differentiable must reserve >= 128 MiB PRB chunk + film, got {} MiB",
            auto_cycles_512 / MIB
        );
        assert!(auto_cycles_512 > spsa_512);

        let auto_cycles_2k = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles"}),
        );
        let prb_128_2k = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "prb", "prb_max_mem_mb": 128}),
        );
        let spsa_2k = estimate_request_extra_bytes(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({"res": res_2k, "mode": "cycles", "backend": "spsa"}),
        );
        assert_eq!(auto_cycles_2k, prb_128_2k);
        assert!(auto_cycles_2k > spsa_2k);
    }

    #[test]
    fn child_helper_process_footprint_is_included_in_accounting() {
        use std::process::Command;

        // Spawn a lightweight child process simulating a helper (e.g. `albedo-metalfx serve`)
        // under a small parent process and verify `descendant_phys_footprint_bytes` captures it.
        let mut parent = Command::new("python3")
            .arg("-c")
            .arg("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; b = bytearray(6 * 1024 * 1024); time.sleep(5)']); time.sleep(5); c.terminate(); c.wait()")
            .spawn()
            .expect("spawn parent helper test process");

        let parent_pid = parent.id();
        let mut helper_bytes = 0u64;
        for _ in 0..40 {
            helper_bytes = descendant_phys_footprint_bytes(parent_pid, None);
            if helper_bytes >= 4 * 1024 * 1024 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        let guard = MemoryGuard::with_total_ram_bytes(MemoryPolicy::default(), EIGHT_GIB)
            .expect("valid guard");
        let sampled = guard.sample(std::process::id(), Some(parent_pid));

        let _ = parent.kill();
        let _ = parent.wait();

        assert!(
            helper_bytes >= 4 * 1024 * 1024,
            "expected child helper footprint >= 4 MiB, got {helper_bytes}"
        );
        assert!(
            sampled.helper_phys_footprint_bytes >= 4 * 1024 * 1024,
            "MemoryGuard::sample must include child helper footprint, got {}",
            sampled.helper_phys_footprint_bytes
        );
        assert_eq!(
            sampled.total_phys_footprint_bytes,
            sampled.daemon_phys_footprint_bytes
                + sampled.worker_phys_footprint_bytes
                + sampled.helper_phys_footprint_bytes
        );
    }

    #[test]
    fn sample_pool_sums_multiple_workers_and_deduplicates_pids() {
        use std::process::Command;

        let mut w1 = Command::new("python3")
            .arg("-c")
            .arg("import time; b = bytearray(5 * 1024 * 1024); time.sleep(5)")
            .spawn()
            .expect("spawn w1");
        let mut w2 = Command::new("python3")
            .arg("-c")
            .arg("import time; b = bytearray(7 * 1024 * 1024); time.sleep(5)")
            .spawn()
            .expect("spawn w2");
        let p1 = w1.id();
        let p2 = w2.id();

        for _ in 0..40 {
            let f1 = process_phys_footprint_bytes(p1).unwrap_or(0);
            let f2 = process_phys_footprint_bytes(p2).unwrap_or(0);
            if f1 >= 4 * 1024 * 1024 && f2 >= 6 * 1024 * 1024 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        let guard = MemoryGuard::with_total_ram_bytes(MemoryPolicy::default(), EIGHT_GIB)
            .expect("valid guard");
        let single = guard.sample_pool(std::process::id(), &[p1]);
        let pooled = guard.sample_pool(std::process::id(), &[p1, p2, p1, 0]);

        let _ = w1.kill();
        let _ = w1.wait();
        let _ = w2.kill();
        let _ = w2.wait();

        assert!(
            pooled.worker_phys_footprint_bytes > single.worker_phys_footprint_bytes,
            "pooled worker bytes ({}) must exceed single worker bytes ({})",
            pooled.worker_phys_footprint_bytes,
            single.worker_phys_footprint_bytes
        );
        assert!(pooled.worker_phys_footprint_bytes >= 10 * 1024 * 1024);
        assert_eq!(
            pooled.total_phys_footprint_bytes,
            pooled.daemon_phys_footprint_bytes
                + pooled.worker_phys_footprint_bytes
                + pooled.helper_phys_footprint_bytes
        );
        assert!(is_heavy_method(METHOD_RENDER_RELIGHT_BATCH));
        assert!(is_heavy_method(METHOD_RENDER_RESIDUAL_EDIT));
    }

    #[test]
    fn wave6_turbo_refine_fraction_adds_bounded_headroom() {
        const MIB: u64 = 1024 * 1024;
        let res_2k = [1920, 1440];
        let out_pixels_2k: u64 = 1920 * 1440;

        let base_2k = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised"}),
        );
        // Zero, negative, or omitted refine_fraction leaves the budget unchanged.
        let refine_zero = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "refine_fraction": 0.0}),
        );
        let refine_neg = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "refine_fraction": -0.25}),
        );
        assert_eq!(refine_zero, base_2k);
        assert_eq!(refine_neg, base_2k);

        // Positive refine_fraction adds exact `ceil(out_pixels * refine_fraction * 32)` headroom.
        let refine_30 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({
                "res": res_2k,
                "scale": 0.5,
                "mode": "denoised",
                "subframes": 4,
                "refine_fraction": 0.30,
                "refine_samples": 32
            }),
        );
        let expected_30 = ((out_pixels_2k as f64) * 0.30 * 32.0).ceil() as u64;
        assert_eq!(refine_30 - base_2k, expected_30);

        // refine_fraction > 1.0 is clamped to 1.0.
        let refine_100 = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "refine_fraction": 1.0}),
        );
        let refine_over = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_2k, "scale": 0.5, "mode": "denoised", "refine_fraction": 3.5}),
        );
        assert_eq!(refine_over, refine_100);
        assert_eq!(refine_100 - base_2k, out_pixels_2k * 32);

        // Extreme resolutions clamp the refinement headroom cleanly at 128 MiB.
        let res_8k = [7680, 4320];
        let base_8k = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_8k, "scale": 0.5, "mode": "denoised"}),
        );
        let refine_8k = estimate_request_extra_bytes(
            METHOD_RENDER_TURBO,
            &json!({"res": res_8k, "scale": 0.5, "mode": "denoised", "refine_fraction": 1.0}),
        );
        assert_eq!(refine_8k - base_8k, 128 * MIB);

        // Still preserves half-res turbo + 30% refinement staying below native full-res 2K render.
        let render_2k = estimate_request_extra_bytes(METHOD_RENDER, &json!({"res": res_2k}));
        assert!(
            refine_30 < render_2k,
            "2K half-res turbo with 30% native refine ({} MiB) should stay below full-res 2K render ({} MiB)",
            refine_30 / MIB,
            render_2k / MIB
        );
    }

    #[test]
    fn relight_batch_accounts_for_lights_and_rejects_oversized_8gb_oom_requests() {
        const MIB: u64 = 1024 * 1024;
        let guard = MemoryGuard::with_total_ram_bytes(MemoryPolicy::default(), EIGHT_GIB)
            .expect("valid 8 GiB guard");

        // 1) Explicit `lights` array scales basis memory linearly; omitting `lights` uses
        //    conservative default of 16 lights.
        let lights_4: Vec<String> = (0..4).map(|i| format!("L{i}")).collect();
        let lights_16: Vec<String> = (0..16).map(|i| format!("L{i}")).collect();
        let lights_64: Vec<String> = (0..64).map(|i| format!("L{i}")).collect();

        let est_4k_4 = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [3840, 2160], "lights": lights_4}),
        );
        let est_4k_16 = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [3840, 2160], "lights": lights_16}),
        );
        let est_4k_default = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [3840, 2160]}),
        );
        assert_eq!(
            est_4k_default, est_4k_16,
            "omitted lights must default conservatively to 16 lights"
        );
        let px_4k: u64 = 3840 * 2160;
        assert!(
            est_4k_4 >= px_4k * 12 * 4 + px_4k * 12,
            "4K 4-light relight must account for pixels*12*lights + fixed/chunk buffers"
        );
        assert!(
            est_4k_16 > 320 * MIB && est_4k_16 >= px_4k * 12 * 16 + px_4k * 12,
            "4K 16-light relight ({} MiB) must not be capped down to 320 MiB",
            est_4k_16 / MIB
        );
        assert!(est_4k_16 > est_4k_4);

        // 2) `vary_color: true` accounts for contiguous per-channel basis copies.
        let est_2k_scalar = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [1920, 1440], "lights": lights_4, "vary_color": false}),
        );
        let est_2k_rgb = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [1920, 1440], "lights": lights_4, "vary_color": true}),
        );
        assert_eq!(est_2k_rgb - est_2k_scalar, (1920 * 1440) * 12 * 4);

        // 3) Modest interactive batch at 512x384 with 4 lights stays compact and is admitted.
        let est_small = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [512, 384], "lights": lights_4}),
        );
        assert!((32 * MIB..=64 * MIB).contains(&est_small));
        assert_eq!(
            guard.check_admission(GIB, est_small),
            AdmissionDecision::Allow
        );

        // 4) Truly giant 4K x 64-light and 8K x default-16-light requests exceed the 72% hard
        //    watermark (5.76 GiB) on an 8 GB Mac and are rejected before OOMing Blender.
        let est_4k_64 = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [3840, 2160], "lights": lights_64}),
        );
        assert!(
            est_4k_64 >= 6 * GIB,
            "4K x 64-light relight must estimate >= 6 GiB, got {} MiB",
            est_4k_64 / MIB
        );
        assert!(
            matches!(
                guard.check_admission(512 * MIB, est_4k_64),
                AdmissionDecision::Reject { .. }
            ),
            "4K x 64-light relight must be rejected by 8 GB hard watermark"
        );

        let est_8k_default = estimate_request_extra_bytes(
            METHOD_RENDER_RELIGHT_BATCH,
            &json!({"res": [7680, 4320]}),
        );
        assert!(
            est_8k_default >= 6 * GIB,
            "8K x default 16-light relight must estimate >= 6 GiB, got {} MiB",
            est_8k_default / MIB
        );
        assert!(
            matches!(
                guard.check_admission(512 * MIB, est_8k_default),
                AdmissionDecision::Reject { .. }
            ),
            "8K x default 16-light relight must be rejected by 8 GB hard watermark"
        );
    }
}
