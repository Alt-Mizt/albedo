//! Unified Memory telemetry (`proc_pid_rusage` on macOS) and hard OOM admission guard.

use albedo_proto::{
    METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_EXPORT, METHOD_RENDER, METHOD_RENDER_LOOKDEV,
    METHOD_RENDER_ROI, METHOD_RENDER_SEQUENCE, METHOD_RENDER_TURBO, METHOD_SESSION_OPEN,
    METHOD_SOLVE_CONSTRAINTS, METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, MemoryPressure,
    MemoryStatus,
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

    /// Sample live physical footprints for the daemon and optional worker PID.
    pub fn sample(&self, daemon_pid: u32, worker_pid: Option<u32>) -> MemoryStatus {
        let daemon_bytes = process_phys_footprint_bytes(daemon_pid).unwrap_or(0);
        let worker_bytes = worker_pid
            .and_then(|pid| process_phys_footprint_bytes(pid).ok())
            .unwrap_or(0);
        self.status_from_bytes(daemon_bytes, worker_bytes)
    }

    /// Build a [`MemoryStatus`] snapshot from measured byte counts.
    pub fn status_from_bytes(&self, daemon_bytes: u64, worker_bytes: u64) -> MemoryStatus {
        let total = daemon_bytes.saturating_add(worker_bytes);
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
            | METHOD_SOLVE_LIGHTING
            | METHOD_SOLVE_CONSTRAINTS
            | METHOD_SOLVE_DIFFERENTIABLE
            | METHOD_AGENT_OPTIMIZE_UNTIL
            | METHOD_SESSION_OPEN
            | METHOD_EXPORT
    )
}

/// Estimate incremental working-set bytes for a heavy RPC request.
pub fn estimate_request_extra_bytes(method: &str, params: &Value) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let res_pixels = extract_resolution_pixels(params);

    match method {
        METHOD_RENDER => {
            // 16 bytes/px (RGBA f32) * 3 passes/buffers, minimum 32 MiB working headroom.
            let pixels = res_pixels.unwrap_or(960 * 720);
            pixels.saturating_mul(48).max(32 * MIB)
        }
        METHOD_RENDER_ROI => {
            let pixels = res_pixels.unwrap_or(1024 * 768);
            pixels.saturating_mul(24).max(16 * MIB)
        }
        METHOD_RENDER_TURBO => {
            // Half-res (default scale=0.5) Cycles MetalRT AOVs + MetalFX FP16 input/output textures.
            let out_pixels = res_pixels.unwrap_or(1280 * 960);
            let scale = params
                .get("scale")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(0.5)
                .clamp(0.25, 1.0);
            let in_pixels = ((out_pixels as f64) * scale * scale).ceil() as u64;
            let mode = params.get("mode").and_then(Value::as_str).unwrap_or("auto");
            // Denoised/auto allocates color + diffuse/specular albedo + normal + depth/motion (~40 B/in_px);
            // spatial allocates color + working buffer (~24 B/in_px). Full-res MetalFX output +
            // readback staging takes ~16 B/out_px.
            let in_bytes_per_px: u64 = if mode.eq_ignore_ascii_case("spatial") {
                24
            } else {
                40
            };
            let est = in_pixels
                .saturating_mul(in_bytes_per_px)
                .saturating_add(out_pixels.saturating_mul(16));
            est.max(20 * MIB)
        }
        METHOD_RENDER_SEQUENCE => {
            // Scaled Cycles MetalRT AOVs + persistent full-res MetalFX temporal history + motion buffers.
            let out_pixels = res_pixels.unwrap_or(1280 * 960);
            let scale = params
                .get("scale")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(0.5)
                .clamp(0.25, 1.0);
            let in_pixels = ((out_pixels as f64) * scale * scale).ceil() as u64;
            let mode = params
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("denoised");
            let frames = params
                .get("frames")
                .and_then(Value::as_u64)
                .unwrap_or(8)
                .clamp(1, 64);
            let in_bytes_per_px: u64 = if mode.eq_ignore_ascii_case("spatial") {
                32
            } else {
                56
            };
            let frame_queue_bytes = frames.min(16).saturating_mul(256 * 1024);
            let est = in_pixels
                .saturating_mul(in_bytes_per_px)
                .saturating_add(out_pixels.saturating_mul(32))
                .saturating_add(frame_queue_bytes);
            est.max(32 * MIB)
        }
        METHOD_RENDER_LOOKDEV => {
            // EEVEE Next Metal framebuffer + bounded host readback/in-flight copies (up to 2).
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
            let uses_float = scale < 0.999;
            let host_per_frame_bpx: u64 = if uses_float { 16 } else { 4 };
            let in_flight: u64 = if multi_angle { 2 } else { 1 };
            let fb_bpx: u64 = if raytracing { 12 } else { 8 };
            let shm_extra: u64 = if shm_out {
                out_pixels.saturating_mul(if uses_float { 16 } else { 4 })
            } else {
                0
            };
            let min_bytes = if raytracing { 16 * MIB } else { 12 * MIB };
            eff_pixels
                .saturating_mul(fb_bpx.saturating_add(host_per_frame_bpx.saturating_mul(in_flight)))
                .saturating_add(shm_extra)
                .max(min_bytes)
        }
        METHOD_SOLVE_DIFFERENTIABLE => {
            // Low-res differentiable visual optimization loop: target + perturbation buffers + renderer.
            let pixels = res_pixels.unwrap_or(160 * 120);
            let mode = params
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("eevee");
            if mode.eq_ignore_ascii_case("eevee") {
                pixels.saturating_mul(24).max(16 * MIB)
            } else {
                pixels.saturating_mul(48).max(32 * MIB)
            }
        }
        METHOD_SOLVE_LIGHTING => {
            // Dual-basis light-group passes (A + B) across lights, minimum 64 MiB.
            let pixels = res_pixels.unwrap_or(512 * 384);
            let light_count = params
                .get("lights")
                .and_then(Value::as_array)
                .map(|arr| arr.len().max(1) as u64)
                .unwrap_or(6);
            pixels
                .saturating_mul(16)
                .saturating_mul(light_count.saturating_mul(2))
                .max(64 * MIB)
        }
        METHOD_SOLVE_CONSTRAINTS => 16 * MIB,
        METHOD_AGENT_OPTIMIZE_UNTIL => 32 * MIB,
        METHOD_SESSION_OPEN => {
            if let Some(path) = params.get("blend_path").and_then(Value::as_str)
                && let Ok(meta) = std::fs::metadata(path)
            {
                return meta.len().saturating_mul(2).clamp(16 * MIB, 512 * MIB);
            }
            16 * MIB
        }
        METHOD_EXPORT => 32 * MIB,
        _ => 0,
    }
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
}
