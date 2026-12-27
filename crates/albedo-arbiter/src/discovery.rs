//! Discovery helpers for locating Blender, the resident worker directory, and the store path.

use std::path::{Path, PathBuf};

use crate::ArbiterError;

const MACOS_ALBEDO_BLENDER_REL: &str = "Applications/Albedo-Blender.app/Contents/MacOS/Blender";
const MACOS_SYSTEM_ALBEDO_BLENDER: &str = "/Applications/Albedo-Blender.app/Contents/MacOS/Blender";
const MACOS_DEFAULT_BLENDER: &str = "/Applications/Blender.app/Contents/MacOS/Blender";
const METALFX_REL_PATH: &str = "native/albedo-metalfx/bin/albedo-metalfx";

/// Candidate worker entrypoint filenames searched inside a worker directory.
const WORKER_ENTRY_CANDIDATES: &[&str] = &[
    "run_worker.py",
    "main.py",
    "server.py",
    "worker.py",
    "entry.py",
    "albedo_worker/__main__.py",
    "albedo_worker/main.py",
    "albedo_worker/cli.py",
];

/// Discover the Blender executable path from environment, compiled `Albedo-Blender.app`,
/// macOS `/Applications/Blender.app`, or `PATH`.
pub fn discover_blender_bin() -> Option<PathBuf> {
    let env_path = std::env::var("ALBEDO_BLENDER").ok();
    let home = std::env::var("HOME").ok();
    let path_var = std::env::var("PATH").ok();
    resolve_blender_bin(
        env_path.as_deref(),
        home.as_deref().map(Path::new),
        Path::new(MACOS_SYSTEM_ALBEDO_BLENDER),
        Path::new(MACOS_DEFAULT_BLENDER),
        path_var.as_deref(),
    )
}

fn resolve_blender_bin(
    env_path: Option<&str>,
    home_dir: Option<&Path>,
    system_albedo_blender: &Path,
    stock_macos_blender: &Path,
    path_var: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw) = env_path
        && !raw.trim().is_empty()
    {
        let p = PathBuf::from(raw);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Some(home) = home_dir {
        let user_albedo = home.join(MACOS_ALBEDO_BLENDER_REL);
        if user_albedo.is_file() {
            return Some(user_albedo);
        }
    }

    if system_albedo_blender.is_file() {
        return Some(system_albedo_blender.to_path_buf());
    }

    if stock_macos_blender.is_file() {
        return Some(stock_macos_blender.to_path_buf());
    }

    if let Some(pv) = path_var {
        for dir in std::env::split_paths(pv) {
            let candidate = dir.join("blender");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Discover the `worker/` directory from environment, current working directory, or executable ancestors.
pub fn discover_worker_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("ALBEDO_WORKER_DIR")
        && !env_dir.trim().is_empty()
    {
        let p = PathBuf::from(env_dir);
        if p.exists() {
            return Some(p);
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join("worker");
            if candidate.is_dir() && resolve_worker_entry(&candidate).is_ok() {
                return Some(candidate);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("worker");
            if candidate.is_dir() && resolve_worker_entry(&candidate).is_ok() {
                return Some(candidate);
            }
        }
    }

    // Fallback to sibling `worker/` directory even before scripts exist.
    if let Ok(cwd) = std::env::current_dir() {
        let direct = cwd.join("worker");
        if direct.is_dir() {
            return Some(direct);
        }
    }

    None
}

/// Discover the native Apple Silicon MetalFX upscaler binary (`albedo-metalfx`).
///
/// Checks `ALBEDO_METALFX_BIN` first, then searches ancestors of the current working
/// directory and current executable for `native/albedo-metalfx/bin/albedo-metalfx`.
pub fn discover_metalfx_bin() -> Option<PathBuf> {
    let env_path = std::env::var("ALBEDO_METALFX_BIN").ok();
    let cwd = std::env::current_dir().ok();
    let exe = std::env::current_exe().ok();
    resolve_metalfx_bin(env_path.as_deref(), cwd.as_deref(), exe.as_deref())
}

pub(crate) fn discover_metalfx_bin_in_ancestors(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join(METALFX_REL_PATH);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_metalfx_bin(
    env_path: Option<&str>,
    cwd: Option<&Path>,
    exe: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(raw) = env_path
        && !raw.trim().is_empty()
    {
        let p = PathBuf::from(raw);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Some(dir) = cwd
        && let Some(found) = discover_metalfx_bin_in_ancestors(dir)
    {
        return Some(found);
    }

    if let Some(exe_path) = exe
        && let Some(found) = discover_metalfx_bin_in_ancestors(exe_path)
    {
        return Some(found);
    }

    None
}

/// Resolve the Python entrypoint file inside `worker_path` (which may be a `.py` file or directory).
pub fn resolve_worker_entry(worker_path: &Path) -> Result<PathBuf, ArbiterError> {
    if worker_path.is_file() {
        return Ok(worker_path.to_path_buf());
    }

    for rel in WORKER_ENTRY_CANDIDATES {
        let candidate = worker_path.join(rel);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    Err(ArbiterError::WorkerEntryNotFound(worker_path.to_path_buf()))
}

/// Default persistent directory for [`albedo_store::AlbedoStore`].
pub fn default_store_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ALBEDO_STORE_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("albedo").join("store");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("albedo")
            .join("store");
    }
    // SAFETY: `geteuid` has no preconditions on Unix.
    let uid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/albedo-store-{uid}"))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn resolves_run_worker_py_first() {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("albedo-disc-test-{}-{id}", std::process::id()));
        let pkg = dir.join("albedo_worker");
        fs::create_dir_all(&pkg).expect("mkdir");
        fs::write(pkg.join("server.py"), "# module").expect("write server");
        fs::write(dir.join("run_worker.py"), "# entry").expect("write run_worker");

        let resolved = resolve_worker_entry(&dir).expect("resolve");
        assert_eq!(resolved, dir.join("run_worker.py"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_metalfx_bin_from_env_and_ancestors() {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("albedo-mfx-disc-test-{}-{id}", std::process::id()));
        let bin_path = root.join(METALFX_REL_PATH);
        let nested_cwd = root.join("crates").join("albedo-arbiter");
        let nested_exe = root.join("target").join("release").join("albedo");
        let env_override = root.join("custom-albedo-metalfx");

        fs::create_dir_all(bin_path.parent().expect("parent")).expect("mkdir bin");
        fs::create_dir_all(&nested_cwd).expect("mkdir cwd");
        fs::create_dir_all(nested_exe.parent().expect("exe parent")).expect("mkdir exe");
        fs::write(&bin_path, b"#!/bin/sh\n").expect("write bin");
        fs::write(&env_override, b"#!/bin/sh\n").expect("write env override");

        // 1) Env var wins when it points to an existing file.
        let via_env = resolve_metalfx_bin(
            Some(env_override.to_str().expect("utf8")),
            Some(&nested_cwd),
            Some(&nested_exe),
        );
        assert_eq!(via_env, Some(env_override.clone()));

        // 2) Missing env var file falls back to cwd ancestors.
        let via_cwd =
            resolve_metalfx_bin(Some("/nonexistent/albedo-metalfx"), Some(&nested_cwd), None);
        assert_eq!(via_cwd, Some(bin_path.clone()));

        // 3) Unrelated cwd falls back to current_exe ancestors.
        let other_dir = root.parent().expect("tmp");
        let via_exe = resolve_metalfx_bin(None, Some(other_dir), Some(&nested_exe));
        assert_eq!(via_exe, Some(bin_path));

        // 4) Returns None when absent from env, cwd, and exe ancestors.
        let none_found = resolve_metalfx_bin(None, Some(other_dir), Some(other_dir));
        assert!(none_found.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prefers_compiled_albedo_blender_before_stock_and_honors_env_override() {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "albedo-blender-disc-test-{}-{id}",
            std::process::id()
        ));
        let fake_home = root.join("home");
        let user_albedo = fake_home.join(MACOS_ALBEDO_BLENDER_REL);
        let sys_albedo = root.join("sys_albedo_blender");
        let stock = root.join("stock_blender");
        let env_custom = root.join("env_custom_blender");

        fs::create_dir_all(user_albedo.parent().expect("parent")).expect("mkdir");
        fs::write(&user_albedo, b"#!/bin/sh\n").expect("write user albedo");
        fs::write(&sys_albedo, b"#!/bin/sh\n").expect("write sys albedo");
        fs::write(&stock, b"#!/bin/sh\n").expect("write stock");
        fs::write(&env_custom, b"#!/bin/sh\n").expect("write env");

        // 1) ALBEDO_BLENDER env var takes top priority.
        assert_eq!(
            resolve_blender_bin(
                Some(env_custom.to_str().expect("utf8")),
                Some(&fake_home),
                &sys_albedo,
                &stock,
                None,
            ),
            Some(env_custom)
        );
        // 2) User ~/Applications/Albedo-Blender.app beats system and stock.
        assert_eq!(
            resolve_blender_bin(None, Some(&fake_home), &sys_albedo, &stock, None),
            Some(user_albedo)
        );
        // 3) System /Applications/Albedo-Blender.app beats stock when user copy absent.
        assert_eq!(
            resolve_blender_bin(None, Some(&root), &sys_albedo, &stock, None),
            Some(sys_albedo)
        );
        // 4) Falls back to stock Blender.app when no Albedo-Blender.app exists.
        assert_eq!(
            resolve_blender_bin(None, Some(&root), &root.join("missing_sys"), &stock, None,),
            Some(stock)
        );

        let _ = fs::remove_dir_all(&root);
    }
}
