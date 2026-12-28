//! Thread-safe shared-scene collaborative object lease manager with automatic TTL expiration.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use albedo_proto::{
    LeaseAcquireResult, LeaseConflict, LeaseEntry, LeaseListResult, LeaseReleaseResult,
    METHOD_AGENT_OPTIMIZE_UNTIL, METHOD_BRANCH_CHECKOUT, METHOD_RENDER_RESIDUAL_EDIT,
    METHOD_SCENE_APPLY_IR, METHOD_SCENE_COMPRESS, METHOD_SOLVE_CONSTRAINTS,
    METHOD_SOLVE_DIFFERENTIABLE, METHOD_SOLVE_LIGHTING, RpcError,
};
use serde_json::{Value, json};

/// Fallback caller agent identity when `params["agent_id"]` is absent or empty.
pub const ANONYMOUS_AGENT_ID: &str = "anonymous";

/// Maximum lease TTL accepted by the arbiter (24 hours) to prevent overflow on `Instant` addition.
pub const MAX_LEASE_TTL_SECS: f64 = 86_400.0;

#[derive(Debug, Clone)]
struct LeaseRecord {
    owner: String,
    expires_at: Instant,
}

/// Thread-safe collaborative object lease table keyed by `(session, object)`.
#[derive(Debug, Clone, Default)]
pub struct LeaseManager {
    inner: Arc<Mutex<BTreeMap<(String, String), LeaseRecord>>>,
}

impl LeaseManager {
    /// Create an empty [`LeaseManager`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Atomically acquire or renew leases on `objects` in `session` for `agent_id`.
    ///
    /// If any requested object is actively leased by a different `agent_id`, returns
    /// `Err(conflicts)` without mutating any state.
    pub fn acquire(
        &self,
        session: &str,
        agent_id: &str,
        objects: &[String],
        ttl_secs: f64,
    ) -> Result<LeaseAcquireResult, Vec<LeaseConflict>> {
        let now = Instant::now();
        let clamped_ttl = ttl_secs.clamp(1e-6, MAX_LEASE_TTL_SECS);
        let ttl = Duration::from_secs_f64(clamped_ttl);
        let expires_at = now + ttl;

        let unique_objects = dedup_preserve_order(objects);

        let mut table = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        prune_expired(&mut table, now);

        let mut conflicts = Vec::new();
        for obj in &unique_objects {
            if let Some(rec) = table.get(&(session.to_owned(), obj.clone()))
                && rec.owner != agent_id
            {
                conflicts.push(LeaseConflict {
                    session: session.to_owned(),
                    object: obj.clone(),
                    owner: rec.owner.clone(),
                    remaining_secs: remaining_secs(rec.expires_at, now),
                });
            }
        }

        if !conflicts.is_empty() {
            return Err(conflicts);
        }

        for obj in &unique_objects {
            table.insert(
                (session.to_owned(), obj.clone()),
                LeaseRecord {
                    owner: agent_id.to_owned(),
                    expires_at,
                },
            );
        }

        Ok(LeaseAcquireResult {
            ok: true,
            session: session.to_owned(),
            agent_id: agent_id.to_owned(),
            acquired: unique_objects,
            expires_in_secs: clamped_ttl,
        })
    }

    /// Release specified `objects` (or all objects owned by `agent_id` in `session` if `None`).
    ///
    /// Leases owned by other agents are never modified.
    pub fn release(
        &self,
        session: &str,
        agent_id: &str,
        objects: Option<&[String]>,
    ) -> LeaseReleaseResult {
        let now = Instant::now();
        let mut table = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        prune_expired(&mut table, now);

        let mut released = Vec::new();
        match objects {
            None => {
                let to_remove: Vec<(String, String)> = table
                    .iter()
                    .filter(|((sess, _), rec)| sess == session && rec.owner == agent_id)
                    .map(|(k, _)| k.clone())
                    .collect();
                for key in to_remove {
                    if table.remove(&key).is_some() {
                        released.push(key.1);
                    }
                }
            }
            Some(targets) => {
                for obj in dedup_preserve_order(targets) {
                    let key = (session.to_owned(), obj.clone());
                    let owned_by_caller = table.get(&key).is_some_and(|rec| rec.owner == agent_id);
                    if owned_by_caller && table.remove(&key).is_some() {
                        released.push(obj);
                    }
                }
            }
        }

        LeaseReleaseResult {
            ok: true,
            session: session.to_owned(),
            agent_id: agent_id.to_owned(),
            released,
        }
    }

    /// Prune expired entries and list active leases (optionally filtered to `session`).
    pub fn list(&self, session: Option<&str>) -> LeaseListResult {
        let now = Instant::now();
        let mut table = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        prune_expired(&mut table, now);

        let leases: Vec<LeaseEntry> = table
            .iter()
            .filter(|((sess, _), _)| session.is_none_or(|target| sess == target))
            .map(|((sess, obj), rec)| LeaseEntry {
                session: sess.clone(),
                object: obj.clone(),
                owner: rec.owner.clone(),
                remaining_secs: remaining_secs(rec.expires_at, now),
            })
            .collect();

        LeaseListResult { ok: true, leases }
    }

    /// Validate whether `caller_agent_id` may mutate `target_objects` in `session`.
    ///
    /// When `require_exclusive_session` is `true` (e.g. `branch.checkout`), any active lease
    /// in `session` owned by a different agent causes rejection.
    pub fn check_mutation(
        &self,
        session: &str,
        caller_agent_id: &str,
        target_objects: &[String],
        require_exclusive_session: bool,
    ) -> Result<(), Vec<LeaseConflict>> {
        let now = Instant::now();
        let mut table = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        prune_expired(&mut table, now);

        let mut conflicts = Vec::new();
        if require_exclusive_session {
            for ((sess, obj), rec) in table.iter() {
                if sess == session && rec.owner != caller_agent_id {
                    conflicts.push(LeaseConflict {
                        session: sess.clone(),
                        object: obj.clone(),
                        owner: rec.owner.clone(),
                        remaining_secs: remaining_secs(rec.expires_at, now),
                    });
                }
            }
        } else {
            for obj in dedup_preserve_order(target_objects) {
                if let Some(rec) = table.get(&(session.to_owned(), obj.clone()))
                    && rec.owner != caller_agent_id
                {
                    conflicts.push(LeaseConflict {
                        session: session.to_owned(),
                        object: obj,
                        owner: rec.owner.clone(),
                        remaining_secs: remaining_secs(rec.expires_at, now),
                    });
                }
            }
        }

        if conflicts.is_empty() {
            Ok(())
        } else {
            Err(conflicts)
        }
    }

    /// Clear all active leases belonging to `session` (called on `session.close`).
    pub fn clear_session(&self, session: &str) -> usize {
        let now = Instant::now();
        let mut table = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        prune_expired(&mut table, now);

        let before = table.len();
        table.retain(|(sess, _), _| sess != session);
        before.saturating_sub(table.len())
    }
}

/// Extract the caller `agent_id` from RPC `params` (defaulting to `"anonymous"`).
pub fn extract_caller_agent_id(params: &Value) -> &str {
    params
        .get("agent_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(ANONYMOUS_AGENT_ID)
}

/// Extract `(target_objects, require_exclusive_session)` for lease-guarded mutating RPC methods.
///
/// Returns `None` for read-only or non-guarded methods.
pub fn extract_mutation_targets(method: &str, params: &Value) -> Option<(Vec<String>, bool)> {
    match method {
        METHOD_SCENE_APPLY_IR | METHOD_RENDER_RESIDUAL_EDIT => {
            let mut targets = Vec::new();
            if let Some(ops) = params.get("ops").and_then(Value::as_array) {
                for op in ops {
                    if let Some(obj) = op.get("object").and_then(Value::as_str) {
                        targets.push(obj.to_owned());
                    }
                    if let Some(name) = op.get("name").and_then(Value::as_str) {
                        targets.push(name.to_owned());
                    }
                }
            }
            Some((dedup_preserve_order(&targets), false))
        }
        METHOD_SOLVE_CONSTRAINTS => {
            let mut targets = Vec::new();
            if let Some(obj) = params.get("object").and_then(Value::as_str) {
                targets.push(obj.to_owned());
            }
            Some((targets, false))
        }
        METHOD_SOLVE_LIGHTING => {
            let mut targets = Vec::new();
            if let Some(lights) = params.get("lights").and_then(Value::as_array) {
                for light in lights {
                    if let Some(name) = light.as_str() {
                        targets.push(name.to_owned());
                    }
                }
            }
            Some((dedup_preserve_order(&targets), false))
        }
        METHOD_AGENT_OPTIMIZE_UNTIL => {
            let mut targets = Vec::new();
            if let Some(obj) = params.get("object").and_then(Value::as_str) {
                targets.push(obj.to_owned());
            }
            if let Some(items) = params.get("params").and_then(Value::as_array) {
                for item in items {
                    if let Some(obj) = item.get("object").and_then(Value::as_str) {
                        targets.push(obj.to_owned());
                    }
                }
            }
            Some((dedup_preserve_order(&targets), false))
        }
        METHOD_BRANCH_CHECKOUT | METHOD_SCENE_COMPRESS => Some((Vec::new(), true)),
        METHOD_SOLVE_DIFFERENTIABLE => {
            // Only enforce collaborative object leases when the solver will mutate the live scene
            // (`apply` is true or omitted).
            let apply = params.get("apply").and_then(Value::as_bool).unwrap_or(true);
            if !apply {
                return None;
            }
            let mut targets = Vec::new();
            if let Some(items) = params.get("parameters").and_then(Value::as_array) {
                for item in items {
                    if let Some(target) = item
                        .get("target")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        targets.push(target.to_owned());
                    }
                    if let Some(obj) = item
                        .get("object")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        targets.push(obj.to_owned());
                    }
                }
            }
            Some((dedup_preserve_order(&targets), false))
        }
        _ => None,
    }
}

/// Build a JSON-RPC `ERR_LEASE_CONFLICT (-32011)` error carrying structured conflict details.
pub fn format_lease_conflict_error(session: &str, conflicts: &[LeaseConflict]) -> RpcError {
    let summary = conflicts
        .iter()
        .map(|c| format!("'{}' (held by '{}')", c.object, c.owner))
        .collect::<Vec<_>>()
        .join(", ");
    RpcError::lease_conflict(
        format!("lease conflict in session '{session}': {summary}"),
        json!({ "conflicts": conflicts }),
    )
}

fn prune_expired(table: &mut BTreeMap<(String, String), LeaseRecord>, now: Instant) {
    table.retain(|_, rec| rec.expires_at > now);
}

fn remaining_secs(expires_at: Instant, now: Instant) -> f64 {
    let raw = expires_at.saturating_duration_since(now).as_secs_f64();
    (raw * 1000.0).round() / 1000.0
}

fn dedup_preserve_order(items: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if seen.insert(item.as_str()) {
            out.push(item.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use serde_json::json;

    use super::*;

    #[test]
    fn acquire_is_atomic_on_conflict_and_allows_owner_renewal() {
        let mgr = LeaseManager::new();

        let acq = mgr
            .acquire("s1", "agent_a", &["Head".into(), "EyeLeft".into()], 30.0)
            .expect("agent_a acquire");
        assert!(acq.ok);
        assert_eq!(acq.acquired, vec!["Head", "EyeLeft"]);

        // Agent B requests both an unleased object and an object held by Agent A.
        // Must fail atomically without granting "Tail".
        let conflicts = mgr
            .acquire("s1", "agent_b", &["Tail".into(), "Head".into()], 30.0)
            .expect_err("conflict expected");
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].object, "Head");
        assert_eq!(conflicts[0].owner, "agent_a");

        // Verify "Tail" was NOT acquired.
        let list = mgr.list(Some("s1"));
        assert_eq!(list.leases.len(), 2);
        assert!(list.leases.iter().all(|l| l.object != "Tail"));

        // Owner renewal extends leases cleanly and adds new uncontested objects.
        let renew = mgr
            .acquire("s1", "agent_a", &["Head".into(), "Tail".into()], 60.0)
            .expect("owner renew");
        assert_eq!(renew.acquired, vec!["Head", "Tail"]);
        assert_eq!(renew.expires_in_secs, 60.0);
        assert_eq!(mgr.list(Some("s1")).leases.len(), 3);
    }

    #[test]
    fn ttl_expiration_releases_leases_automatically() {
        let mgr = LeaseManager::new();
        mgr.acquire("s1", "agent_a", &["Cube".into()], 0.04)
            .expect("short lease");

        assert!(
            mgr.check_mutation("s1", "agent_b", &["Cube".into()], false)
                .is_err()
        );

        thread::sleep(Duration::from_millis(60));

        // Expired lease is pruned automatically on check/list/acquire.
        assert!(
            mgr.check_mutation("s1", "agent_b", &["Cube".into()], false)
                .is_ok()
        );
        assert!(mgr.list(Some("s1")).leases.is_empty());

        let acq_b = mgr
            .acquire("s1", "agent_b", &["Cube".into()], 30.0)
            .expect("agent_b acquires after ttl expiry");
        assert_eq!(acq_b.agent_id, "agent_b");
    }

    #[test]
    fn release_enforces_ownership_and_exclusive_session_check() {
        let mgr = LeaseManager::new();
        mgr.acquire("s1", "agent_a", &["A".into(), "B".into()], 60.0)
            .expect("acq a");
        mgr.acquire("s1", "agent_b", &["C".into()], 60.0)
            .expect("acq b");

        // Agent B cannot release Agent A's lease.
        let bogus = mgr.release("s1", "agent_b", Some(&["A".into()]));
        assert!(bogus.released.is_empty());
        assert_eq!(mgr.list(Some("s1")).leases.len(), 3);

        // Exclusive session check rejects Agent A while Agent B holds "C".
        let excl_err = mgr
            .check_mutation("s1", "agent_a", &[], true)
            .expect_err("exclusive session blocked by agent_b");
        assert_eq!(excl_err.len(), 1);
        assert_eq!(excl_err[0].object, "C");
        assert_eq!(excl_err[0].owner, "agent_b");

        // Agent B releases all its leases in s1 -> exclusive check now passes for Agent A.
        let rel_b = mgr.release("s1", "agent_b", None);
        assert_eq!(rel_b.released, vec!["C"]);
        assert!(mgr.check_mutation("s1", "agent_a", &[], true).is_ok());

        // Clear session wipes remaining leases in s1 only.
        mgr.acquire("s2", "agent_a", &["Other".into()], 60.0)
            .expect("acq s2");
        // Cross-session isolation: agent_b can acquire "A" in s2 even while agent_a holds "A" in s1.
        mgr.acquire("s2", "agent_b", &["A".into()], 60.0)
            .expect("cross-session acquire allowed");
        assert_eq!(mgr.clear_session("s1"), 2);
        assert!(mgr.list(Some("s1")).leases.is_empty());
        assert_eq!(mgr.list(Some("s2")).leases.len(), 2);
    }

    #[test]
    fn mutation_target_extraction_covers_all_guarded_methods() {
        let (ir_objs, ir_excl) = extract_mutation_targets(
            METHOD_SCENE_APPLY_IR,
            &json!({
                "ops": [
                    {"op": "create_primitive", "name": "Floor"},
                    {"op": "set_transform", "object": "Hero"},
                    {"op": "set_light", "object": "Key"}
                ]
            }),
        )
        .expect("apply_ir targets");
        assert!(!ir_excl);
        assert_eq!(ir_objs, vec!["Floor", "Hero", "Key"]);

        let (cons_objs, cons_excl) =
            extract_mutation_targets(METHOD_SOLVE_CONSTRAINTS, &json!({"object": "Pillar"}))
                .expect("constraints targets");
        assert!(!cons_excl);
        assert_eq!(cons_objs, vec!["Pillar"]);

        let (light_objs, light_excl) = extract_mutation_targets(
            METHOD_SOLVE_LIGHTING,
            &json!({"lights": ["Key", "Rim", "Fill"]}),
        )
        .expect("lighting targets");
        assert!(!light_excl);
        assert_eq!(light_objs, vec!["Key", "Rim", "Fill"]);

        let (opt_objs, opt_excl) = extract_mutation_targets(
            METHOD_AGENT_OPTIMIZE_UNTIL,
            &json!({
                "object": "Hero",
                "params": [
                    {"object": "Key", "target": "energy"},
                    {"object": "Hero", "target": "location.z"}
                ]
            }),
        )
        .expect("optimize targets");
        assert!(!opt_excl);
        assert_eq!(opt_objs, vec!["Hero", "Key"]);

        let (chk_objs, chk_excl) =
            extract_mutation_targets(METHOD_BRANCH_CHECKOUT, &json!({"commit_id": "c1"}))
                .expect("checkout targets");
        assert!(chk_excl);
        assert!(chk_objs.is_empty());

        let (comp_objs, comp_excl) =
            extract_mutation_targets(METHOD_SCENE_COMPRESS, &json!({"session": "s1"}))
                .expect("compress targets");
        assert!(comp_excl);
        assert!(comp_objs.is_empty());

        // solve.differentiable extracts `target` names when `apply` is true or omitted,
        // and skips lease guarding when `apply` is explicitly false.
        let diff_params = json!({
            "session": "s1",
            "target_image": "ref.png",
            "parameters": [
                {"kind": "light_energy", "target": "Key", "min": 10.0, "max": 500.0},
                {"kind": "material_roughness", "target": "HeroMat", "min": 0.05, "max": 0.95},
                {"kind": "transform", "target": "Hero", "min": -1.0, "max": 1.0},
                {"kind": "light_color", "target": "Key", "min": 0.0, "max": 1.0}
            ]
        });
        let (diff_omitted_objs, diff_omitted_excl) =
            extract_mutation_targets(METHOD_SOLVE_DIFFERENTIABLE, &diff_params)
                .expect("solve.differentiable omitted apply targets");
        assert!(!diff_omitted_excl);
        assert_eq!(diff_omitted_objs, vec!["Key", "HeroMat", "Hero"]);

        let mut diff_apply_true = diff_params.clone();
        diff_apply_true["apply"] = json!(true);
        let (diff_true_objs, diff_true_excl) =
            extract_mutation_targets(METHOD_SOLVE_DIFFERENTIABLE, &diff_apply_true)
                .expect("solve.differentiable apply=true targets");
        assert!(!diff_true_excl);
        assert_eq!(diff_true_objs, vec!["Key", "HeroMat", "Hero"]);

        let mut diff_apply_false = diff_params;
        diff_apply_false["apply"] = json!(false);
        assert!(
            extract_mutation_targets(METHOD_SOLVE_DIFFERENTIABLE, &diff_apply_false).is_none(),
            "dry-run solve.differentiable (apply=false) must not be lease-blocked"
        );

        assert!(extract_mutation_targets("scene.inspect", &json!({})).is_none());
        assert!(extract_mutation_targets("scene.memory_audit", &json!({})).is_none());
    }

    #[test]
    fn lease_conflict_enforcement_for_scene_compress_and_solve_differentiable() {
        let mgr = LeaseManager::new();
        mgr.acquire("s1", "agent_a", &["Key".into(), "HeroMat".into()], 60.0)
            .expect("agent_a leases Key and HeroMat");

        // 1) scene.compress requires exclusive session ownership: blocked for agent_b, allowed for agent_a.
        let (comp_targets, comp_excl) =
            extract_mutation_targets(METHOD_SCENE_COMPRESS, &json!({"session": "s1"}))
                .expect("compress guarded");
        let comp_err = mgr
            .check_mutation("s1", "agent_b", &comp_targets, comp_excl)
            .expect_err("agent_b cannot compress while agent_a holds leases");
        assert_eq!(comp_err.len(), 2);
        assert!(comp_err.iter().all(|c| c.owner == "agent_a"));
        assert!(
            mgr.check_mutation("s1", "agent_a", &comp_targets, comp_excl)
                .is_ok(),
            "lease owner may compress its own session"
        );
        // Other sessions remain unaffected.
        assert!(
            mgr.check_mutation("s2", "agent_b", &comp_targets, comp_excl)
                .is_ok()
        );

        // 2) solve.differentiable (apply=true / omitted) blocks agent_b from clobbering Key/HeroMat.
        let (diff_targets, diff_excl) = extract_mutation_targets(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({
                "session": "s1",
                "target_image": "ref.png",
                "parameters": [
                    {"kind": "light_energy", "target": "Key"},
                    {"kind": "transform", "target": "UnleasedProp"}
                ]
            }),
        )
        .expect("solve.differentiable guarded");
        let diff_err = mgr
            .check_mutation("s1", "agent_b", &diff_targets, diff_excl)
            .expect_err("agent_b blocked from clobbering Key");
        assert_eq!(diff_err.len(), 1);
        assert_eq!(diff_err[0].object, "Key");
        assert_eq!(diff_err[0].owner, "agent_a");

        // Owner agent_a can apply cleanly, and agent_b can apply on unleased targets.
        assert!(
            mgr.check_mutation("s1", "agent_a", &diff_targets, diff_excl)
                .is_ok()
        );
        let (unleased_targets, unleased_excl) = extract_mutation_targets(
            METHOD_SOLVE_DIFFERENTIABLE,
            &json!({
                "session": "s1",
                "apply": true,
                "target_image": "ref.png",
                "parameters": [{"kind": "transform", "target": "UnleasedProp"}]
            }),
        )
        .expect("unleased guarded");
        assert!(
            mgr.check_mutation("s1", "agent_b", &unleased_targets, unleased_excl)
                .is_ok()
        );
    }
}
