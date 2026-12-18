//! Universal runtime debugging, deterministic failpoint injection, structured diagnostic ring,
//! backend override (scalar vs. SIMD/CUDA differential debugging), and runtime invariant guards.
//!
//! All controls can be configured either via environment variables at startup or dynamically
//! in tests/operators via the global registry APIs:
//! - `EPOCHFORK_DEBUG=1` or `EPOCHFORK_DEBUG=store,pack,ckpt` (comma-separated subsystem filter)
//! - `EPOCHFORK_BACKEND=auto|scalar|avx2|avx512|cpu` (force fallback code paths for A/B debugging)
//! - `EPOCHFORK_INVARIANT_MODE=strict|warn|off`
//! - `EPOCHFORK_FAILPOINT=<name>=<action>;...` (e.g. `ckpt.before_publish=err:crash`, `io.read=delay_ms:25`)
//! - `EPOCHFORK_DIAG_RING=<capacity>` (default `1024`)

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Controls how expensive runtime invariant assertions behave across all EpochFork crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantMode {
    /// Fail closed with an error whenever an invariant is violated.
    Strict,
    /// Record a diagnostic event and log to stderr, but allow execution to continue.
    WarnOnly,
    /// Skip non-critical runtime invariant checks (hot-path override).
    Off,
}

impl InvariantMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "strict" | "error" | "fail" => Self::Strict,
            "warn" | "warn_only" | "log" => Self::WarnOnly,
            "off" | "none" | "disabled" => Self::Off,
            _ => Self::Strict,
        }
    }
}

/// Forces specific execution backends for differential A/B debugging (e.g., comparing scalar Rust
/// reference outputs against AVX2, AVX-512, ARM64 NEON, or CUDA fatbin kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendOverride {
    Auto,
    ScalarOnly,
    Avx2Only,
    Avx512Only,
    CpuFallback,
}

impl BackendOverride {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" | "scalar_only" => Self::ScalarOnly,
            "avx2" | "avx2_only" => Self::Avx2Only,
            "avx512" | "avx512_only" => Self::Avx512Only,
            "cpu" | "cpu_fallback" | "no_cuda" => Self::CpuFallback,
            _ => Self::Auto,
        }
    }
}

/// Global debug & observability configuration shared across all EpochFork crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugConfig {
    /// Whether stderr debug tracing is enabled globally.
    pub trace_all: bool,
    /// Optional explicit allowlist of subsystem names to trace (e.g. `["store", "ckpt"]`).
    pub trace_subsystems: Vec<String>,
    /// Backend selection override for differential debugging.
    pub backend_override: BackendOverride,
    /// Runtime invariant enforcement policy.
    pub invariant_mode: InvariantMode,
    /// Maximum number of structured events retained in the global diagnostic ring.
    pub diag_ring_capacity: usize,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            trace_all: false,
            trace_subsystems: Vec::new(),
            backend_override: BackendOverride::Auto,
            invariant_mode: InvariantMode::Strict,
            diag_ring_capacity: 1024,
        }
    }
}

impl DebugConfig {
    /// Parses configuration from `EPOCHFORK_*` environment variables (never panics on invalid values).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();

        if let Ok(val) = std::env::var("EPOCHFORK_DEBUG") {
            let trimmed = val.trim();
            if matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "1" | "true" | "all" | "*" | "yes"
            ) {
                cfg.trace_all = true;
            } else if !trimmed.is_empty()
                && !matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "false" | "off")
            {
                cfg.trace_subsystems = trimmed
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
        }

        if let Ok(val) = std::env::var("EPOCHFORK_BACKEND") {
            cfg.backend_override = BackendOverride::parse(&val);
        }

        if let Ok(val) = std::env::var("EPOCHFORK_INVARIANT_MODE") {
            cfg.invariant_mode = InvariantMode::parse(&val);
        }

        if let Ok(val) = std::env::var("EPOCHFORK_DIAG_RING") {
            if let Ok(cap) = val.trim().parse::<usize>() {
                cfg.diag_ring_capacity = cap.clamp(16, 1_000_000);
            }
        }

        cfg
    }

    pub fn traces_subsystem(&self, subsystem: &str) -> bool {
        if self.trace_all {
            return true;
        }
        if self.trace_subsystems.is_empty() {
            return false;
        }
        let lower = subsystem.to_ascii_lowercase();
        self.trace_subsystems.iter().any(|s| s == &lower)
    }
}

/// Fault-injection action triggered when execution reaches a named failpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailpointAction {
    /// Return a deterministic `Err(msg)` from `check_failpoint`.
    Error(String),
    /// Trigger an immediate panic with `msg` (for crash-recovery / unwind testing).
    Panic(String),
    /// Sleep the current thread for `ms` milliseconds (for race/timeout testing).
    DelayMs(u64),
    /// Ignore the first `remaining` hits, then execute `next`.
    CountDown(usize, Box<FailpointAction>),
}

impl FailpointAction {
    /// Parses compact CLI/env action specs:
    /// - `err:<message>`
    /// - `panic:<message>`
    /// - `delay_ms:<u64>`
    /// - `after:<count>:<inner_action>`
    pub fn parse(spec: &str) -> Option<Self> {
        let s = spec.trim();
        if let Some(msg) = s.strip_prefix("err:") {
            return Some(Self::Error(msg.to_string()));
        }
        if let Some(msg) = s.strip_prefix("panic:") {
            return Some(Self::Panic(msg.to_string()));
        }
        if let Some(ms_s) = s.strip_prefix("delay_ms:") {
            let ms = ms_s.trim().parse::<u64>().ok()?;
            return Some(Self::DelayMs(ms));
        }
        if let Some(rest) = s.strip_prefix("after:") {
            let (cnt_s, inner_s) = rest.split_once(':')?;
            let cnt = cnt_s.trim().parse::<usize>().ok()?;
            let inner = Self::parse(inner_s)?;
            return Some(Self::CountDown(cnt, Box::new(inner)));
        }
        None
    }
}

/// Structured event stored in the global diagnostic ring for post-mortem debugging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagEvent {
    pub ts_us: u64,
    pub subsystem: String,
    pub op: String,
    pub detail: String,
    pub ok: bool,
}

fn now_epoch_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

fn global_config_cell() -> &'static Mutex<DebugConfig> {
    static CFG: OnceLock<Mutex<DebugConfig>> = OnceLock::new();
    CFG.get_or_init(|| Mutex::new(DebugConfig::from_env()))
}

fn global_failpoints() -> &'static Mutex<HashMap<String, FailpointAction>> {
    static FP: OnceLock<Mutex<HashMap<String, FailpointAction>>> = OnceLock::new();
    FP.get_or_init(|| {
        let mut map = HashMap::new();
        if let Ok(raw) = std::env::var("EPOCHFORK_FAILPOINT") {
            for entry in raw.split(';') {
                let entry = entry.trim();
                if entry.is_empty() {
                    continue;
                }
                if let Some((name, spec)) = entry.split_once('=') {
                    if let Some(act) = FailpointAction::parse(spec) {
                        map.insert(name.trim().to_string(), act);
                    }
                }
            }
        }
        Mutex::new(map)
    })
}

fn global_diag_ring() -> &'static Mutex<VecDeque<DiagEvent>> {
    static RING: OnceLock<Mutex<VecDeque<DiagEvent>>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(VecDeque::with_capacity(256)))
}

/// Returns a snapshot of the active global `DebugConfig`.
pub fn debug_config() -> DebugConfig {
    global_config_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Overrides the active global `DebugConfig` at runtime (useful in tests & Python debug hooks).
pub fn set_global_debug_config(cfg: DebugConfig) {
    let mut guard = global_config_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = cfg;
}

/// Registers a deterministic failpoint action under `name` (e.g. `"ckpt.write.before_rename"`).
pub fn register_failpoint(name: impl Into<String>, action: FailpointAction) {
    let mut guard = global_failpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.insert(name.into(), action);
}

/// Removes a previously registered failpoint.
pub fn clear_failpoint(name: &str) {
    let mut guard = global_failpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.remove(name);
}

/// Clears all registered failpoints.
pub fn clear_all_failpoints() {
    let mut guard = global_failpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.clear();
}

/// Lists all currently armed failpoint names (sorted for deterministic inspection).
pub fn list_failpoints() -> Vec<String> {
    let guard = global_failpoints()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut keys: Vec<String> = guard.keys().cloned().collect();
    keys.sort();
    keys
}

/// Evaluates failpoint `name`. Fast-path no-op when `name` is not armed.
pub fn check_failpoint(name: &str) -> Result<(), String> {
    let triggered: Option<FailpointAction> = {
        let mut guard = global_failpoints()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match guard.get_mut(name) {
            None => None,
            Some(FailpointAction::CountDown(rem, next)) => {
                if *rem > 0 {
                    *rem -= 1;
                    None
                } else {
                    let act = (**next).clone();
                    guard.insert(name.to_string(), act.clone());
                    Some(act)
                }
            }
            Some(other) => Some(other.clone()),
        }
    };

    let Some(action) = triggered else {
        return Ok(());
    };

    record_event("failpoint", name, format!("triggered: {action:?}"), false);
    match action {
        FailpointAction::Error(msg) => Err(format!("failpoint '{name}': {msg}")),
        FailpointAction::Panic(msg) => panic!("failpoint '{name}': {msg}"),
        FailpointAction::DelayMs(ms) => {
            std::thread::sleep(Duration::from_millis(ms));
            Ok(())
        }
        FailpointAction::CountDown(_, _) => Ok(()),
    }
}

/// Appends a structured diagnostic event to the bounded global ring (and prints to stderr if
/// tracing is enabled for `subsystem`).
pub fn record_event(
    subsystem: impl Into<String>,
    op: impl Into<String>,
    detail: impl Into<String>,
    ok: bool,
) {
    let cfg = debug_config();
    let subsystem = subsystem.into();
    let op = op.into();
    let detail = detail.into();
    let ev = DiagEvent {
        ts_us: now_epoch_us(),
        subsystem: subsystem.clone(),
        op: op.clone(),
        detail: detail.clone(),
        ok,
    };
    if cfg.traces_subsystem(&subsystem) {
        eprintln!(
            "[epochfork::{}][{}] ok={} {}",
            ev.subsystem, ev.op, ev.ok, ev.detail
        );
    }
    let cap = cfg.diag_ring_capacity.max(1);
    let mut ring = global_diag_ring()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    while ring.len() >= cap {
        ring.pop_front();
    }
    ring.push_back(ev);
}

/// Returns a copy of all retained diagnostic events in chronological order.
pub fn snapshot_events() -> Vec<DiagEvent> {
    global_diag_ring()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .cloned()
        .collect()
}

/// Clears all events from the diagnostic ring.
pub fn clear_events() {
    global_diag_ring()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Checks a runtime invariant honoring `DebugConfig::invariant_mode`.
pub fn check_invariant(subsystem: &str, condition: bool, message: &str) -> Result<(), String> {
    if condition {
        return Ok(());
    }
    let cfg = debug_config();
    match cfg.invariant_mode {
        InvariantMode::Off => Ok(()),
        InvariantMode::WarnOnly => {
            record_event(subsystem, "invariant_warn", message, false);
            eprintln!("[epochfork::{subsystem}][INVARIANT WARN] {message}");
            Ok(())
        }
        InvariantMode::Strict => {
            record_event(subsystem, "invariant_violation", message, false);
            Err(format!("invariant violation in '{subsystem}': {message}"))
        }
    }
}

/// Escapes a Rust string as a valid JSON string literal body (without surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Serializes the active `DebugConfig`, armed failpoints, and diagnostic ring to compact JSON
/// with zero external crate dependencies.
pub fn dump_diagnostics_json() -> String {
    let cfg = debug_config();
    let fps = list_failpoints();
    let events = snapshot_events();

    let mut out = String::with_capacity(512 + events.len() * 128);
    out.push_str("{\"backend_override\":\"");
    out.push_str(&format!("{:?}", cfg.backend_override));
    out.push_str("\",\"invariant_mode\":\"");
    out.push_str(&format!("{:?}", cfg.invariant_mode));
    out.push_str("\",\"trace_all\":");
    out.push_str(if cfg.trace_all { "true" } else { "false" });
    out.push_str(",\"armed_failpoints\":[");
    for (i, fp) in fps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(fp));
        out.push('"');
    }
    out.push_str("],\"events\":[");
    for (i, ev) in events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"ts_us\":");
        out.push_str(&ev.ts_us.to_string());
        out.push_str(",\"subsystem\":\"");
        out.push_str(&json_escape(&ev.subsystem));
        out.push_str("\",\"op\":\"");
        out.push_str(&json_escape(&ev.op));
        out.push_str("\",\"detail\":\"");
        out.push_str(&json_escape(&ev.detail));
        out.push_str("\",\"ok\":");
        out.push_str(if ev.ok { "true" } else { "false" });
        out.push('}');
    }
    out.push_str("]}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failpoint_error_countdown_and_clear() {
        let key = "core.test.failpoint_countdown";
        clear_failpoint(key);
        assert!(check_failpoint(key).is_ok());

        register_failpoint(
            key,
            FailpointAction::CountDown(2, Box::new(FailpointAction::Error("boom".into()))),
        );
        assert!(check_failpoint(key).is_ok());
        assert!(check_failpoint(key).is_ok());
        let err = check_failpoint(key).unwrap_err();
        assert!(err.contains("boom"), "got: {err}");

        clear_failpoint(key);
        assert!(check_failpoint(key).is_ok());
    }

    #[test]
    fn failpoint_action_parser_roundtrip() {
        assert_eq!(
            FailpointAction::parse("err:io_fail"),
            Some(FailpointAction::Error("io_fail".into()))
        );
        assert_eq!(
            FailpointAction::parse("delay_ms:15"),
            Some(FailpointAction::DelayMs(15))
        );
        assert_eq!(
            FailpointAction::parse("after:3:err:boom"),
            Some(FailpointAction::CountDown(
                3,
                Box::new(FailpointAction::Error("boom".into()))
            ))
        );
        assert_eq!(FailpointAction::parse("unknown:foo"), None);
    }

    #[test]
    fn diag_ring_and_json_escape() {
        clear_events();
        record_event("core_test", "op\"quote", "line1\nline2\\slash", true);
        let json = dump_diagnostics_json();
        assert!(json.contains("\"subsystem\":\"core_test\""));
        assert!(json.contains("op\\\"quote"));
        assert!(json.contains("line1\\nline2\\\\slash"));
    }

    #[test]
    fn invariant_modes_honored() {
        let orig = debug_config();
        let mut strict = orig.clone();
        strict.invariant_mode = InvariantMode::Strict;
        set_global_debug_config(strict);
        assert!(check_invariant("test", false, "bad").is_err());

        let mut warn = orig.clone();
        warn.invariant_mode = InvariantMode::WarnOnly;
        set_global_debug_config(warn);
        assert!(check_invariant("test", false, "warn_only").is_ok());

        set_global_debug_config(orig);
    }
}
