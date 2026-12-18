//! Zero-dependency UTF-8/ASCII live ANSI terminal dashboard renderer with loss sparklines,
//! progress bars, alert panel, and debug failpoint banner. Works identically on Windows Terminal
//! and Linux SSH sessions.

use std::fmt::Write as _;

use epochfork_core::debug::{json_escape, list_failpoints};
use serde::{Deserialize, Serialize};

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_BOLD_CYAN: &str = "\x1b[1;36m";
const ANSI_BOLD_GREEN: &str = "\x1b[1;32m";
const ANSI_BOLD_YELLOW: &str = "\x1b[1;33m";
const ANSI_BOLD_RED: &str = "\x1b[1;31m";
const ANSI_DIM: &str = "\x1b[2m";

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Live training, checkpointing, and debug state snapshot rendered by both the ANSI TUI
/// and the HTTP `/api/snapshot` endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardSnapshot {
    pub run_id: String,
    pub branch: String,
    pub step: u64,
    pub loss: f64,
    pub grad_norm: f64,
    pub tok_per_sec: f64,
    pub packing_density: f64,
    pub last_ckpt_step: u64,
    pub last_ckpt_stall_ms: f64,
    pub compression_ratio: f64,
    pub recent_alerts: Vec<String>,
    pub active_failpoints: Vec<String>,
}

impl Default for DashboardSnapshot {
    fn default() -> Self {
        Self {
            run_id: "unknown".to_string(),
            branch: "main".to_string(),
            step: 0,
            loss: 0.0,
            grad_norm: 0.0,
            tok_per_sec: 0.0,
            packing_density: 0.0,
            last_ckpt_step: 0,
            last_ckpt_stall_ms: 0.0,
            compression_ratio: 1.0,
            recent_alerts: Vec::new(),
            active_failpoints: Vec::new(),
        }
    }
}

impl DashboardSnapshot {
    /// Refreshes `active_failpoints` from the global `epochfork_core::debug` registry.
    pub fn sync_active_failpoints(&mut self) {
        self.active_failpoints = list_failpoints();
    }

    /// Serializes the snapshot to compact RFC 8259 JSON using `epochfork_core::debug::json_escape`.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        out.push_str("{\"run_id\":\"");
        out.push_str(&json_escape(&self.run_id));
        out.push_str("\",\"branch\":\"");
        out.push_str(&json_escape(&self.branch));
        let _ = write!(
            out,
            "\",\"step\":{},\"loss\":{},\"grad_norm\":{},\"tok_per_sec\":{},\"packing_density\":{},\"last_ckpt_step\":{},\"last_ckpt_stall_ms\":{},\"compression_ratio\":{},\"recent_alerts\":[",
            self.step,
            json_f64(self.loss),
            json_f64(self.grad_norm),
            json_f64(self.tok_per_sec),
            json_f64(self.packing_density),
            self.last_ckpt_step,
            json_f64(self.last_ckpt_stall_ms),
            json_f64(self.compression_ratio),
        );
        for (i, alert) in self.recent_alerts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&json_escape(alert));
            out.push('"');
        }
        out.push_str("],\"active_failpoints\":[");
        for (i, fp) in self.active_failpoints.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&json_escape(fp));
            out.push('"');
        }
        out.push_str("]}");
        out
    }
}

/// Bounded ring buffer of recent loss observations for multi-step TUI sparklines.
#[derive(Debug, Clone)]
pub struct DashboardHistory {
    capacity: usize,
    losses: Vec<f64>,
}

impl DashboardHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            losses: Vec::with_capacity(capacity.min(256)),
        }
    }

    pub fn push_loss(&mut self, loss: f64) {
        if !loss.is_finite() {
            return;
        }
        if self.losses.len() >= self.capacity {
            let overflow = self.losses.len() + 1 - self.capacity;
            self.losses.drain(0..overflow);
        }
        self.losses.push(loss);
    }

    pub fn loss_values(&self) -> &[f64] {
        &self.losses
    }

    pub fn clear(&mut self) {
        self.losses.clear();
    }
}

/// Renders a UTF-8 block sparkline (`▁▂▃▄▅▆▇█`) from finite loss samples.
pub fn render_sparkline(values: &[f64], max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return "-".to_string();
    }
    let start = finite.len().saturating_sub(max_cols);
    let slice = &finite[start..];

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in slice {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }

    let span = max_v - min_v;
    let mut out = String::with_capacity(slice.len() * 3);
    for &v in slice {
        let idx = if span <= f64::EPSILON {
            3usize
        } else {
            let norm = ((v - min_v) / span).clamp(0.0, 1.0);
            (norm * ((SPARK_BLOCKS.len() - 1) as f64)).round() as usize
        };
        out.push(SPARK_BLOCKS[idx.min(SPARK_BLOCKS.len() - 1)]);
    }
    out
}

/// Renders a fixed-width UTF-8 progress bar `[████░░░░]` for `fraction` in `0.0..=1.0`.
pub fn render_progress_bar(fraction: f64, bar_width: usize) -> String {
    let w = bar_width.max(4);
    let clamped = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (clamped * (w as f64)).round() as usize;
    let filled = filled.min(w);
    let empty = w - filled;

    let mut out = String::with_capacity(w * 3 + 2);
    out.push('[');
    for _ in 0..filled {
        out.push('█');
    }
    for _ in 0..empty {
        out.push('░');
    }
    out.push(']');
    out
}

/// Strips ANSI CSI escape sequences (`\x1b[...m`) from a rendered string.
pub fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for seq_ch in chars.by_ref() {
                if ('@'..='~').contains(&seq_ch) {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Renders a crisp zero-dependency ANSI terminal dashboard for `snap` fitted to `width` columns.
pub fn render_ansi_dashboard(snap: &DashboardSnapshot, width: usize) -> String {
    render_ansi_dashboard_with_history(snap, &[snap.loss], width)
}

/// Renders a crisp zero-dependency ANSI terminal dashboard with an explicit multi-step
/// `loss_history` series for the sparkline.
pub fn render_ansi_dashboard_with_history(
    snap: &DashboardSnapshot,
    loss_history: &[f64],
    width: usize,
) -> String {
    let total_width = width.clamp(52, 200);
    let inner_width = total_width - 2;
    let mut out = String::with_capacity(2048);

    // Top border
    push_horizontal_rule(&mut out, '┌', '─', '┐', inner_width);

    // Title header
    let header = format!(
        "{ANSI_BOLD_CYAN}EpochFork Live Telemetry{ANSI_RESET} | run={run} | branch={branch} | step={step}",
        run = snap.run_id,
        branch = snap.branch,
        step = snap.step
    );
    push_boxed_line(&mut out, &header, inner_width);

    // Failpoint banner
    if snap.active_failpoints.is_empty() {
        let banner = format!("{ANSI_BOLD_GREEN}DEBUG FAILPOINTS: none armed{ANSI_RESET}");
        push_boxed_line(&mut out, &banner, inner_width);
    } else {
        let joined = snap.active_failpoints.join(", ");
        let banner = format!(
            "{ANSI_BOLD_RED}[!] ARMED FAILPOINTS ({}): {joined}{ANSI_RESET}",
            snap.active_failpoints.len()
        );
        push_boxed_line(&mut out, &banner, inner_width);
    }

    push_horizontal_rule(&mut out, '├', '─', '┤', inner_width);

    // Training metrics
    let train_title = format!("{ANSI_BOLD_CYAN}TRAINING METRICS{ANSI_RESET}");
    push_boxed_line(&mut out, &train_title, inner_width);

    let metrics_line = format!(
        "Loss: {:.4}   Grad Norm: {:.4}   Throughput: {:.1} tok/s",
        finite_or_zero(snap.loss),
        finite_or_zero(snap.grad_norm),
        finite_or_zero(snap.tok_per_sec)
    );
    push_boxed_line(&mut out, &metrics_line, inner_width);

    let spark_cols = inner_width.saturating_sub(24).clamp(8, 48);
    let spark = render_sparkline(loss_history, spark_cols);
    let spark_line = format!(
        "Loss Sparkline: {ANSI_BOLD_YELLOW}{spark}{ANSI_RESET} (cur {:.4})",
        finite_or_zero(snap.loss)
    );
    push_boxed_line(&mut out, &spark_line, inner_width);

    let density_frac = normalize_ratio_or_pct(snap.packing_density);
    let bar_w = inner_width.saturating_sub(32).clamp(10, 32);
    let pack_bar = render_progress_bar(density_frac, bar_w);
    let pack_line = format!(
        "Packing Density: {ANSI_BOLD_GREEN}{pack_bar}{ANSI_RESET} {:5.1}%",
        density_frac * 100.0
    );
    push_boxed_line(&mut out, &pack_line, inner_width);

    push_horizontal_rule(&mut out, '├', '─', '┤', inner_width);

    // Checkpointing metrics
    let ckpt_title = format!("{ANSI_BOLD_CYAN}CHECKPOINT & COMPRESSION{ANSI_RESET}");
    push_boxed_line(&mut out, &ckpt_title, inner_width);

    let ckpt_line = format!(
        "Last Ckpt Step: {}   Stall: {:.2} ms   Compression: {:.2}x",
        snap.last_ckpt_step,
        finite_or_zero(snap.last_ckpt_stall_ms),
        finite_or_zero(snap.compression_ratio)
    );
    push_boxed_line(&mut out, &ckpt_line, inner_width);

    // Stall budget bar (relative to 100ms soft target)
    let stall_frac = (finite_or_zero(snap.last_ckpt_stall_ms) / 100.0).clamp(0.0, 1.0);
    let stall_color = if stall_frac >= 0.8 {
        ANSI_BOLD_RED
    } else if stall_frac >= 0.4 {
        ANSI_BOLD_YELLOW
    } else {
        ANSI_BOLD_GREEN
    };
    let stall_bar = render_progress_bar(stall_frac, bar_w);
    let stall_line = format!(
        "Ckpt Stall /100ms: {stall_color}{stall_bar}{ANSI_RESET} {:5.1} ms",
        finite_or_zero(snap.last_ckpt_stall_ms)
    );
    push_boxed_line(&mut out, &stall_line, inner_width);

    push_horizontal_rule(&mut out, '├', '─', '┤', inner_width);

    // Alerts panel
    let alerts_title = format!(
        "{ANSI_BOLD_CYAN}RECENT ALERTS ({}){ANSI_RESET}",
        snap.recent_alerts.len()
    );
    push_boxed_line(&mut out, &alerts_title, inner_width);

    if snap.recent_alerts.is_empty() {
        let none_line = format!("{ANSI_DIM}No active watchdog alerts.{ANSI_RESET}");
        push_boxed_line(&mut out, &none_line, inner_width);
    } else {
        let max_alerts = 6usize;
        let start = snap.recent_alerts.len().saturating_sub(max_alerts);
        for alert in &snap.recent_alerts[start..] {
            let line = format!("{ANSI_BOLD_YELLOW}! {alert}{ANSI_RESET}");
            push_boxed_line(&mut out, &line, inner_width);
        }
    }

    // Bottom border
    push_horizontal_rule(&mut out, '└', '─', '┘', inner_width);
    out
}

fn push_horizontal_rule(out: &mut String, left: char, fill: char, right: char, inner_width: usize) {
    out.push(left);
    for _ in 0..inner_width {
        out.push(fill);
    }
    out.push(right);
    out.push('\n');
}

fn push_boxed_line(out: &mut String, content: &str, inner_width: usize) {
    let max_text = inner_width.saturating_sub(2);
    let visible = strip_ansi(content);
    let vis_len = visible.chars().count();

    out.push('│');
    out.push(' ');
    if vis_len <= max_text {
        out.push_str(content);
        let pad = max_text - vis_len;
        for _ in 0..pad {
            out.push(' ');
        }
    } else {
        // Truncate cleanly on visible characters to preserve border alignment.
        let keep = max_text.saturating_sub(1);
        for ch in visible.chars().take(keep) {
            out.push(ch);
        }
        if max_text > 0 {
            out.push('…');
        }
    }
    out.push(' ');
    out.push('│');
    out.push('\n');
}

fn normalize_ratio_or_pct(v: f64) -> f64 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v <= 1.0 {
        v
    } else {
        (v / 100.0).clamp(0.0, 1.0)
    }
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn json_f64(v: f64) -> String {
    if !v.is_finite() || v == 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}
