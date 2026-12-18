//! Async HTTP/1.1 telemetry server built directly on `tokio::net::TcpListener` with graceful
//! `watch::Sender<bool>` shutdown, Prometheus `/metrics`, Kubernetes `/healthz` and `/readyz`,
//! `/api/diagnostics`, `/api/snapshot`, and an embedded Web Forensic Explorer UI at `/`.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use epochfork_core::debug::{check_failpoint, dump_diagnostics_json, json_escape, record_event};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::metrics::MetricsRegistry;
use crate::tui::DashboardSnapshot;
use crate::TelemetryError;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Configuration for the embedded EpochFork HTTP/1.1 telemetry server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryServerConfig {
    pub bind_addr: String,
    pub enable_explorer_ui: bool,
    pub enable_diag_endpoint: bool,
}

impl Default for TelemetryServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:9090".to_string(),
            enable_explorer_ui: true,
            enable_diag_endpoint: true,
        }
    }
}

impl TelemetryServerConfig {
    /// Validates that `bind_addr` is a non-empty valid `SocketAddr`.
    pub fn validate(&self) -> Result<(), TelemetryError> {
        let trimmed = self.bind_addr.trim();
        if trimmed.is_empty() {
            return Err(TelemetryError::InvalidConfig(
                "telemetry server bind_addr must not be empty".to_string(),
            ));
        }
        trimmed.parse::<SocketAddr>().map_err(|e| {
            TelemetryError::InvalidConfig(format!(
                "invalid telemetry server bind_addr '{}': {e}",
                self.bind_addr
            ))
        })?;
        Ok(())
    }
}

/// Structured HTTP/1.1 response produced by `TelemetryServer::dispatch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status_code: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn new(
        status_code: u16,
        reason: &'static str,
        content_type: &'static str,
        body: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            status_code,
            reason,
            content_type,
            body: body.into(),
        }
    }

    /// Serializes this response into valid HTTP/1.1 wire bytes.
    pub fn to_http1_bytes(&self, head_only: bool) -> Vec<u8> {
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            self.status_code,
            self.reason,
            self.content_type,
            self.body.len()
        );
        let mut out = Vec::with_capacity(
            header.len() + if head_only { 0 } else { self.body.len() },
        );
        out.extend_from_slice(header.as_bytes());
        if !head_only {
            out.extend_from_slice(&self.body);
        }
        out
    }
}

struct TelemetryState {
    config: TelemetryServerConfig,
    registry: Arc<MetricsRegistry>,
    ready: Arc<AtomicBool>,
    snapshot: RwLock<DashboardSnapshot>,
}

/// Async HTTP/1.1 telemetry server serving Prometheus metrics, health/readiness probes,
/// live snapshot & diagnostics JSON, and the embedded Web Forensic Explorer UI.
pub struct TelemetryServer {
    state: Arc<TelemetryState>,
}

impl TelemetryServer {
    /// Creates a new `TelemetryServer` after validating `config`.
    /// Readiness defaults to `true` and can be toggled at any time via `set_ready`.
    pub fn new(
        config: TelemetryServerConfig,
        registry: Arc<MetricsRegistry>,
    ) -> Result<Self, TelemetryError> {
        config.validate()?;
        Ok(Self {
            state: Arc::new(TelemetryState {
                config,
                registry,
                ready: Arc::new(AtomicBool::new(true)),
                snapshot: RwLock::new(DashboardSnapshot::default()),
            }),
        })
    }

    pub fn config(&self) -> &TelemetryServerConfig {
        &self.state.config
    }

    pub fn registry(&self) -> Arc<MetricsRegistry> {
        Arc::clone(&self.state.registry)
    }

    pub fn ready_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.state.ready)
    }

    pub fn set_ready(&self, ready: bool) {
        self.state.ready.store(ready, Ordering::Release);
    }

    pub fn is_ready(&self) -> bool {
        self.state.ready.load(Ordering::Acquire)
    }

    pub fn update_snapshot(&self, snapshot: DashboardSnapshot) {
        let mut guard = self
            .state
            .snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = snapshot;
    }

    pub fn snapshot(&self) -> DashboardSnapshot {
        self.state
            .snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Pure request dispatcher that evaluates failpoint `"telemetry.http.serve"` and routes
    /// HTTP methods/paths without opening sockets (useful for deterministic zero-network tests).
    pub fn dispatch(&self, method: &str, target: &str) -> HttpResponse {
        dispatch_request(&self.state, method, target)
    }

    /// Binds `TcpListener` on `config.bind_addr`, spawns the async accept loop with a
    /// graceful `watch::Sender<bool>` shutdown channel, and returns a running handle.
    pub async fn start(&self) -> Result<TelemetryServerHandle, TelemetryError> {
        let listener = TcpListener::bind(&self.state.config.bind_addr).await?;
        let local_addr = listener.local_addr()?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state = Arc::clone(&self.state);

        record_event(
            "telemetry",
            "http_start",
            format!("listening on {local_addr}"),
            true,
        );

        let join_handle = tokio::spawn(async move {
            accept_loop(listener, state, shutdown_rx).await;
        });

        Ok(TelemetryServerHandle {
            local_addr,
            shutdown_tx,
            join_handle,
            state: Arc::clone(&self.state),
        })
    }

    /// Runs the HTTP server in the current task until `shutdown_rx` receives `true` (or closes).
    pub async fn serve_with_shutdown(
        &self,
        shutdown_rx: watch::Receiver<bool>,
    ) -> Result<(), TelemetryError> {
        let listener = TcpListener::bind(&self.state.config.bind_addr).await?;
        let local_addr = listener.local_addr()?;
        record_event(
            "telemetry",
            "http_start",
            format!("listening on {local_addr}"),
            true,
        );
        accept_loop(listener, Arc::clone(&self.state), shutdown_rx).await;
        Ok(())
    }
}

/// Handle to a running background `TelemetryServer` supporting graceful shutdown and live updates.
pub struct TelemetryServerHandle {
    local_addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    join_handle: JoinHandle<()>,
    state: Arc<TelemetryState>,
}

impl TelemetryServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns a clone of the `watch::Sender<bool>` shutdown channel (send `true` to stop).
    pub fn shutdown_sender(&self) -> watch::Sender<bool> {
        self.shutdown_tx.clone()
    }

    pub fn set_ready(&self, ready: bool) {
        self.state.ready.store(ready, Ordering::Release);
    }

    pub fn update_snapshot(&self, snapshot: DashboardSnapshot) {
        let mut guard = self
            .state
            .snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = snapshot;
    }

    /// Signals graceful shutdown via `watch::Sender<bool>` and awaits accept loop completion.
    pub async fn shutdown(self) -> Result<(), TelemetryError> {
        let _ = self.shutdown_tx.send(true);
        self.join_handle.await.map_err(|e| {
            TelemetryError::Io(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("telemetry server task join error: {e}"),
            ))
        })?;
        record_event(
            "telemetry",
            "http_stop",
            format!("stopped server on {}", self.local_addr),
            true,
        );
        Ok(())
    }
}

async fn accept_loop(
    listener: TcpListener,
    state: Arc<TelemetryState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _peer)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            let _ = handle_connection(stream, st).await;
                        });
                    }
                    Err(err) => {
                        record_event("telemetry", "http_accept_err", err.to_string(), false);
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }
            }
        }
    }
}

async fn handle_connection(
    mut stream: TcpStream,
    state: Arc<TelemetryState>,
) -> std::io::Result<()> {
    let head = match tokio::time::timeout(READ_TIMEOUT, read_http_head(&mut stream)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) | Err(_) => return Ok(()),
    };
    if head.is_empty() {
        return Ok(());
    }

    let req_str = String::from_utf8_lossy(&head);
    let first_line = req_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let Some(method) = parts.next() else {
        let resp = HttpResponse::new(
            400,
            "Bad Request",
            "application/json; charset=utf-8",
            "{\"error\":\"malformed_request\"}",
        );
        stream.write_all(&resp.to_http1_bytes(false)).await?;
        stream.shutdown().await?;
        return Ok(());
    };
    let Some(target) = parts.next() else {
        let resp = HttpResponse::new(
            400,
            "Bad Request",
            "application/json; charset=utf-8",
            "{\"error\":\"malformed_request\"}",
        );
        stream.write_all(&resp.to_http1_bytes(false)).await?;
        stream.shutdown().await?;
        return Ok(());
    };

    let head_only = method.eq_ignore_ascii_case("HEAD");
    let resp = dispatch_request(&state, method, target);
    stream.write_all(&resp.to_http1_bytes(head_only)).await?;
    stream.flush().await?;
    let _ = stream.shutdown().await;
    Ok(())
}

async fn read_http_head(stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let remaining = MAX_HEADER_BYTES.saturating_sub(buf.len());
        let to_copy = n.min(remaining);
        buf.extend_from_slice(&chunk[..to_copy]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= MAX_HEADER_BYTES {
            break;
        }
    }
    Ok(buf)
}

fn dispatch_request(state: &TelemetryState, method: &str, target: &str) -> HttpResponse {
    if let Err(err_msg) = check_failpoint("telemetry.http.serve") {
        record_event(
            "telemetry",
            "http_serve_failpoint",
            format!("method={method} target={target} err={err_msg}"),
            false,
        );
        let body = format!("{{\"error\":\"{}\"}}", json_escape(&err_msg));
        return HttpResponse::new(
            500,
            "Internal Server Error",
            "application/json; charset=utf-8",
            body,
        );
    }

    if !(method.eq_ignore_ascii_case("GET") || method.eq_ignore_ascii_case("HEAD")) {
        return HttpResponse::new(
            405,
            "Method Not Allowed",
            "application/json; charset=utf-8",
            "{\"error\":\"method_not_allowed\"}",
        );
    }

    let path = target.split('?').next().unwrap_or(target);
    match path {
        "/metrics" => {
            let text = state.registry.render_prometheus_text();
            HttpResponse::new(
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                text,
            )
        }
        "/healthz" => HttpResponse::new(
            200,
            "OK",
            "application/json; charset=utf-8",
            "{\"status\":\"ok\"}",
        ),
        "/readyz" => {
            if state.ready.load(Ordering::Acquire) {
                HttpResponse::new(
                    200,
                    "OK",
                    "application/json; charset=utf-8",
                    "{\"status\":\"ready\"}",
                )
            } else {
                HttpResponse::new(
                    503,
                    "Service Unavailable",
                    "application/json; charset=utf-8",
                    "{\"status\":\"not_ready\"}",
                )
            }
        }
        "/api/diagnostics" => {
            if !state.config.enable_diag_endpoint {
                return HttpResponse::new(
                    404,
                    "Not Found",
                    "application/json; charset=utf-8",
                    "{\"error\":\"diagnostics_disabled\"}",
                );
            }
            let json = dump_diagnostics_json();
            HttpResponse::new(200, "OK", "application/json; charset=utf-8", json)
        }
        "/api/snapshot" => {
            let snap_json = state
                .snapshot
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .to_json();
            HttpResponse::new(200, "OK", "application/json; charset=utf-8", snap_json)
        }
        "/" | "/index.html" => {
            if !state.config.enable_explorer_ui {
                return HttpResponse::new(
                    404,
                    "Not Found",
                    "text/plain; charset=utf-8",
                    "explorer UI disabled",
                );
            }
            HttpResponse::new(
                200,
                "OK",
                "text/html; charset=utf-8",
                EXPLORER_HTML,
            )
        }
        _ => HttpResponse::new(
            404,
            "Not Found",
            "application/json; charset=utf-8",
            "{\"error\":\"not_found\"}",
        ),
    }
}

const EXPLORER_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EpochFork Web Forensic Explorer</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: #0d1117; color: #e6edf3; margin: 0; padding: 20px; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #30363d; padding-bottom: 12px; margin-bottom: 16px; }
  h1 { font-size: 18px; margin: 0; color: #58a6ff; }
  nav a { color: #79c0ff; margin-left: 14px; text-decoration: none; font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px; }
  .label { font-size: 11px; color: #8b949e; text-transform: uppercase; }
  .value { font-size: 20px; font-weight: bold; margin-top: 4px; color: #f0f6fc; }
  .banner { padding: 10px 12px; border-radius: 6px; margin-bottom: 16px; border: 1px solid #30363d; background: #161b22; font-size: 13px; }
  .banner.warn { border-color: #f85149; color: #ff7b72; }
  .panel { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px; margin-bottom: 16px; }
  .panel h2 { font-size: 14px; margin: 0 0 10px 0; color: #58a6ff; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #21262d; }
  th { color: #8b949e; }
  .ok { color: #3fb950; }
  .err { color: #f85149; }
  button { background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 4px; padding: 4px 10px; cursor: pointer; font-family: inherit; }
</style>
</head>
<body>
<header>
  <h1>EpochFork Web Forensic Explorer</h1>
  <nav>
    <a href="/metrics">/metrics</a>
    <a href="/healthz">/healthz</a>
    <a href="/readyz">/readyz</a>
    <a href="/api/snapshot">/api/snapshot</a>
    <a href="/api/diagnostics">/api/diagnostics</a>
    <button id="refresh-btn" type="button">Refresh</button>
  </nav>
</header>
<div id="fp-banner" class="banner">Failpoints: checking...</div>
<section class="grid">
  <div class="card"><div class="label">Run / Branch</div><div class="value" id="run-branch">-</div></div>
  <div class="card"><div class="label">Step</div><div class="value" id="step">0</div></div>
  <div class="card"><div class="label">Loss</div><div class="value" id="loss">0.0000</div></div>
  <div class="card"><div class="label">Grad Norm</div><div class="value" id="grad-norm">0.0000</div></div>
  <div class="card"><div class="label">Tokens / Sec</div><div class="value" id="tok-sec">0</div></div>
  <div class="card"><div class="label">Packing Density</div><div class="value" id="packing">0%</div></div>
  <div class="card"><div class="label">Last Ckpt Step</div><div class="value" id="ckpt-step">0</div></div>
  <div class="card"><div class="label">Ckpt Stall / Ratio</div><div class="value" id="ckpt-stall">0 ms / 1.0x</div></div>
</section>
<section class="panel">
  <h2>Recent Watchdog Alerts</h2>
  <ul id="alerts-list"><li>None</li></ul>
</section>
<section class="panel">
  <h2>Diagnostic Ring Events</h2>
  <table>
    <thead><tr><th>ts_us</th><th>subsystem</th><th>op</th><th>ok</th><th>detail</th></tr></thead>
    <tbody id="diag-tbody"></tbody>
  </table>
</section>
<script>
async function pollTelemetry() {
  try {
    const [snapRes, diagRes] = await Promise.all([
      fetch('/api/snapshot'),
      fetch('/api/diagnostics')
    ]);
    if (snapRes.ok) {
      const s = await snapRes.json();
      document.getElementById('run-branch').textContent = s.run_id + ' / ' + s.branch;
      document.getElementById('step').textContent = String(s.step);
      document.getElementById('loss').textContent = Number(s.loss).toFixed(4);
      document.getElementById('grad-norm').textContent = Number(s.grad_norm).toFixed(4);
      document.getElementById('tok-sec').textContent = Number(s.tok_per_sec).toFixed(1);
      const pct = s.packing_density <= 1.0 ? s.packing_density * 100.0 : s.packing_density;
      document.getElementById('packing').textContent = Number(pct).toFixed(1) + '%';
      document.getElementById('ckpt-step').textContent = String(s.last_ckpt_step);
      document.getElementById('ckpt-stall').textContent = Number(s.last_ckpt_stall_ms).toFixed(2) + ' ms / ' + Number(s.compression_ratio).toFixed(2) + 'x';
      const ul = document.getElementById('alerts-list');
      ul.textContent = '';
      if (!s.recent_alerts || s.recent_alerts.length === 0) {
        const li = document.createElement('li');
        li.textContent = 'No active watchdog alerts.';
        ul.appendChild(li);
      } else {
        for (const alert of s.recent_alerts) {
          const li = document.createElement('li');
          li.textContent = alert;
          ul.appendChild(li);
        }
      }
    }
    if (diagRes.ok) {
      const d = await diagRes.json();
      const banner = document.getElementById('fp-banner');
      const fps = d.armed_failpoints || [];
      if (fps.length > 0) {
        banner.className = 'banner warn';
        banner.textContent = 'ARMED FAILPOINTS (' + fps.length + '): ' + fps.join(', ');
      } else {
        banner.className = 'banner';
        banner.textContent = 'Debug Config: backend=' + d.backend_override + ', invariant_mode=' + d.invariant_mode + ', armed_failpoints=0';
      }
      const tbody = document.getElementById('diag-tbody');
      tbody.textContent = '';
      const events = (d.events || []).slice(-50).reverse();
      for (const ev of events) {
        const tr = document.createElement('tr');
        for (const val of [ev.ts_us, ev.subsystem, ev.op, ev.ok ? 'true' : 'false', ev.detail]) {
          const td = document.createElement('td');
          td.textContent = String(val);
          if (val === 'true') td.className = 'ok';
          if (val === 'false') td.className = 'err';
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
    }
  } catch (err) {
    console.error('EpochFork telemetry poll error:', err);
  }
}
document.getElementById('refresh-btn').addEventListener('click', pollTelemetry);
pollTelemetry();
setInterval(pollTelemetry, 2000);
</script>
</body>
</html>
"#;
