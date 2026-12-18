//! EpochFork observability, lock-free Prometheus metrics, pure-Rust OTLP/HTTP JSON export,
//! zero-dependency ANSI TUI dashboard, and async HTTP/1.1 telemetry & Web Forensic Explorer server.

pub mod http;
pub mod metrics;
pub mod otlp;
pub mod tui;

use thiserror::Error;

/// Unified error type for all `epochfork-telemetry` operations.
#[derive(Debug, Error)]
pub enum TelemetryError {
    #[error("invalid telemetry configuration: {0}")]
    InvalidConfig(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("metric error: {0}")]
    Metric(String),
    #[error("otlp export error: {0}")]
    OtlpExport(String),
    #[error("http server io error: {0}")]
    Io(#[from] std::io::Error),
}

pub use http::{HttpResponse, TelemetryServer, TelemetryServerConfig, TelemetryServerHandle};
pub use metrics::{
    Counter, CounterFamilySnapshot, Gauge, GaugeFamilySnapshot, Histogram,
    HistogramFamilySnapshot, HistogramSnapshot, MetricKind, MetricsRegistry, MetricsSnapshot,
};
pub use otlp::{
    HttpOtlpSink, InMemoryOtlpSink, OtlpConfig, OtlpJsonExporter, OtlpPayloadKind, OtlpSink,
    RecordedOtlpPayload, TraceSpan,
};
pub use tui::{
    render_ansi_dashboard, render_ansi_dashboard_with_history, render_progress_bar,
    render_sparkline, strip_ansi, DashboardHistory, DashboardSnapshot,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, OnceLock};
    use std::thread;

    use epochfork_core::debug::{
        clear_failpoint, record_event, register_failpoint, FailpointAction,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    /// Serializes async HTTP tests that touch the global `"telemetry.http.serve"` failpoint
    /// without holding a blocking `std::sync::MutexGuard` across `.await` points.
    async fn http_failpoint_guard() -> tokio::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(())).lock().await
    }

    #[test]
    fn atomic_counter_gauge_histogram_and_concurrency() {
        let counter = Arc::new(Counter::new());
        let gauge = Arc::new(Gauge::new());
        let hist = Arc::new(Histogram::new(vec![1.0, 5.0, 10.0]).unwrap());

        let mut handles = Vec::new();
        for tid in 0..4u64 {
            let c = Arc::clone(&counter);
            let g = Arc::clone(&gauge);
            let h = Arc::clone(&hist);
            handles.push(thread::spawn(move || {
                for i in 0..250u64 {
                    c.inc();
                    if tid % 2 == 0 {
                        g.inc();
                    } else {
                        g.dec();
                    }
                    let obs = match i % 4 {
                        0 => 0.5,
                        1 => 3.0,
                        2 => 8.0,
                        _ => 20.0,
                    };
                    h.observe(obs);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(counter.get(), 1000);
        assert_eq!(gauge.get(), 0);
        gauge.set(42);
        assert_eq!(gauge.add(8), 50);
        assert_eq!(gauge.sub(12), 38);

        let snap = hist.snapshot();
        assert_eq!(snap.count, 1000);
        // Non-cumulative per-bucket counts: 252, 252, 248, 248 (since 250 = 62*4 + 2)
        assert_eq!(snap.bucket_counts, vec![252, 252, 248, 248]);
        assert_eq!(snap.cumulative_counts, vec![252, 504, 752]);
        let expected_sum = 252.0 * 0.5 + 252.0 * 3.0 + 248.0 * 8.0 + 248.0 * 20.0;
        assert!((snap.sum - expected_sum).abs() < 1e-6);

        // Non-finite values must not corrupt histogram
        hist.observe(f64::NAN);
        hist.observe(f64::INFINITY);
        assert_eq!(hist.count(), 1000);

        // Invalid bucket bounds rejected
        assert!(Histogram::new(vec![]).is_err());
        assert!(Histogram::new(vec![5.0, 5.0]).is_err());
        assert!(Histogram::new(vec![10.0, 2.0]).is_err());
        assert!(Histogram::new(vec![1.0, f64::NAN]).is_err());
    }

    #[test]
    fn prometheus_text_format_standard_metrics_and_label_escaping() {
        let reg = MetricsRegistry::new();

        reg.tokens_per_sec().set(145_000);
        reg.packing_density_pct().set(94);
        reg.ckpt_stall_ms().observe(4.25);
        reg.ckpt_stall_ms().observe(12.5);
        reg.ckpt_compression_ratio().observe(2.8);
        reg.wal_append_us().observe(45.0);
        reg.hub_bytes_tx().inc_by(1_048_576);
        reg.hub_bytes_rx().inc_by(524_288);
        reg.watchdog_alerts_total().inc_by(3);

        // Labeled custom counter with characters that must be Prometheus-escaped
        let custom = reg
            .register_counter(
                "custom_events_total",
                "Line1\\path\nLine2",
                &[("stage", "pack\"v2\\fast\n0"), ("rank", "0")],
            )
            .unwrap();
        custom.inc_by(7);

        // Type conflict and reserved label checks
        assert!(reg.gauge("hub_bytes_tx", &[]).is_err());
        assert!(reg
            .histogram("bad_hist", &[("le", "1.0")], vec![1.0, 2.0])
            .is_err());
        assert!(reg.counter("123_invalid", &[]).is_err());

        let text = reg.render_prometheus_text();

        // Standard EpochFork metrics must all appear with valid HELP and TYPE lines
        for (name, ty) in [
            ("tokens_per_sec", "gauge"),
            ("packing_density_pct", "gauge"),
            ("ckpt_stall_ms", "histogram"),
            ("ckpt_compression_ratio", "histogram"),
            ("wal_append_us", "histogram"),
            ("hub_bytes_tx", "counter"),
            ("hub_bytes_rx", "counter"),
            ("watchdog_alerts_total", "counter"),
        ] {
            assert!(
                text.contains(&format!("# HELP {name} ")),
                "missing HELP for {name}:\n{text}"
            );
            assert!(
                text.contains(&format!("# TYPE {name} {ty}")),
                "missing TYPE for {name}:\n{text}"
            );
        }

        assert!(text.contains("tokens_per_sec 145000\n"));
        assert!(text.contains("packing_density_pct 94\n"));
        assert!(text.contains("hub_bytes_tx 1048576\n"));
        assert!(text.contains("hub_bytes_rx 524288\n"));
        assert!(text.contains("watchdog_alerts_total 3\n"));
        assert!(text.contains("ckpt_stall_ms_bucket{le=\"5\"} 1\n"));
        assert!(text.contains("ckpt_stall_ms_bucket{le=\"25\"} 2\n"));
        assert!(text.contains("ckpt_stall_ms_bucket{le=\"+Inf\"} 2\n"));
        assert!(text.contains("ckpt_stall_ms_sum 16.75\n"));
        assert!(text.contains("ckpt_stall_ms_count 2\n"));

        // Verify Prometheus escaping of HELP and label values (sorted by key: rank, stage)
        assert!(text.contains("# HELP custom_events_total Line1\\\\path\\nLine2\n"));
        assert!(text.contains(
            "custom_events_total{rank=\"0\",stage=\"pack\\\"v2\\\\fast\\n0\"} 7\n"
        ));
    }

    #[test]
    fn otlp_config_validation_and_json_export_spans_and_metrics() {
        clear_failpoint("telemetry.otlp.export");

        let mut bad_cfg = OtlpConfig::default();
        bad_cfg.service_name = "   ".to_string();
        assert!(bad_cfg.validate().is_err());

        let mut bad_url = OtlpConfig::default();
        bad_url.enabled = true;
        bad_url.endpoint_url = "ftp://invalid".to_string();
        assert!(bad_url.validate().is_err());

        let mut bad_interval = OtlpConfig::default();
        bad_interval.flush_interval_ms = 0;
        assert!(bad_interval.validate().is_err());

        // Disabled exporter returns Ok(0) without sending
        let disabled_cfg = OtlpConfig::default();
        assert!(disabled_cfg.validate().is_ok());
        let (disabled_exp, disabled_sink) = OtlpJsonExporter::in_memory(disabled_cfg).unwrap();
        let reg = MetricsRegistry::new();
        assert_eq!(disabled_exp.export_metrics(&reg, 1_700_000_000_000).unwrap(), 0);
        assert!(disabled_sink.is_empty());

        // Enabled exporter with in-memory sink
        let cfg = OtlpConfig {
            service_name: "epochfork-trainer".to_string(),
            endpoint_url: "http://127.0.0.1:4318".to_string(),
            flush_interval_ms: 1_000,
            enabled: true,
        };
        let (exporter, sink) = OtlpJsonExporter::in_memory(cfg).unwrap();
        let exporter = exporter.with_resource_attr("cluster", "h100-pod\"1");

        let spans = vec![
            TraceSpan {
                trace_id: "0123456789abcdef0123456789abcdef".to_string(),
                span_id: "0123456789abcdef".to_string(),
                parent_span_id: None,
                name: "ckpt.save".to_string(),
                start_ns: 1_000_000,
                end_ns: 2_500_000,
                ok: true,
                attrs: vec![("branch".to_string(), "main\\v2".to_string())],
            },
            TraceSpan {
                trace_id: "0123456789abcdef0123456789abcdef".to_string(),
                span_id: "fedcba9876543210".to_string(),
                parent_span_id: Some("0123456789abcdef".to_string()),
                name: "ckpt.delta_encode".to_string(),
                start_ns: 1_100_000,
                end_ns: 1_900_000,
                ok: false,
                attrs: vec![("err".to_string(), "disk\nfull".to_string())],
            },
        ];
        assert_eq!(spans[0].duration_ns(), 1_500_000);
        assert_eq!(exporter.export_spans(&spans).unwrap(), 2);

        reg.tokens_per_sec().set(98_765);
        reg.hub_bytes_tx().inc_by(4096);
        reg.ckpt_stall_ms().observe(3.5);
        let families_exported = exporter.export_metrics(&reg, 1_700_000_000_000_000_000).unwrap();
        assert_eq!(families_exported, 8);

        let recorded = sink.recorded();
        assert_eq!(recorded.len(), 2);

        // Verify trace payload
        assert_eq!(recorded[0].kind, OtlpPayloadKind::Traces);
        let trace_json = &recorded[0].payload;
        assert!(trace_json.contains("\"resourceSpans\""));
        assert!(trace_json.contains("\"service.name\""));
        assert!(trace_json.contains("epochfork-trainer"));
        assert!(trace_json.contains("h100-pod\\\"1"));
        assert!(trace_json.contains("\"traceId\":\"0123456789abcdef0123456789abcdef\""));
        assert!(trace_json.contains("\"parentSpanId\":\"0123456789abcdef\""));
        assert!(trace_json.contains("\"startTimeUnixNano\":\"1000000\""));
        assert!(trace_json.contains("\"status\":{\"code\":1}"));
        assert!(trace_json.contains("\"status\":{\"code\":2}"));
        assert!(trace_json.contains("main\\\\v2"));
        assert!(trace_json.contains("disk\\nfull"));

        // Verify metrics payload
        assert_eq!(recorded[1].kind, OtlpPayloadKind::Metrics);
        let metric_json = &recorded[1].payload;
        assert!(metric_json.contains("\"resourceMetrics\""));
        assert!(metric_json.contains("\"name\":\"tokens_per_sec\""));
        assert!(metric_json.contains("\"asInt\":\"98765\""));
        assert!(metric_json.contains("\"name\":\"hub_bytes_tx\""));
        assert!(metric_json.contains("\"asInt\":\"4096\""));
        assert!(metric_json.contains("\"name\":\"ckpt_stall_ms\""));
        assert!(metric_json.contains("\"explicitBounds\":[0.5,1,2.5,5"));
        assert!(metric_json.contains("\"sum\":3.5"));

        // Verify failpoint injection on OTLP export
        register_failpoint(
            "telemetry.otlp.export",
            FailpointAction::Error("simulated_otlp_drop".to_string()),
        );
        let fp_res = exporter.export_spans(&spans);
        clear_failpoint("telemetry.otlp.export");
        assert!(matches!(fp_res, Err(TelemetryError::Failpoint(msg)) if msg.contains("simulated_otlp_drop")));
    }

    #[test]
    fn ansi_dashboard_rendering_sparkline_alerts_and_failpoints() {
        let spark = render_sparkline(&[4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0], 16);
        assert_eq!(spark.chars().count(), 7);
        assert_eq!(spark.chars().next(), Some('█'));
        assert_eq!(spark.chars().last(), Some('▁'));

        let bar = render_progress_bar(0.5, 10);
        assert_eq!(bar, "[█████░░░░░]");

        let mut history = DashboardHistory::new(4);
        for v in [3.2, 2.9, 2.4, 2.1, 1.85] {
            history.push_loss(v);
        }
        assert_eq!(history.loss_values(), &[2.9, 2.4, 2.1, 1.85]);

        let snap = DashboardSnapshot {
            run_id: "run_llama70b".to_string(),
            branch: "exp_lr_warmup".to_string(),
            step: 12_450,
            loss: 1.8523,
            grad_norm: 0.6412,
            tok_per_sec: 215_430.5,
            packing_density: 0.962,
            last_ckpt_step: 12_000,
            last_ckpt_stall_ms: 8.42,
            compression_ratio: 3.15,
            recent_alerts: vec![
                "rank=3 transient grad spike (1.92)".to_string(),
                "ckpt delta ratio > 3.0x".to_string(),
            ],
            active_failpoints: vec!["telemetry.http.serve".to_string()],
        };

        let rendered = render_ansi_dashboard_with_history(&snap, history.loss_values(), 88);
        let plain = strip_ansi(&rendered);

        assert!(plain.contains("EpochFork Live Telemetry"));
        assert!(plain.contains("run_llama70b"));
        assert!(plain.contains("exp_lr_warmup"));
        assert!(plain.contains("12450"));
        assert!(plain.contains("ARMED FAILPOINTS (1): telemetry.http.serve"));
        assert!(plain.contains("96.2%"));
        assert!(plain.contains("3.15x"));
        assert!(plain.contains("rank=3 transient grad spike"));

        // Every line must have uniform character width (88 columns)
        for line in plain.lines() {
            assert_eq!(
                line.chars().count(),
                88,
                "dashboard line width mismatch: {line:?}"
            );
        }

        // Single-snapshot entrypoint also renders cleanly
        let single = render_ansi_dashboard(&snap, 80);
        assert!(strip_ansi(&single).contains("Loss Sparkline:"));

        // JSON serialization escapes strings cleanly
        let json = snap.to_json();
        assert!(json.contains("\"run_id\":\"run_llama70b\""));
        assert!(json.contains("\"step\":12450"));
        assert!(json.contains("\"active_failpoints\":[\"telemetry.http.serve\"]"));
    }

    async fn http_get(addr: std::net::SocketAddr, method: &str, path: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8_lossy(&raw).to_string();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status_code = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        (status_code, head.to_string(), body.to_string())
    }

    #[tokio::test]
    async fn live_loopback_http_server_endpoints_and_failpoint() {
        let _guard = http_failpoint_guard().await;
        clear_failpoint("telemetry.http.serve");

        let reg = Arc::new(MetricsRegistry::new());
        reg.tokens_per_sec().set(123_456);
        reg.hub_bytes_tx().inc_by(8192);
        reg.ckpt_stall_ms().observe(6.5);

        record_event("telemetry_test", "boot", "loopback server test", true);

        let cfg = TelemetryServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            enable_explorer_ui: true,
            enable_diag_endpoint: true,
        };
        let server = TelemetryServer::new(cfg, Arc::clone(&reg)).unwrap();
        server.update_snapshot(DashboardSnapshot {
            run_id: "live_run_01".to_string(),
            branch: "main".to_string(),
            step: 500,
            loss: 2.125,
            grad_norm: 0.45,
            tok_per_sec: 123_456.0,
            packing_density: 0.91,
            last_ckpt_step: 400,
            last_ckpt_stall_ms: 6.5,
            compression_ratio: 2.6,
            recent_alerts: vec!["watchdog nominal".to_string()],
            active_failpoints: Vec::new(),
        });

        let handle = server.start().await.unwrap();
        let addr = handle.local_addr();

        // 1. GET /metrics
        let (code, head, body) = http_get(addr, "GET", "/metrics").await;
        assert_eq!(code, 200);
        assert!(head.contains("text/plain; version=0.0.4"));
        assert!(body.contains("tokens_per_sec 123456"));
        assert!(body.contains("hub_bytes_tx 8192"));
        assert!(body.contains("ckpt_stall_ms_count 1"));

        // 2. GET /healthz
        let (code, _head, body) = http_get(addr, "GET", "/healthz").await;
        assert_eq!(code, 200);
        assert_eq!(body, "{\"status\":\"ok\"}");

        // 3. GET /readyz (200 -> 503 -> 200 via AtomicBool)
        let (code, _head, body) = http_get(addr, "GET", "/readyz").await;
        assert_eq!(code, 200);
        assert!(body.contains("ready"));

        handle.set_ready(false);
        let (code, _head, body) = http_get(addr, "GET", "/readyz").await;
        assert_eq!(code, 503);
        assert!(body.contains("not_ready"));

        handle.set_ready(true);
        let (code, _head, _body) = http_get(addr, "GET", "/readyz").await;
        assert_eq!(code, 200);

        // 4. GET /api/diagnostics
        let (code, _head, body) = http_get(addr, "GET", "/api/diagnostics").await;
        assert_eq!(code, 200);
        assert!(body.contains("\"backend_override\""));
        assert!(body.contains("telemetry_test"));

        // 5. GET /api/snapshot
        let (code, _head, body) = http_get(addr, "GET", "/api/snapshot").await;
        assert_eq!(code, 200);
        assert!(body.contains("\"run_id\":\"live_run_01\""));
        assert!(body.contains("\"step\":500"));

        // 6. GET / (Web Forensic Explorer HTML)
        let (code, head, body) = http_get(addr, "GET", "/").await;
        assert_eq!(code, 200);
        assert!(head.contains("text/html"));
        assert!(body.contains("EpochFork Web Forensic Explorer"));
        assert!(body.contains("/api/snapshot"));
        assert!(body.contains("/api/diagnostics"));

        // 7. Unknown path -> 404; unsupported method -> 405
        let (code, _head, _body) = http_get(addr, "GET", "/does-not-exist").await;
        assert_eq!(code, 404);
        let (code, _head, _body) = http_get(addr, "POST", "/healthz").await;
        assert_eq!(code, 405);

        // 8. Failpoint "telemetry.http.serve" returns 500 and clears cleanly
        register_failpoint(
            "telemetry.http.serve",
            FailpointAction::Error("injected_http_fault".to_string()),
        );
        let (code, _head, body) = http_get(addr, "GET", "/healthz").await;
        clear_failpoint("telemetry.http.serve");
        assert_eq!(code, 500);
        assert!(body.contains("injected_http_fault"));

        let (code, _head, _body) = http_get(addr, "GET", "/healthz").await;
        assert_eq!(code, 200);

        handle.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn server_config_validation_and_disabled_endpoints() {
        let _guard = http_failpoint_guard().await;
        clear_failpoint("telemetry.http.serve");

        let bad_cfg = TelemetryServerConfig {
            bind_addr: "not-a-socket-addr".to_string(),
            enable_explorer_ui: true,
            enable_diag_endpoint: true,
        };
        assert!(bad_cfg.validate().is_err());

        let disabled_cfg = TelemetryServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            enable_explorer_ui: false,
            enable_diag_endpoint: false,
        };
        let srv = TelemetryServer::new(disabled_cfg, Arc::new(MetricsRegistry::new())).unwrap();
        assert_eq!(srv.dispatch("GET", "/").status_code, 404);
        assert_eq!(srv.dispatch("GET", "/api/diagnostics").status_code, 404);
        assert_eq!(srv.dispatch("GET", "/healthz").status_code, 200);
    }
}
