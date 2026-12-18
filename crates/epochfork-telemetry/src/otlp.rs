//! Pure-Rust OTLP/HTTP JSON exporter for traces and metrics with zero external JSON or HTTP
//! crate dependencies, plus pluggable `OtlpSink` trait with `InMemoryOtlpSink` and `HttpOtlpSink`.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use epochfork_core::debug::{check_failpoint, check_invariant, json_escape, record_event};
use serde::{Deserialize, Serialize};

use crate::metrics::{MetricsRegistry, MetricsSnapshot};
use crate::TelemetryError;

const SCOPE_NAME: &str = "epochfork-telemetry";
const SCOPE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Configuration for OTLP/HTTP JSON telemetry export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OtlpConfig {
    pub service_name: String,
    pub endpoint_url: String,
    pub flush_interval_ms: u64,
    pub enabled: bool,
}

impl Default for OtlpConfig {
    fn default() -> Self {
        Self {
            service_name: "epochfork".to_string(),
            endpoint_url: "http://127.0.0.1:4318".to_string(),
            flush_interval_ms: 5_000,
            enabled: false,
        }
    }
}

impl OtlpConfig {
    /// Validates `OtlpConfig` fields before constructing an exporter.
    pub fn validate(&self) -> Result<(), TelemetryError> {
        if self.service_name.trim().is_empty() {
            return Err(TelemetryError::InvalidConfig(
                "otlp service_name must not be empty".to_string(),
            ));
        }
        if self.flush_interval_ms == 0 || self.flush_interval_ms > 3_600_000 {
            return Err(TelemetryError::InvalidConfig(format!(
                "otlp flush_interval_ms must be in 1..=3600000, got {}",
                self.flush_interval_ms
            )));
        }
        if self.enabled || !self.endpoint_url.is_empty() {
            let trimmed = self.endpoint_url.trim();
            if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
                return Err(TelemetryError::InvalidConfig(format!(
                    "otlp endpoint_url must start with http:// or https://, got '{}'",
                    self.endpoint_url
                )));
            }
            if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(TelemetryError::InvalidConfig(
                    "otlp endpoint_url must not contain whitespace or control characters"
                        .to_string(),
                ));
            }
            let after_scheme = trimmed
                .strip_prefix("http://")
                .or_else(|| trimmed.strip_prefix("https://"))
                .unwrap_or("");
            let host_part = after_scheme.split('/').next().unwrap_or("");
            if host_part.is_empty() {
                return Err(TelemetryError::InvalidConfig(
                    "otlp endpoint_url must include a host".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// A single distributed trace span ready for OTLP/HTTP JSON serialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSpan {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    pub start_ns: u64,
    pub end_ns: u64,
    pub ok: bool,
    pub attrs: Vec<(String, String)>,
}

impl TraceSpan {
    /// Returns the span duration in nanoseconds (saturating at 0).
    pub fn duration_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }

    /// Validates required trace identifiers and timestamp ordering.
    pub fn validate(&self) -> Result<(), TelemetryError> {
        if self.trace_id.trim().is_empty() {
            return Err(TelemetryError::OtlpExport(
                "span trace_id must not be empty".to_string(),
            ));
        }
        if self.span_id.trim().is_empty() {
            return Err(TelemetryError::OtlpExport(
                "span span_id must not be empty".to_string(),
            ));
        }
        if self.name.trim().is_empty() {
            return Err(TelemetryError::OtlpExport(
                "span name must not be empty".to_string(),
            ));
        }
        if self.end_ns < self.start_ns {
            check_invariant(
                "telemetry",
                false,
                "trace span end_ns precedes start_ns",
            )
            .map_err(TelemetryError::Invariant)?;
        }
        Ok(())
    }
}

/// Discriminator for OTLP/HTTP signal endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpPayloadKind {
    Traces,
    Metrics,
}

impl OtlpPayloadKind {
    /// Returns the standard OTLP/HTTP signal path suffix.
    pub fn path_suffix(self) -> &'static str {
        match self {
            Self::Traces => "/v1/traces",
            Self::Metrics => "/v1/metrics",
        }
    }
}

/// Pluggable transport sink for OTLP/HTTP JSON payloads.
pub trait OtlpSink: Send + Sync {
    fn send(
        &self,
        endpoint: &str,
        kind: OtlpPayloadKind,
        json_payload: &str,
    ) -> Result<(), TelemetryError>;
}

/// Captured OTLP payload stored by `InMemoryOtlpSink`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedOtlpPayload {
    pub endpoint: String,
    pub kind: OtlpPayloadKind,
    pub payload: String,
}

/// Deterministic zero-network in-memory OTLP sink for unit testing and offline debugging.
#[derive(Debug, Default)]
pub struct InMemoryOtlpSink {
    payloads: Mutex<Vec<RecordedOtlpPayload>>,
}

impl InMemoryOtlpSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn recorded(&self) -> Vec<RecordedOtlpPayload> {
        self.payloads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn len(&self) -> usize {
        self.payloads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.payloads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn last_payload(&self) -> Option<String> {
        self.payloads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last()
            .map(|r| r.payload.clone())
    }
}

impl OtlpSink for InMemoryOtlpSink {
    fn send(
        &self,
        endpoint: &str,
        kind: OtlpPayloadKind,
        json_payload: &str,
    ) -> Result<(), TelemetryError> {
        let mut guard = self.payloads.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(RecordedOtlpPayload {
            endpoint: endpoint.to_string(),
            kind,
            payload: json_payload.to_string(),
        });
        Ok(())
    }
}

/// Production zero-dependency HTTP/1.1 POST sink for plaintext `http://` OTLP collectors.
#[derive(Debug, Clone)]
pub struct HttpOtlpSink {
    timeout: Duration,
}

impl Default for HttpOtlpSink {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(5),
        }
    }
}

impl HttpOtlpSink {
    pub fn new(timeout: Duration) -> Self {
        Self { timeout }
    }
}

impl OtlpSink for HttpOtlpSink {
    fn send(
        &self,
        endpoint: &str,
        kind: OtlpPayloadKind,
        json_payload: &str,
    ) -> Result<(), TelemetryError> {
        let (host_header, connect_addr, path) = parse_http_endpoint(endpoint, kind.path_suffix())?;
        let sock_addr = connect_addr
            .to_socket_addrs()
            .map_err(|e| {
                TelemetryError::OtlpExport(format!("failed to resolve '{connect_addr}': {e}"))
            })?
            .next()
            .ok_or_else(|| {
                TelemetryError::OtlpExport(format!("no socket addresses for '{connect_addr}'"))
            })?;

        let mut stream = TcpStream::connect_timeout(&sock_addr, self.timeout).map_err(|e| {
            TelemetryError::OtlpExport(format!("failed to connect to {sock_addr}: {e}"))
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let body_bytes = json_payload.as_bytes();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        stream
            .write_all(request.as_bytes())
            .and_then(|_| stream.write_all(body_bytes))
            .and_then(|_| stream.flush())
            .map_err(|e| TelemetryError::OtlpExport(format!("otlp write failed: {e}")))?;

        let mut resp_buf = [0u8; 512];
        let n = stream
            .read(&mut resp_buf)
            .map_err(|e| TelemetryError::OtlpExport(format!("otlp read failed: {e}")))?;
        let status_line = String::from_utf8_lossy(&resp_buf[..n]);
        let first_line = status_line.lines().next().unwrap_or("");
        let status_code = first_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        if !(200..300).contains(&status_code) {
            return Err(TelemetryError::OtlpExport(format!(
                "collector returned HTTP status {status_code} ({first_line})"
            )));
        }
        Ok(())
    }
}

fn parse_http_endpoint(
    endpoint: &str,
    suffix: &str,
) -> Result<(String, String, String), TelemetryError> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        TelemetryError::OtlpExport(format!(
            "HttpOtlpSink supports plaintext http:// endpoints; got '{endpoint}'"
        ))
    })?;
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(TelemetryError::OtlpExport(
            "missing host in OTLP endpoint URL".to_string(),
        ));
    }

    let connect_addr = if authority.starts_with('[') {
        if authority.contains("]:") {
            authority.to_string()
        } else {
            format!("{authority}:80")
        }
    } else if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };

    let full_path = if base_path.ends_with(suffix) {
        base_path.to_string()
    } else {
        format!("{base_path}{suffix}")
    };

    Ok((authority.to_string(), connect_addr, full_path))
}

/// Pure-Rust OTLP/HTTP JSON exporter producing OpenTelemetry Protocol JSON payloads
/// for both traces and metrics.
pub struct OtlpJsonExporter {
    config: OtlpConfig,
    sink: Arc<dyn OtlpSink>,
    resource_attrs: Vec<(String, String)>,
}

impl OtlpJsonExporter {
    /// Creates a validated exporter backed by `sink`.
    pub fn new(config: OtlpConfig, sink: Arc<dyn OtlpSink>) -> Result<Self, TelemetryError> {
        config.validate()?;
        Ok(Self {
            config,
            sink,
            resource_attrs: Vec::new(),
        })
    }

    /// Creates a validated exporter backed by an `InMemoryOtlpSink` for deterministic tests.
    pub fn in_memory(
        config: OtlpConfig,
    ) -> Result<(Self, Arc<InMemoryOtlpSink>), TelemetryError> {
        let sink = Arc::new(InMemoryOtlpSink::new());
        let exporter = Self::new(config, Arc::clone(&sink) as Arc<dyn OtlpSink>)?;
        Ok((exporter, sink))
    }

    /// Appends an additional OTLP resource attribute (e.g. `deployment.environment`).
    pub fn with_resource_attr(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.resource_attrs.push((key.into(), value.into()));
        self
    }

    pub fn config(&self) -> &OtlpConfig {
        &self.config
    }

    /// Serializes `spans` as an OTLP/HTTP JSON `ExportTraceServiceRequest`.
    pub fn serialize_spans_json(&self, spans: &[TraceSpan]) -> String {
        let mut out = String::with_capacity(256 + spans.len() * 192);
        out.push_str("{\"resourceSpans\":[{\"resource\":{\"attributes\":[");
        self.write_resource_attributes(&mut out);
        out.push_str("]},\"scopeSpans\":[{\"scope\":{\"name\":\"");
        out.push_str(&json_escape(SCOPE_NAME));
        out.push_str("\",\"version\":\"");
        out.push_str(&json_escape(SCOPE_VERSION));
        out.push_str("\"},\"spans\":[");

        for (i, span) in spans.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"traceId\":\"");
            out.push_str(&json_escape(&span.trace_id));
            out.push_str("\",\"spanId\":\"");
            out.push_str(&json_escape(&span.span_id));
            out.push('"');
            if let Some(parent) = &span.parent_span_id {
                out.push_str(",\"parentSpanId\":\"");
                out.push_str(&json_escape(parent));
                out.push('"');
            }
            out.push_str(",\"name\":\"");
            out.push_str(&json_escape(&span.name));
            let _ = write!(
                out,
                "\",\"kind\":1,\"startTimeUnixNano\":\"{}\",\"endTimeUnixNano\":\"{}\",\"attributes\":[",
                span.start_ns, span.end_ns
            );
            write_kv_attributes(&mut out, &span.attrs);
            let status_code = if span.ok { 1 } else { 2 };
            let _ = write!(out, "],\"status\":{{\"code\":{status_code}}}}}");
        }

        out.push_str("]}]}]}");
        out
    }

    /// Serializes all metrics currently in `registry` as an OTLP/HTTP JSON `ExportMetricsServiceRequest`.
    pub fn serialize_metrics_json(
        &self,
        registry: &MetricsRegistry,
        time_unix_nano: u64,
    ) -> String {
        let snap = registry.snapshot();
        self.serialize_snapshot_json(&snap, time_unix_nano)
    }

    /// Serializes a `MetricsSnapshot` as an OTLP/HTTP JSON `ExportMetricsServiceRequest`.
    pub fn serialize_snapshot_json(
        &self,
        snapshot: &MetricsSnapshot,
        time_unix_nano: u64,
    ) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\"resourceMetrics\":[{\"resource\":{\"attributes\":[");
        self.write_resource_attributes(&mut out);
        out.push_str("]},\"scopeMetrics\":[{\"scope\":{\"name\":\"");
        out.push_str(&json_escape(SCOPE_NAME));
        out.push_str("\",\"version\":\"");
        out.push_str(&json_escape(SCOPE_VERSION));
        out.push_str("\"},\"metrics\":[");

        let mut metric_count = 0usize;

        for family in &snapshot.counters {
            if metric_count > 0 {
                out.push(',');
            }
            metric_count += 1;
            out.push_str("{\"name\":\"");
            out.push_str(&json_escape(&family.name));
            out.push_str("\",\"description\":\"");
            out.push_str(&json_escape(&family.help));
            out.push_str("\",\"sum\":{\"dataPoints\":[");
            for (j, (labels, val)) in family.series.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str("{\"attributes\":[");
                write_kv_attributes(&mut out, labels);
                let _ = write!(
                    out,
                    "],\"timeUnixNano\":\"{time_unix_nano}\",\"asInt\":\"{val}\"}}"
                );
            }
            out.push_str("],\"aggregationTemporality\":2,\"isMonotonic\":true}}");
        }

        for family in &snapshot.gauges {
            if metric_count > 0 {
                out.push(',');
            }
            metric_count += 1;
            out.push_str("{\"name\":\"");
            out.push_str(&json_escape(&family.name));
            out.push_str("\",\"description\":\"");
            out.push_str(&json_escape(&family.help));
            out.push_str("\",\"gauge\":{\"dataPoints\":[");
            for (j, (labels, val)) in family.series.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str("{\"attributes\":[");
                write_kv_attributes(&mut out, labels);
                let _ = write!(
                    out,
                    "],\"timeUnixNano\":\"{time_unix_nano}\",\"asInt\":\"{val}\"}}"
                );
            }
            out.push_str("]}}");
        }

        for family in &snapshot.histograms {
            if metric_count > 0 {
                out.push(',');
            }
            metric_count += 1;
            out.push_str("{\"name\":\"");
            out.push_str(&json_escape(&family.name));
            out.push_str("\",\"description\":\"");
            out.push_str(&json_escape(&family.help));
            out.push_str("\",\"histogram\":{\"dataPoints\":[");
            for (j, (labels, hist)) in family.series.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str("{\"attributes\":[");
                write_kv_attributes(&mut out, labels);
                let _ = write!(
                    out,
                    "],\"timeUnixNano\":\"{time_unix_nano}\",\"count\":\"{}\",\"sum\":{},\"bucketCounts\":[",
                    hist.count,
                    format_json_f64(hist.sum)
                );
                for (bi, &bc) in hist.bucket_counts.iter().enumerate() {
                    if bi > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\"{bc}\"");
                }
                out.push_str("],\"explicitBounds\":[");
                for (bi, &bound) in hist.bounds.iter().enumerate() {
                    if bi > 0 {
                        out.push(',');
                    }
                    out.push_str(&format_json_f64(bound));
                }
                out.push_str("]}");
            }
            out.push_str("],\"aggregationTemporality\":2}}");
        }

        out.push_str("]}]}]}");
        out
    }

    /// Exports `spans` via the configured `OtlpSink`. Returns number of spans sent
    /// (returns `Ok(0)` when `config.enabled == false` or `spans.is_empty()`).
    pub fn export_spans(&self, spans: &[TraceSpan]) -> Result<usize, TelemetryError> {
        check_failpoint("telemetry.otlp.export").map_err(TelemetryError::Failpoint)?;
        for span in spans {
            span.validate()?;
        }
        if !self.config.enabled || spans.is_empty() {
            return Ok(0);
        }
        let payload = self.serialize_spans_json(spans);
        self.sink
            .send(&self.config.endpoint_url, OtlpPayloadKind::Traces, &payload)?;
        record_event(
            "telemetry",
            "otlp_export_spans",
            format!("exported {} spans ({} bytes)", spans.len(), payload.len()),
            true,
        );
        Ok(spans.len())
    }

    /// Exports all metrics from `registry` via the configured `OtlpSink`. Returns number
    /// of metric families exported (`Ok(0)` when `config.enabled == false`).
    pub fn export_metrics(
        &self,
        registry: &MetricsRegistry,
        time_unix_nano: u64,
    ) -> Result<usize, TelemetryError> {
        check_failpoint("telemetry.otlp.export").map_err(TelemetryError::Failpoint)?;
        if !self.config.enabled {
            return Ok(0);
        }
        let snap = registry.snapshot();
        let family_count = snap.counters.len() + snap.gauges.len() + snap.histograms.len();
        let payload = self.serialize_snapshot_json(&snap, time_unix_nano);
        self.sink
            .send(&self.config.endpoint_url, OtlpPayloadKind::Metrics, &payload)?;
        record_event(
            "telemetry",
            "otlp_export_metrics",
            format!(
                "exported {} metric families ({} bytes)",
                family_count,
                payload.len()
            ),
            true,
        );
        Ok(family_count)
    }

    fn write_resource_attributes(&self, out: &mut String) {
        out.push_str("{\"key\":\"service.name\",\"value\":{\"stringValue\":\"");
        out.push_str(&json_escape(&self.config.service_name));
        out.push_str("\"}}");
        for (k, v) in &self.resource_attrs {
            out.push_str(",{\"key\":\"");
            out.push_str(&json_escape(k));
            out.push_str("\",\"value\":{\"stringValue\":\"");
            out.push_str(&json_escape(v));
            out.push_str("\"}}");
        }
    }
}

fn write_kv_attributes(out: &mut String, attrs: &[(String, String)]) {
    for (i, (k, v)) in attrs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"key\":\"");
        out.push_str(&json_escape(k));
        out.push_str("\",\"value\":{\"stringValue\":\"");
        out.push_str(&json_escape(v));
        out.push_str("\"}}");
    }
}

fn format_json_f64(value: f64) -> String {
    if !value.is_finite() || value == 0.0 {
        "0".to_string()
    } else {
        format!("{value}")
    }
}
