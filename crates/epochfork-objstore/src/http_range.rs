//! Byte-range coalescing, pure-Rust HTTP/1.1 + `tokio-rustls` wire/transport helpers,
//! and the local filesystem `file://` [`ObjectStore`] implementation.

use crate::uri::validate_object_key;
use crate::{MultipartPart, ObjStoreError, ObjectMeta, ObjectStore};
use epochfork_core::{atomic_write_bytes, check_failpoint, check_invariant, record_event};
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, RootCertStore};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_rustls::TlsConnector;

/// Half-open byte interval `[start, end_exclusive)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ByteRange {
    pub start: u64,
    pub end_exclusive: u64,
}

impl ByteRange {
    /// Creates a validated half-open byte range `[start, end_exclusive)`.
    pub fn new(start: u64, end_exclusive: u64) -> Result<Self, ObjStoreError> {
        if end_exclusive < start {
            return Err(ObjStoreError::InvalidRange(format!(
                "end_exclusive ({end_exclusive}) < start ({start})"
            )));
        }
        Ok(Self {
            start,
            end_exclusive,
        })
    }

    /// Validates that `start <= end_exclusive`.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        if self.end_exclusive < self.start {
            return Err(ObjStoreError::InvalidRange(format!(
                "end_exclusive ({}) < start ({})",
                self.end_exclusive, self.start
            )));
        }
        Ok(())
    }

    /// Length of the range in bytes.
    pub fn len(&self) -> u64 {
        self.end_exclusive.saturating_sub(self.start)
    }

    /// Returns `true` when `start >= end_exclusive`.
    pub fn is_empty(&self) -> bool {
        self.end_exclusive <= self.start
    }

    /// Formats an HTTP `Range` header value (`bytes=<start>-<end_inclusive>`).
    /// Returns `None` for empty ranges.
    pub fn to_http_range_header(&self) -> Option<String> {
        if self.is_empty() {
            None
        } else {
            Some(format!("bytes={}-{}", self.start, self.end_exclusive - 1))
        }
    }
}

/// Maps one original requested [`ByteRange`] back into its [`CoalescedRange`] span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedMember {
    pub original_index: usize,
    pub range: ByteRange,
    pub offset_in_span: usize,
}

/// A merged byte span fetched in a single Range-GET, along with its constituent requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedRange {
    pub span: ByteRange,
    pub members: Vec<CoalescedMember>,
}

/// Coalesces adjacent or overlapping byte ranges into larger contiguous HTTP Range-GET spans.
///
/// Adjacent ranges separated by at most `max_gap_bytes` are merged as long as the resulting
/// span length does not exceed `max_span_bytes` (when `max_span_bytes > 0`).
/// A single input range larger than `max_span_bytes` is preserved intact in its own span.
pub fn coalesce_ranges(
    ranges: &[ByteRange],
    max_gap_bytes: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedRange> {
    if ranges.is_empty() {
        return Vec::new();
    }

    let mut indexed: Vec<(usize, ByteRange)> = ranges.iter().copied().enumerate().collect();
    indexed.sort_by_key(|&(idx, r)| (r.start, r.end_exclusive, idx));

    let mut out: Vec<CoalescedRange> = Vec::new();
    let mut current_start = indexed[0].1.start;
    let mut current_end = indexed[0].1.end_exclusive;
    let mut current_items: Vec<(usize, ByteRange)> = vec![indexed[0]];

    for &(idx, r) in &indexed[1..] {
        let gap = r.start.saturating_sub(current_end);
        let candidate_end = current_end.max(r.end_exclusive);
        let candidate_span = candidate_end.saturating_sub(current_start);
        let span_ok = max_span_bytes == 0 || candidate_span <= max_span_bytes;

        if gap <= max_gap_bytes && span_ok {
            current_end = candidate_end;
            current_items.push((idx, r));
        } else {
            out.push(finalize_coalesced_group(
                current_start,
                current_end,
                &current_items,
            ));
            current_start = r.start;
            current_end = r.end_exclusive;
            current_items.clear();
            current_items.push((idx, r));
        }
    }

    out.push(finalize_coalesced_group(
        current_start,
        current_end,
        &current_items,
    ));
    out
}

fn finalize_coalesced_group(
    span_start: u64,
    span_end: u64,
    items: &[(usize, ByteRange)],
) -> CoalescedRange {
    let members = items
        .iter()
        .map(|&(original_index, range)| CoalescedMember {
            original_index,
            range,
            offset_in_span: range.start.saturating_sub(span_start) as usize,
        })
        .collect();
    CoalescedRange {
        span: ByteRange {
            start: span_start,
            end_exclusive: span_end,
        },
        members,
    }
}

/// Scatters coalesced response buffers back into the exact order of the caller's original ranges.
pub fn scatter_coalesced_slices(
    total_ranges: usize,
    fetched: &[(&CoalescedRange, Vec<u8>)],
) -> Result<Vec<Vec<u8>>, ObjStoreError> {
    let mut results: Vec<Option<Vec<u8>>> = vec![None; total_ranges];
    for (group, buf) in fetched {
        let expected_span = group.span.len() as usize;
        check_invariant(
            "objstore",
            buf.len() == expected_span,
            &format!(
                "coalesced span length mismatch: expected {expected_span}, got {}",
                buf.len()
            ),
        )
        .map_err(ObjStoreError::Invariant)?;

        for member in &group.members {
            let len = member.range.len() as usize;
            let end = member.offset_in_span.checked_add(len).ok_or_else(|| {
                ObjStoreError::InvalidRange("coalesced member slice overflow".into())
            })?;
            if end > buf.len() {
                return Err(ObjStoreError::InvalidRange(format!(
                    "member slice {}..{} exceeds fetched span len {}",
                    member.offset_in_span,
                    end,
                    buf.len()
                )));
            }
            if member.original_index >= total_ranges {
                return Err(ObjStoreError::InvalidRange(format!(
                    "member original_index {} out of bounds for {total_ranges}",
                    member.original_index
                )));
            }
            results[member.original_index] = Some(buf[member.offset_in_span..end].to_vec());
        }
    }

    let mut out = Vec::with_capacity(total_ranges);
    for (idx, slot) in results.into_iter().enumerate() {
        let bytes = slot.ok_or_else(|| {
            ObjStoreError::Protocol(format!("missing coalesced result for range index {idx}"))
        })?;
        out.push(bytes);
    }
    Ok(out)
}

/// Configuration for pure-Rust HTTP/1.1 + TLS Range-GET and Multipart Upload clients.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpRangeClientConfig {
    pub connect_timeout_ms: u64,
    pub io_timeout_ms: u64,
    pub max_retries: u32,
    pub multipart_part_bytes: usize,
    pub max_parallel_parts: usize,
    #[serde(default = "default_max_coalesce_gap")]
    pub max_coalesce_gap_bytes: u64,
    #[serde(default = "default_max_coalesce_span")]
    pub max_coalesce_span_bytes: u64,
}

fn default_max_coalesce_gap() -> u64 {
    64 * 1024
}

fn default_max_coalesce_span() -> u64 {
    8 * 1024 * 1024
}

impl Default for HttpRangeClientConfig {
    fn default() -> Self {
        Self {
            connect_timeout_ms: 5_000,
            io_timeout_ms: 30_000,
            max_retries: 3,
            multipart_part_bytes: 8 * 1024 * 1024,
            max_parallel_parts: 4,
            max_coalesce_gap_bytes: default_max_coalesce_gap(),
            max_coalesce_span_bytes: default_max_coalesce_span(),
        }
    }
}

impl HttpRangeClientConfig {
    /// Validates timeout, retry, and multipart settings fail-closed.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        if self.connect_timeout_ms == 0 {
            return Err(ObjStoreError::InvalidConfig(
                "connect_timeout_ms must be > 0".into(),
            ));
        }
        if self.io_timeout_ms == 0 {
            return Err(ObjStoreError::InvalidConfig(
                "io_timeout_ms must be > 0".into(),
            ));
        }
        if self.multipart_part_bytes == 0 || self.multipart_part_bytes > 5 * 1024 * 1024 * 1024 {
            return Err(ObjStoreError::InvalidConfig(
                "multipart_part_bytes must be in 1..=5GiB".into(),
            ));
        }
        if self.max_parallel_parts == 0 || self.max_parallel_parts > 256 {
            return Err(ObjStoreError::InvalidConfig(
                "max_parallel_parts must be in 1..=256".into(),
            ));
        }
        if self.max_coalesce_span_bytes > 0
            && self.max_coalesce_gap_bytes > self.max_coalesce_span_bytes
        {
            return Err(ObjStoreError::InvalidConfig(
                "max_coalesce_gap_bytes must not exceed max_coalesce_span_bytes".into(),
            ));
        }
        Ok(())
    }
}

fn validate_http_token(label: &str, value: &str) -> Result<(), ObjStoreError> {
    if value.is_empty() {
        return Err(ObjStoreError::Protocol(format!(
            "HTTP {label} must not be empty"
        )));
    }
    if value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(ObjStoreError::Protocol(format!(
            "HTTP {label} contains disallowed CR/LF/NUL bytes"
        )));
    }
    Ok(())
}

/// Formats a pure-Rust HTTP/1.1 `GET` request (optionally with a `Range` header).
pub fn build_range_get_request(
    host: &str,
    path_and_query: &str,
    range: Option<ByteRange>,
    extra_headers: &[(String, String)],
) -> Result<Vec<u8>, ObjStoreError> {
    validate_http_token("host", host)?;
    validate_http_token("path_and_query", path_and_query)?;
    if !path_and_query.starts_with('/') {
        return Err(ObjStoreError::Protocol(format!(
            "HTTP request target '{path_and_query}' must start with '/'"
        )));
    }
    if let Some(r) = range {
        r.validate()?;
    }

    let mut has_host = false;
    let mut has_range = false;
    let mut has_connection = false;
    for (k, v) in extra_headers {
        validate_http_token("header_name", k)?;
        validate_http_token("header_value", v)?;
        let lower = k.to_ascii_lowercase();
        if lower == "host" {
            has_host = true;
        } else if lower == "range" {
            has_range = true;
        } else if lower == "connection" {
            has_connection = true;
        }
    }

    let mut req = Vec::with_capacity(256);
    req.extend_from_slice(format!("GET {path_and_query} HTTP/1.1\r\n").as_bytes());
    if !has_host {
        req.extend_from_slice(format!("Host: {host}\r\n").as_bytes());
    }
    if !has_range {
        if let Some(r) = range {
            if let Some(hdr) = r.to_http_range_header() {
                req.extend_from_slice(format!("Range: {hdr}\r\n").as_bytes());
            }
        }
    }
    for (k, v) in extra_headers {
        req.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    if !has_connection {
        req.extend_from_slice(b"Connection: close\r\n");
    }
    req.extend_from_slice(b"\r\n");
    Ok(req)
}

/// Formats a pure-Rust HTTP/1.1 `PUT` request for uploading an object or multipart part.
pub fn build_put_part_request(
    host: &str,
    path_and_query: &str,
    body: &[u8],
    extra_headers: &[(String, String)],
) -> Result<Vec<u8>, ObjStoreError> {
    validate_http_token("host", host)?;
    validate_http_token("path_and_query", path_and_query)?;
    if !path_and_query.starts_with('/') {
        return Err(ObjStoreError::Protocol(format!(
            "HTTP request target '{path_and_query}' must start with '/'"
        )));
    }

    let mut has_host = false;
    let mut has_content_length = false;
    let mut has_connection = false;
    for (k, v) in extra_headers {
        validate_http_token("header_name", k)?;
        validate_http_token("header_value", v)?;
        let lower = k.to_ascii_lowercase();
        if lower == "host" {
            has_host = true;
        } else if lower == "content-length" {
            has_content_length = true;
        } else if lower == "connection" {
            has_connection = true;
        }
    }

    let mut req = Vec::with_capacity(256 + body.len());
    req.extend_from_slice(format!("PUT {path_and_query} HTTP/1.1\r\n").as_bytes());
    if !has_host {
        req.extend_from_slice(format!("Host: {host}\r\n").as_bytes());
    }
    if !has_content_length {
        req.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    for (k, v) in extra_headers {
        req.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    if !has_connection {
        req.extend_from_slice(b"Connection: close\r\n");
    }
    req.extend_from_slice(b"\r\n");
    req.extend_from_slice(body);
    Ok(req)
}

/// Parsed HTTP/1.1 response status, lowercase headers, and decoded body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Looks up the first header matching `name` (ASCII case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| *k == lower)
            .map(|(_, v)| v.as_str())
    }
}

/// Parses an HTTP/1.1 wire response into status code, lowercase headers, and decoded body
/// (supporting `Content-Length`, `Transfer-Encoding: chunked`, and EOF-delimited bodies).
pub fn parse_http_status_and_body(raw: &[u8]) -> Result<HttpResponse, ObjStoreError> {
    let header_end = find_header_end(raw).ok_or_else(|| {
        ObjStoreError::Protocol("incomplete HTTP response: missing CRLFCRLF delimiter".into())
    })?;
    let header_bytes = &raw[..header_end];
    let body_raw = &raw[header_end + 4..];

    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|e| ObjStoreError::Protocol(format!("non-UTF-8 HTTP headers: {e}")))?;

    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        ObjStoreError::Protocol("empty HTTP response status line".into())
    })?;
    let mut status_parts = status_line.split_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/") {
        return Err(ObjStoreError::Protocol(format!(
            "malformed HTTP status line '{status_line}'"
        )));
    }
    let status_code_str = status_parts.next().ok_or_else(|| {
        ObjStoreError::Protocol(format!("missing status code in '{status_line}'"))
    })?;
    let status = status_code_str.parse::<u16>().map_err(|e| {
        ObjStoreError::Protocol(format!("invalid HTTP status code '{status_code_str}': {e}"))
    })?;

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':').ok_or_else(|| {
            ObjStoreError::Protocol(format!("malformed HTTP header line '{line}'"))
        })?;
        let key = name.trim().to_ascii_lowercase();
        let val = value.trim().to_string();
        if key == "content-length" {
            let parsed = val.parse::<usize>().map_err(|e| {
                ObjStoreError::Protocol(format!("invalid Content-Length '{val}': {e}"))
            })?;
            content_length = Some(parsed);
        } else if key == "transfer-encoding"
            && val.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
        headers.push((key, val));
    }

    let body = if is_chunked {
        decode_chunked_body(body_raw)?
    } else if let Some(expected_len) = content_length {
        if body_raw.len() < expected_len {
            return Err(ObjStoreError::Protocol(format!(
                "truncated HTTP body: expected {expected_len} bytes, got {}",
                body_raw.len()
            )));
        }
        body_raw[..expected_len].to_vec()
    } else {
        body_raw.to_vec()
    };

    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked_body(mut remaining: &[u8]) -> Result<Vec<u8>, ObjStoreError> {
    let mut out = Vec::new();
    loop {
        let crlf = remaining
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| {
                ObjStoreError::Protocol("chunked body missing chunk-size CRLF".into())
            })?;
        let size_line = std::str::from_utf8(&remaining[..crlf])
            .map_err(|e| ObjStoreError::Protocol(format!("invalid chunk size UTF-8: {e}")))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|e| {
            ObjStoreError::Protocol(format!("invalid chunk size '{hex_part}': {e}"))
        })?;
        remaining = &remaining[crlf + 2..];

        if chunk_size == 0 {
            break;
        }
        let needed = chunk_size.checked_add(2).ok_or_else(|| {
            ObjStoreError::Protocol("chunked HTTP chunk size overflow".into())
        })?;
        if remaining.len() < needed {
            return Err(ObjStoreError::Protocol(
                "truncated chunked HTTP payload".into(),
            ));
        }
        if &remaining[chunk_size..needed] != b"\r\n" {
            return Err(ObjStoreError::Protocol(
                "chunk payload not terminated by CRLF".into(),
            ));
        }
        out.extend_from_slice(&remaining[..chunk_size]);
        remaining = &remaining[needed..];
    }
    Ok(out)
}

/// Builds a `rustls::ClientConfig` (TLS 1.3 + TLS 1.2 over `ring`) trusting the supplied DER roots.
pub fn build_tls_client_config_with_roots(
    root_certs: Vec<CertificateDer<'static>>,
) -> Result<Arc<ClientConfig>, ObjStoreError> {
    let mut roots = RootCertStore::empty();
    for cert in root_certs {
        roots
            .add(cert)
            .map_err(|e| ObjStoreError::Tls(format!("invalid root certificate: {e}")))?;
    }
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13, &rustls::version::TLS12])
        .map_err(|e| ObjStoreError::Tls(e.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

/// Sends a formatted HTTP/1.1 request over plain TCP (intended for loopback testing and local endpoints).
pub async fn send_http_request_plain(
    addr: &str,
    req_bytes: &[u8],
    cfg: &HttpRangeClientConfig,
) -> Result<HttpResponse, ObjStoreError> {
    cfg.validate()?;
    check_failpoint("objstore.get_range.before_net").map_err(ObjStoreError::Failpoint)?;

    let connect_dur = Duration::from_millis(cfg.connect_timeout_ms);
    let io_dur = Duration::from_millis(cfg.io_timeout_ms);

    let mut stream = timeout(connect_dur, TcpStream::connect(addr))
        .await
        .map_err(|_| ObjStoreError::Protocol(format!("TCP connect timeout to {addr}")))??;

    timeout(io_dur, async {
        stream.write_all(req_bytes).await?;
        stream.flush().await?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await?;
        Ok::<Vec<u8>, io::Error>(raw)
    })
    .await
    .map_err(|_| ObjStoreError::Protocol(format!("HTTP I/O timeout talking to {addr}")))?
    .map_err(ObjStoreError::Io)
    .and_then(|raw| {
        let resp = parse_http_status_and_body(&raw)?;
        record_event(
            "objstore",
            "http_plain",
            format!("addr={addr} status={} body_bytes={}", resp.status, resp.body.len()),
            resp.status < 400,
        );
        Ok(resp)
    })
}

/// Sends a formatted HTTP/1.1 request over TLS (`tokio-rustls`).
pub async fn send_http_request_tls(
    addr: &str,
    server_name: &str,
    req_bytes: &[u8],
    tls_config: Arc<ClientConfig>,
    cfg: &HttpRangeClientConfig,
) -> Result<HttpResponse, ObjStoreError> {
    cfg.validate()?;
    check_failpoint("objstore.get_range.before_net").map_err(ObjStoreError::Failpoint)?;

    let connect_dur = Duration::from_millis(cfg.connect_timeout_ms);
    let io_dur = Duration::from_millis(cfg.io_timeout_ms);

    let tcp = timeout(connect_dur, TcpStream::connect(addr))
        .await
        .map_err(|_| ObjStoreError::Protocol(format!("TCP connect timeout to {addr}")))??;

    let domain = ServerName::try_from(server_name.to_string())
        .map_err(|e| ObjStoreError::Tls(format!("invalid TLS server name '{server_name}': {e}")))?;
    let connector = TlsConnector::from(tls_config);

    let mut tls = timeout(connect_dur, connector.connect(domain, tcp))
        .await
        .map_err(|_| ObjStoreError::Tls(format!("TLS handshake timeout to {addr}")))?
        .map_err(|e| ObjStoreError::Tls(format!("TLS handshake failed: {e}")))?;

    let raw = timeout(io_dur, async {
        tls.write_all(req_bytes).await?;
        tls.flush().await?;
        let mut buf = Vec::new();
        tls.read_to_end(&mut buf).await?;
        Ok::<Vec<u8>, io::Error>(buf)
    })
    .await
    .map_err(|_| ObjStoreError::Protocol(format!("HTTPS I/O timeout talking to {addr}")))??;

    let resp = parse_http_status_and_body(&raw)?;
    record_event(
        "objstore",
        "http_tls",
        format!(
            "addr={addr} sni={server_name} status={} body_bytes={}",
            resp.status,
            resp.body.len()
        ),
        resp.status < 400,
    );
    Ok(resp)
}

/// Production local-filesystem (`file://`) implementation of [`ObjectStore`].
///
/// Enforces fail-closed path safety via `validate_object_key`, crash-safe writes via
/// `epochfork_core::atomic_write_bytes`, and exact byte-range reads via `Seek` + `Read`.
#[derive(Debug, Clone)]
pub struct LocalFsObjectStore {
    root_dir: PathBuf,
}

impl LocalFsObjectStore {
    /// Opens an existing directory or creates it as a local object-store root.
    pub fn open_or_create(root_dir: impl Into<PathBuf>) -> Result<Self, ObjStoreError> {
        let root_dir = root_dir.into();
        if root_dir.as_os_str().is_empty() {
            return Err(ObjStoreError::InvalidConfig(
                "LocalFsObjectStore root_dir must not be empty".into(),
            ));
        }
        fs::create_dir_all(&root_dir)?;
        Ok(Self { root_dir })
    }

    pub fn root(&self) -> &Path {
        &self.root_dir
    }

    fn resolve_key(&self, key: &str) -> Result<PathBuf, ObjStoreError> {
        let rel = validate_object_key(key)?;
        Ok(self.root_dir.join(rel))
    }

    fn meta_for_path(&self, key: &str, path: &Path) -> Result<ObjectMeta, ObjStoreError> {
        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(ObjStoreError::NotFound(key.to_string()));
            }
            Err(e) => return Err(ObjStoreError::Io(e)),
        };
        let size_bytes = file.metadata()?.len();
        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let blake3_hex = hex::encode(hasher.finalize().as_bytes());
        Ok(ObjectMeta {
            key: key.to_string(),
            size_bytes,
            etag: format!("\"{}\"", &blake3_hex[..32]),
            blake3_hex,
        })
    }
}

impl ObjectStore for LocalFsObjectStore {
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Vec<u8>, ObjStoreError> {
        range.validate()?;
        let path = self.resolve_key(key)?;
        check_failpoint("objstore.get_range.before_net").map_err(ObjStoreError::Failpoint)?;

        let mut file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(ObjStoreError::NotFound(key.to_string()));
            }
            Err(e) => return Err(ObjStoreError::Io(e)),
        };

        let size_bytes = file.metadata()?.len();
        if range.end_exclusive > size_bytes {
            return Err(ObjStoreError::OutOfRange {
                key: key.to_string(),
                start: range.start,
                end_exclusive: range.end_exclusive,
                size_bytes,
            });
        }
        if range.is_empty() {
            return Ok(Vec::new());
        }

        let len = usize::try_from(range.len()).map_err(|_| {
            ObjStoreError::InvalidRange(format!("range length {} overflows usize", range.len()))
        })?;
        file.seek(SeekFrom::Start(range.start))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)?;
        check_invariant(
            "objstore",
            buf.len() as u64 == range.len(),
            "LocalFsObjectStore::get_range read length mismatch",
        )
        .map_err(ObjStoreError::Invariant)?;

        record_event(
            "objstore",
            "local_get_range",
            format!("key={key} range={}..{}", range.start, range.end_exclusive),
            true,
        );
        Ok(buf)
    }

    fn put_object(&self, key: &str, data: &[u8]) -> Result<ObjectMeta, ObjStoreError> {
        let path = self.resolve_key(key)?;
        atomic_write_bytes(&path, data)?;
        let blake3_hex = hex::encode(blake3::hash(data).as_bytes());
        let meta = ObjectMeta {
            key: key.to_string(),
            size_bytes: data.len() as u64,
            etag: format!("\"{}\"", &blake3_hex[..32]),
            blake3_hex,
        };
        record_event(
            "objstore",
            "local_put_object",
            format!("key={key} bytes={}", data.len()),
            true,
        );
        Ok(meta)
    }

    fn put_multipart(
        &self,
        key: &str,
        data: &[u8],
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError> {
        if part_size_bytes == 0 {
            return Err(ObjStoreError::InvalidConfig(
                "multipart part_size_bytes must be > 0".into(),
            ));
        }
        let path = self.resolve_key(key)?;

        let mut parts = Vec::new();
        let mut total_part_bytes = 0u64;
        if data.is_empty() {
            let empty_hex = hex::encode(blake3::hash(b"").as_bytes());
            parts.push(MultipartPart {
                part_number: 1,
                etag: format!("\"{}\"", &empty_hex[..32]),
                size_bytes: 0,
            });
        } else {
            for (idx, chunk) in data.chunks(part_size_bytes).enumerate() {
                let part_hash = hex::encode(blake3::hash(chunk).as_bytes());
                parts.push(MultipartPart {
                    part_number: (idx + 1) as u32,
                    etag: format!("\"{}\"", &part_hash[..32]),
                    size_bytes: chunk.len() as u64,
                });
                total_part_bytes = total_part_bytes.saturating_add(chunk.len() as u64);
            }
        }

        check_invariant(
            "objstore",
            total_part_bytes == data.len() as u64,
            "multipart total bytes must equal payload length",
        )
        .map_err(ObjStoreError::Invariant)?;

        check_failpoint("objstore.multipart.before_complete").map_err(ObjStoreError::Failpoint)?;
        atomic_write_bytes(&path, data)?;

        let blake3_hex = hex::encode(blake3::hash(data).as_bytes());
        let meta = ObjectMeta {
            key: key.to_string(),
            size_bytes: data.len() as u64,
            etag: format!("\"{}-{}\"", &blake3_hex[..32], parts.len()),
            blake3_hex,
        };
        record_event(
            "objstore",
            "local_put_multipart",
            format!("key={key} bytes={} parts={}", data.len(), parts.len()),
            true,
        );
        Ok((meta, parts))
    }

    fn head_object(&self, key: &str) -> Result<ObjectMeta, ObjStoreError> {
        let path = self.resolve_key(key)?;
        self.meta_for_path(key, &path)
    }

    fn delete_object(&self, key: &str) -> Result<(), ObjStoreError> {
        let path = self.resolve_key(key)?;
        match fs::remove_file(&path) {
            Ok(()) => {
                record_event("objstore", "local_delete_object", format!("key={key}"), true);
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(ObjStoreError::NotFound(key.to_string()))
            }
            Err(e) => Err(ObjStoreError::Io(e)),
        }
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<ObjectMeta>, ObjStoreError> {
        if prefix.contains('\\') || prefix.contains('\0') {
            return Err(ObjStoreError::InvalidUri(format!(
                "invalid list prefix '{prefix}'"
            )));
        }

        let mut stack = vec![self.root_dir.clone()];
        let mut results = Vec::new();
        while let Some(dir) = stack.pop() {
            let entries = match fs::read_dir(&dir) {
                Ok(rd) => rd,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(ObjStoreError::Io(e)),
            };
            for entry in entries {
                let entry = entry?;
                let file_name = entry.file_name();
                let name_str = file_name.to_string_lossy();
                // Skip hidden atomic temp files and lock files.
                if name_str.starts_with('.') || name_str.ends_with(".tmp") {
                    continue;
                }
                let path = entry.path();
                let ft = entry.file_type()?;
                if ft.is_dir() {
                    stack.push(path);
                } else if ft.is_file() {
                    let rel = path.strip_prefix(&self.root_dir).map_err(|e| {
                        ObjStoreError::Protocol(format!("strip_prefix failed: {e}"))
                    })?;
                    let key = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join("/");
                    if key.starts_with(prefix) {
                        results.push(self.meta_for_path(&key, &path)?);
                    }
                }
            }
        }
        results.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(results)
    }
}
