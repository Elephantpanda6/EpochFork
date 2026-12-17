//! Multiplexed TCP + TLS 1.3 Hub server (`epochfork serve`) and resumable `HubClient`.

use crate::mux::{CreditWindow, LocalLruCache};
use crate::proto::{
    decode_cbor, derive_mac_key, encode_cbor, read_frame, read_hello_frame_checked, write_frame,
    CkptChunkMsg, CkptCommitAckResp, CkptCommitReq, CkptDownloadReq, CkptDownloadResp,
    CkptUploadAckResp, CkptUploadInitReq, CreditGrantMsg, ErrorMsg, Frame, HelloAckMsg, HelloMsg,
    MsgType, ProtoError, ShardChunkReq, ShardChunkResp, ViewGetReq, ViewGetResp, CONTROL_STREAM,
    FLAG_EOS, FLAG_MAC, MAX_PRE_AUTH_PAYLOAD_BYTES,
};
use crate::tls::{build_tls13_client_config, generate_tls13_server_config, TlsError};
use epochfork_ckpt::{branch_dir, load_manifest, manifest_path, CheckpointManifest};
use epochfork_core::{
    atomic_replace, atomic_write_bytes, unique_temp_path, validate_path_component,
    validate_rel_path, validate_shard_id, validate_view_name, PathSafetyError,
};
use epochfork_store::{ShardReader, StoreError, ViewManifest};
use rustls::pki_types::ServerName;
use socket2::{SockRef, TcpKeepalive};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, Semaphore};
use tokio::task::JoinSet;
use tokio_rustls::{TlsAcceptor, TlsConnector};

pub const INITIAL_CREDIT_BYTES: u64 = 16 * 1024 * 1024;
pub const DEFAULT_MAX_CONNECTIONS: usize = 128;
pub const DEFAULT_PRE_AUTH_MAX_CONNECTIONS: usize = 64;
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
pub const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_UPLOAD_LOCK_LEASE_TTL: Duration = Duration::from_secs(120);
const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);
const DEFAULT_CHUNK_BYTES: usize = 512 * 1024;
const MAX_UPLOADS_PER_CONNECTION: usize = 32;
const DIGEST_CACHE_MAX_ENTRIES: usize = 4096;
const UPLOAD_LOCK_MAX_ATTEMPTS: usize = 50;
const UPLOAD_LOCK_RETRY_TICK: Duration = Duration::from_millis(10);
const MAX_CONSECUTIVE_CREDIT_FRAMES: usize = 256;

struct DigestCacheEntry {
    len: u64,
    mtime: Option<SystemTime>,
    generation: u64,
    digest: String,
}

struct DigestCacheState {
    generation: u64,
    entries: HashMap<PathBuf, DigestCacheEntry>,
}

type DigestCache = Arc<Mutex<DigestCacheState>>;
type UploadLockTable = Arc<Mutex<HashMap<PathBuf, (u64, Instant)>>>;

static UPLOAD_LOCK_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

fn configure_tcp_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let sock_ref = SockRef::from(stream);
    let ka = TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    let _ = sock_ref.set_tcp_keepalive(&ka);
}

#[derive(Debug, Error)]
pub enum HubError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol error: {0}")]
    Proto(#[from] ProtoError),
    #[error("TLS error: {0}")]
    Tls(#[from] TlsError),
    #[error("authentication failed: {0}")]
    AuthFailed(String),
    #[error("invalid relative path: {0}")]
    InvalidPath(String),
    #[error("remote hub error ({code}): {message}")]
    Remote { code: u32, message: String },
    #[error("integrity verification failed for '{path}': expected {expected}, got {actual}")]
    Integrity {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("checkpoint error: {0}")]
    Ckpt(#[from] epochfork_ckpt::CkptError),
    #[error("store error: {0}")]
    Store(#[from] StoreError),
}

impl From<PathSafetyError> for HubError {
    fn from(e: PathSafetyError) -> Self {
        HubError::InvalidPath(e.to_string())
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct UploadTargetLock {
    table: UploadLockTable,
    target: PathBuf,
    lease_id: u64,
}

impl UploadTargetLock {
    fn renew(&self, lease_ttl: Duration) {
        let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.get_mut(&self.target) {
            if entry.0 == self.lease_id {
                entry.1 = Instant::now() + lease_ttl;
            }
        }
    }
}

impl Drop for UploadTargetLock {
    fn drop(&mut self) {
        let mut guard = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((id, _)) = guard.get(&self.target) {
            if *id == self.lease_id {
                guard.remove(&self.target);
            }
        }
    }
}

async fn acquire_upload_lock(
    table: &UploadLockTable,
    target: PathBuf,
    lease_ttl: Duration,
) -> Option<UploadTargetLock> {
    let lease_id = UPLOAD_LOCK_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
    for attempt in 0..UPLOAD_LOCK_MAX_ATTEMPTS {
        {
            let now = Instant::now();
            let mut guard = table.lock().unwrap_or_else(|e| e.into_inner());
            let occupied = guard
                .get(&target)
                .map_or(false, |&(_, expires_at)| expires_at > now);
            if !occupied {
                guard.insert(target.clone(), (lease_id, now + lease_ttl));
                return Some(UploadTargetLock {
                    table: Arc::clone(table),
                    target,
                    lease_id,
                });
            }
        }
        if attempt + 1 < UPLOAD_LOCK_MAX_ATTEMPTS {
            tokio::time::sleep(UPLOAD_LOCK_RETRY_TICK).await;
        }
    }
    None
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn join_contained(root: &Path, rel: &Path) -> Result<PathBuf, HubError> {
    if rel.is_absolute() || rel.as_os_str().is_empty() {
        return Err(HubError::InvalidPath(rel.display().to_string()));
    }
    for comp in rel.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(HubError::InvalidPath(rel.display().to_string()));
        }
    }
    let candidate = root.join(rel);
    ensure_contained_under(root, &candidate)?;
    Ok(candidate)
}

fn ensure_contained_under(root: &Path, candidate: &Path) -> Result<(), HubError> {
    let norm_root = normalize_lexical(root);
    let norm_cand = normalize_lexical(candidate);
    if !norm_cand.starts_with(&norm_root) || norm_cand == norm_root {
        return Err(HubError::InvalidPath(format!(
            "path '{}' escapes root '{}'",
            candidate.display(),
            root.display()
        )));
    }
    // Reject symlinks on any existing prefix beneath `root` (BUG-19).
    if let Ok(rel) = norm_cand.strip_prefix(&norm_root) {
        let mut cur = norm_root.clone();
        for comp in rel.components() {
            cur.push(comp);
            if let Ok(meta) = fs::symlink_metadata(&cur) {
                if meta.file_type().is_symlink() {
                    return Err(HubError::InvalidPath(format!(
                        "symlink traversal rejected at '{}'",
                        cur.display()
                    )));
                }
            } else {
                break;
            }
        }
    }
    Ok(())
}

fn is_valid_blake3_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn blake3_file_hex(path: &Path) -> Result<(u64, String), std::io::Error> {
    let mut f = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize().as_bytes())))
}

fn cached_blake3_for_file(
    cache: &DigestCache,
    hash_counter: &AtomicU64,
    path: &Path,
    file: &mut File,
    len: u64,
    mtime: Option<SystemTime>,
) -> Result<String, std::io::Error> {
    let start_gen = {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if mtime.is_some() {
            if let Some(entry) = guard.entries.get(path) {
                if entry.len == len && entry.mtime == mtime {
                    return Ok(entry.digest.clone());
                }
            }
        }
        guard.generation
    };
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    hash_counter.fetch_add(1, Ordering::Relaxed);
    let digest = hex::encode(hasher.finalize().as_bytes());
    if mtime.is_some() {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        // Never overwrite a fresher generation committed concurrently by CkptCommit (BUG-19).
        let stale = guard
            .entries
            .get(path)
            .map_or(false, |e| e.generation > start_gen);
        if !stale {
            if guard.entries.len() >= DIGEST_CACHE_MAX_ENTRIES && !guard.entries.contains_key(path)
            {
                guard.entries.clear();
            }
            let gen = start_gen;
            guard.entries.insert(
                path.to_path_buf(),
                DigestCacheEntry {
                    len,
                    mtime,
                    generation: gen,
                    digest: digest.clone(),
                },
            );
        }
    }
    Ok(digest)
}

fn auth_digest(token: &str) -> String {
    hex::encode(blake3::derive_key("epochfork.net.auth.v1", token.as_bytes()))
}

fn validate_auth_token(token: &str) -> Result<(), HubError> {
    if token.trim().is_empty() {
        return Err(HubError::AuthFailed(
            "auth_token must not be empty or whitespace-only".into(),
        ));
    }
    Ok(())
}

#[derive(Clone)]
pub struct HubConfig {
    pub store_root: PathBuf,
    pub ckpt_root: PathBuf,
    pub auth_token: String,
}

#[derive(Debug, Clone)]
pub struct HubLimits {
    pub max_connections: usize,
    pub pre_auth_max_connections: usize,
    pub handshake_timeout: Duration,
    pub idle_timeout: Duration,
    pub io_timeout: Duration,
    pub upload_lock_lease_ttl: Duration,
    pub shutdown_drain_timeout: Duration,
    pub initial_credit_bytes: u64,
    pub max_uploads_per_connection: usize,
}

impl Default for HubLimits {
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            pre_auth_max_connections: DEFAULT_PRE_AUTH_MAX_CONNECTIONS,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            io_timeout: DEFAULT_IO_TIMEOUT,
            upload_lock_lease_ttl: DEFAULT_UPLOAD_LOCK_LEASE_TTL,
            shutdown_drain_timeout: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT,
            initial_credit_bytes: INITIAL_CREDIT_BYTES,
            max_uploads_per_connection: MAX_UPLOADS_PER_CONNECTION,
        }
    }
}

struct HubState {
    cfg: HubConfig,
    limits: HubLimits,
    digest_cache: DigestCache,
    digest_hash_computations: Arc<AtomicU64>,
    active_upload_targets: UploadLockTable,
    authed_sem: Arc<Semaphore>,
}

pub struct RunningHub {
    pub addr: SocketAddr,
    pub cert_blake3_hex: String,
    shutdown_tx: Option<watch::Sender<bool>>,
    join: Option<tokio::task::JoinHandle<()>>,
    digest_hash_computations: Arc<AtomicU64>,
}

impl RunningHub {
    pub fn digest_hash_count(&self) -> u64 {
        self.digest_hash_computations.load(Ordering::Relaxed)
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(j) = self.join.take() {
            let _ = j.await;
        }
    }
}

/// Spawns the TLS 1.3 EpochFork Hub server on `bind_addr` with default connection/timeout limits.
pub async fn start_hub(bind_addr: &str, cfg: HubConfig) -> Result<RunningHub, HubError> {
    start_hub_with_limits(bind_addr, cfg, HubLimits::default()).await
}

/// Spawns the TLS 1.3 EpochFork Hub server on `bind_addr` with explicit DoS and flow-control limits.
pub async fn start_hub_with_limits(
    bind_addr: &str,
    cfg: HubConfig,
    limits: HubLimits,
) -> Result<RunningHub, HubError> {
    validate_auth_token(&cfg.auth_token)?;

    fs::create_dir_all(cfg.store_root.join("shards"))?;
    fs::create_dir_all(cfg.store_root.join("views"))?;
    fs::create_dir_all(&cfg.ckpt_root)?;

    let tls = generate_tls13_server_config(vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
    ])?;
    let cert_blake3_hex = tls.cert_blake3_hex.clone();
    let acceptor = TlsAcceptor::from(tls.config);

    let listener = TcpListener::bind(bind_addr).await?;
    let addr = listener.local_addr()?;

    let digest_hash_computations = Arc::new(AtomicU64::new(0));
    let authed_sem = Arc::new(Semaphore::new(limits.max_connections.max(1)));
    // Separate pre-auth concurrency budget so unauthenticated slowloris sockets cannot starve
    // authenticated workers (BUG-09).
    let pre_auth_cap = limits.pre_auth_max_connections.max(1).min(limits.max_connections.max(1));
    let pre_auth_sem = Arc::new(Semaphore::new(pre_auth_cap));
    let state = Arc::new(HubState {
        cfg,
        limits,
        digest_cache: Arc::new(Mutex::new(DigestCacheState {
            generation: 1,
            entries: HashMap::new(),
        })),
        digest_hash_computations: Arc::clone(&digest_hash_computations),
        active_upload_targets: Arc::new(Mutex::new(HashMap::new())),
        authed_sem,
    });
    let (shutdown_tx, mut shutdown_rx) = watch::channel(false);

    let join = tokio::spawn(async move {
        let mut join_set = JoinSet::new();
        loop {
            let pre_permit = tokio::select! {
                _ = shutdown_rx.changed() => break,
                res = Arc::clone(&pre_auth_sem).acquire_owned() => match res {
                    Ok(p) => p,
                    Err(_) => break,
                },
            };

            let accepted = tokio::select! {
                _ = shutdown_rx.changed() => {
                    drop(pre_permit);
                    break;
                }
                res = listener.accept() => res,
            };

            let (stream, _peer) = match accepted {
                Ok(pair) => pair,
                Err(_) => {
                    drop(pre_permit);
                    tokio::select! {
                        _ = shutdown_rx.changed() => break,
                        _ = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => continue,
                    }
                }
            };
            configure_tcp_socket(&stream);

            // Reap finished tasks so JoinSet never accumulates completed handles.
            while join_set.try_join_next().is_some() {}

            let acc = acceptor.clone();
            let st = Arc::clone(&state);
            let mut conn_shutdown = shutdown_rx.clone();
            join_set.spawn(async move {
                let tls_res = tokio::select! {
                    _ = conn_shutdown.changed() => return,
                    res = tokio::time::timeout(st.limits.handshake_timeout, acc.accept(stream)) => res,
                };
                let Ok(Ok(tls_stream)) = tls_res else { return };
                let _ = handle_connection(tls_stream, st, pre_permit, conn_shutdown).await;
            });
        }

        // Stop accepting new sockets before draining active connection tasks.
        drop(listener);
        let drain_timeout = state.limits.shutdown_drain_timeout;
        let _ = tokio::time::timeout(drain_timeout, async {
            while join_set.join_next().await.is_some() {}
        })
        .await;
        join_set.abort_all();
        while join_set.join_next().await.is_some() {}
    });

    Ok(RunningHub {
        addr,
        cert_blake3_hex,
        shutdown_tx: Some(shutdown_tx),
        join: Some(join),
        digest_hash_computations,
    })
}

async fn write_frame_timed<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    frame: &Frame,
    mac_key: Option<&[u8; 32]>,
    timeout: Duration,
) -> Result<(), HubError> {
    tokio::time::timeout(timeout, write_frame(w, frame, mac_key))
        .await
        .map_err(|_| {
            HubError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "frame write timed out",
            ))
        })??;
    Ok(())
}

async fn send_err<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    stream_id: u32,
    seq: &mut u64,
    mac_key: Option<&[u8; 32]>,
    code: u32,
    message: impl Into<String>,
) -> Result<(), HubError> {
    *seq += 1;
    let frame = Frame {
        stream_id,
        msg_type: MsgType::Error,
        flags: if mac_key.is_some() { FLAG_MAC } else { 0 },
        seq: *seq,
        payload: encode_cbor(&ErrorMsg {
            code,
            message: message.into(),
        })?,
    };
    write_frame_timed(w, &frame, mac_key, DEFAULT_IO_TIMEOUT).await?;
    Ok(())
}

// Field declaration order matters: `file` drops (closing OS handle) BEFORE `_lock` releases target!
struct ActiveUpload {
    run_id: String,
    branch: String,
    rel_path: String,
    total_size: u64,
    expected_blake3_hex: String,
    final_path: PathBuf,
    part_path: PathBuf,
    file: Option<File>,
    written_offset: u64,
    _lock: UploadTargetLock,
}

async fn handle_connection(
    mut stream: tokio_rustls::server::TlsStream<TcpStream>,
    state: Arc<HubState>,
    pre_auth_permit: tokio::sync::OwnedSemaphorePermit,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<(), HubError> {
    let mac_key = derive_mac_key(&state.cfg.auth_token);
    let expected_auth = auth_digest(&state.cfg.auth_token);
    let initial_credit = state.limits.initial_credit_bytes.max(1);
    let io_timeout = state.limits.io_timeout;
    let idle_timeout = state.limits.idle_timeout;
    let lease_ttl = state.limits.upload_lock_lease_ttl;
    let mut seq = 0u64;

    // 1. Mandatory authenticated Hello handshake on Control Stream 0 (bounded to 64 KiB + timeout)
    let (hello_frame, hello_mac_valid) = tokio::select! {
        _ = shutdown_rx.changed() => return Ok(()),
        res = tokio::time::timeout(
            state.limits.handshake_timeout,
            read_hello_frame_checked(&mut stream, &mac_key, MAX_PRE_AUTH_PAYLOAD_BYTES),
        ) => {
            match res {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => return Err(HubError::Proto(e)),
                Err(_) => return Err(HubError::AuthFailed("handshake timed out".into())),
            }
        }
    };

    if hello_frame.msg_type != MsgType::Hello || hello_frame.stream_id != CONTROL_STREAM {
        let _ = send_err(
            &mut stream,
            CONTROL_STREAM,
            &mut seq,
            if hello_mac_valid { Some(&mac_key) } else { None },
            400,
            "expected Hello",
        )
        .await;
        return Err(HubError::AuthFailed("expected Hello".into()));
    }
    let hello: HelloMsg = decode_cbor(&hello_frame.payload)?;
    if hello.protocol_version != 1 {
        let _ = send_err(
            &mut stream,
            CONTROL_STREAM,
            &mut seq,
            if hello_mac_valid { Some(&mac_key) } else { None },
            400,
            format!("unsupported protocol_version {}", hello.protocol_version),
        )
        .await;
        return Err(HubError::AuthFailed(format!(
            "unsupported protocol_version {}",
            hello.protocol_version
        )));
    }
    if !hello_mac_valid
        || !constant_time_eq_bytes(hello.auth_digest_hex.as_bytes(), expected_auth.as_bytes())
    {
        // Send crisp unauthenticated Error(401) over TLS 1.3 so wrong-token clients get 401
        // rather than UnexpectedEof (BUG-19).
        let _ = send_err(
            &mut stream,
            CONTROL_STREAM,
            &mut seq,
            None,
            401,
            "invalid token",
        )
        .await;
        return Err(HubError::AuthFailed("token mismatch".into()));
    }

    // Release the pre-auth handshake slot before waiting on an authenticated worker permit
    // so unauthenticated slowloris sockets never starve authenticated clients, while legitimate
    // clients cleanly queue up to `idle_timeout` when `max_connections` is saturated (BUG-19).
    drop(pre_auth_permit);
    let _authed_permit = tokio::select! {
        _ = shutdown_rx.changed() => return Ok(()),
        res = tokio::time::timeout(idle_timeout, Arc::clone(&state.authed_sem).acquire_owned()) => {
            match res {
                Ok(Ok(p)) => p,
                Ok(Err(_)) => return Ok(()),
                Err(_) => {
                    let _ = send_err(
                        &mut stream,
                        CONTROL_STREAM,
                        &mut seq,
                        Some(&mac_key),
                        503,
                        "hub connection limit reached",
                    )
                    .await;
                    return Err(HubError::Remote {
                        code: 503,
                        message: "hub connection limit reached".into(),
                    });
                }
            }
        }
    };

    seq += 1;
    write_frame_timed(
        &mut stream,
        &Frame {
            stream_id: CONTROL_STREAM,
            msg_type: MsgType::HelloAck,
            flags: FLAG_MAC,
            seq,
            payload: encode_cbor(&HelloAckMsg {
                accepted: true,
                initial_credit_bytes: initial_credit,
                server_note: "EpochFork Hub TLS 1.3 ready".into(),
            })?,
        },
        Some(&mac_key),
        io_timeout,
    )
    .await?;

    let mut uploads: HashMap<u32, ActiveUpload> = HashMap::new();
    let mut aborted_streams: HashSet<u32> = HashSet::new();
    let mut credits = CreditWindow::new();
    let mut last_client_seq: u64 = hello_frame.seq;

    // 2. Multiplexed RPC request loop (with post-auth idle timeout so dead workers release locks!)
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let frame = tokio::select! {
            _ = shutdown_rx.changed() => break,
            res = tokio::time::timeout(idle_timeout, read_frame(&mut stream, Some(&mac_key))) => match res {
                Ok(Ok(f)) => f,
                Ok(Err(ProtoError::Io(ref e))) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Ok(Err(e)) => return Err(HubError::Proto(e)),
                Err(_) => break, // Idle timeout reached: drop connection & release all UploadTargetLocks (BUG-09)
            },
        };
        if frame.seq != 0 && frame.seq <= last_client_seq {
            send_err(
                &mut stream,
                frame.stream_id,
                &mut seq,
                Some(&mac_key),
                400,
                format!(
                    "non-monotonic frame seq {} (last={last_client_seq})",
                    frame.seq
                ),
            )
            .await?;
            continue;
        }
        if frame.seq > last_client_seq {
            last_client_seq = frame.seq;
        }
        let sid = frame.stream_id;

        match frame.msg_type {
            MsgType::StreamReset => {
                uploads.remove(&sid);
                credits.remove(sid);
                aborted_streams.remove(&sid);
            }
            MsgType::CreditGrant => {
                // Clients may not self-grant server-side upload receive credits.
                send_err(
                    &mut stream,
                    sid,
                    &mut seq,
                    Some(&mac_key),
                    400,
                    "clients cannot self-grant server upload credits",
                )
                .await?;
            }
            MsgType::ViewGet => {
                let req: ViewGetReq = decode_cbor(&frame.payload)?;
                let view_name = match validate_view_name(&req.view_name) {
                    Ok(v) => v.to_string(),
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let store_root = state.cfg.store_root.clone();
                let vpath = match join_contained(
                    &store_root,
                    &Path::new("views").join(format!("{view_name}.cbor")),
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };

                let view_res = tokio::task::spawn_blocking(
                    move || -> Result<(Vec<u8>, Vec<(String, u64)>), (u32, String)> {
                        if !vpath.exists() {
                            return Err((404, format!("view '{view_name}' not found")));
                        }
                        let manifest_cbor = fs::read(&vpath).map_err(|e| {
                            (500, format!("failed to read view '{view_name}': {e}"))
                        })?;
                        let vm: ViewManifest = decode_cbor(&manifest_cbor).map_err(|e| {
                            (500, format!("corrupt view manifest '{view_name}': {e}"))
                        })?;
                        if vm.name != view_name || vm.compute_hash() != vm.view_hash {
                            return Err((
                                500,
                                format!("view '{view_name}' manifest failed integrity verification"),
                            ));
                        }
                        let mut shard_sizes = Vec::with_capacity(vm.shards.len());
                        for s in &vm.shards {
                            let valid_sid = validate_shard_id(&s.shard_id).map_err(|e| {
                                (500, format!("invalid shard_id in manifest: {e}"))
                            })?;
                            let sp = join_contained(
                                &store_root,
                                &Path::new("shards").join(format!("{valid_sid}.epfk")),
                            )
                            .map_err(|e| (500, e.to_string()))?;
                            let meta = fs::metadata(&sp).map_err(|e| {
                                let code = if e.kind() == std::io::ErrorKind::NotFound {
                                    404
                                } else {
                                    500
                                };
                                (
                                    code,
                                    format!("shard '{valid_sid}' missing or unreadable: {e}"),
                                )
                            })?;
                            if !meta.is_file() || meta.len() == 0 {
                                return Err((
                                    500,
                                    format!("shard '{valid_sid}' is empty or not a regular file"),
                                ));
                            }
                            shard_sizes.push((valid_sid.to_string(), meta.len()));
                        }
                        Ok((manifest_cbor, shard_sizes))
                    },
                )
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?;

                let (manifest_cbor, shard_sizes) = match view_res {
                    Ok(ok) => ok,
                    Err((code, msg)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), code, msg).await?;
                        continue;
                    }
                };

                seq += 1;
                write_frame(
                    &mut stream,
                    &Frame {
                        stream_id: sid,
                        msg_type: MsgType::ViewResp,
                        flags: FLAG_MAC | FLAG_EOS,
                        seq,
                        payload: encode_cbor(&ViewGetResp {
                            view_name: req.view_name,
                            manifest_cbor,
                            shard_sizes,
                        })?,
                    },
                    Some(&mac_key),
                )
                .await?;
            }
            MsgType::ShardChunkReq => {
                let req: ShardChunkReq = decode_cbor(&frame.payload)?;
                let safe_id = match validate_shard_id(&req.shard_id) {
                    Ok(id) => id.to_string(),
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let sp = match join_contained(
                    &state.cfg.store_root,
                    &Path::new("shards").join(format!("{safe_id}.epfk")),
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let req_offset = req.offset;
                let req_len = req.length;
                let shard_res = tokio::task::spawn_blocking(
                    move || -> Result<(u64, Vec<u8>), (u32, String)> {
                        let mut f = match File::open(&sp) {
                            Ok(f) => f,
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                return Err((404, format!("shard '{safe_id}' not found")));
                            }
                            Err(e) => {
                                return Err((
                                    500,
                                    format!("failed to open shard '{safe_id}': {e}"),
                                ));
                            }
                        };
                        let meta = f.metadata().map_err(|e| (500, e.to_string()))?;
                        let total_size = meta.len();
                        if !meta.is_file() || total_size == 0 {
                            return Err((500, format!("shard '{safe_id}' is empty")));
                        }
                        if req_offset > total_size {
                            return Err((
                                416,
                                format!("offset {req_offset} past shard size {total_size}"),
                            ));
                        }
                        let to_read = (req_len as usize)
                            .min(4 * 1024 * 1024)
                            .min(total_size.saturating_sub(req_offset) as usize);
                        let mut buf = vec![0u8; to_read];
                        if to_read > 0 {
                            f.seek(SeekFrom::Start(req_offset))
                                .map_err(|e| (500, e.to_string()))?;
                            f.read_exact(&mut buf).map_err(|e| (500, e.to_string()))?;
                        }
                        Ok((total_size, buf))
                    },
                )
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?;

                let (total_size, buf) = match shard_res {
                    Ok(ok) => ok,
                    Err((code, msg)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), code, msg).await?;
                        continue;
                    }
                };

                seq += 1;
                write_frame(
                    &mut stream,
                    &Frame {
                        stream_id: sid,
                        msg_type: MsgType::ShardChunkResp,
                        flags: FLAG_MAC,
                        seq,
                        payload: encode_cbor(&ShardChunkResp {
                            shard_id: req.shard_id,
                            offset: req.offset,
                            total_size,
                            data: buf,
                        })?,
                    },
                    Some(&mac_key),
                )
                .await?;
            }
            MsgType::CkptUploadInit => {
                let req: CkptUploadInitReq = decode_cbor(&frame.payload)?;
                if uploads.contains_key(&sid) {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "stream already has an active upload",
                    )
                    .await?;
                    continue;
                }
                if uploads.len() >= state.limits.max_uploads_per_connection {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        429,
                        "too many concurrent active uploads on connection",
                    )
                    .await?;
                    continue;
                }
                if !is_valid_blake3_hex(&req.expected_blake3_hex) {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "expected_blake3_hex must be 64 lowercase hex characters",
                    )
                    .await?;
                    continue;
                }
                let (run_id, branch, rel) = match (
                    validate_path_component("run_id", &req.run_id),
                    validate_path_component("branch", &req.branch),
                    validate_rel_path("rel_path", &req.rel_path),
                ) {
                    (Ok(r), Ok(b), Ok(p)) => (r.to_string(), b.to_string(), p),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let rel_under_ckpt = Path::new(&run_id).join("branches").join(&branch).join(&rel);
                let final_path = match join_contained(&state.cfg.ckpt_root, &rel_under_ckpt) {
                    Ok(p) => p,
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let fname = match final_path.file_name().and_then(|s| s.to_str()) {
                    Some(f) if !f.is_empty() => f.to_string(),
                    _ => {
                        send_err(
                            &mut stream,
                            sid,
                            &mut seq,
                            Some(&mac_key),
                            400,
                            "invalid upload filename",
                        )
                        .await?;
                        continue;
                    }
                };
                let digest16 = &req.expected_blake3_hex[..16];
                let part_path = final_path.with_file_name(format!(".upload_{fname}.{digest16}.part"));
                if let Err(e) = ensure_contained_under(&state.cfg.ckpt_root, &part_path) {
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                        .await?;
                    continue;
                }

                aborted_streams.remove(&sid);
                let Some(target_lock) = acquire_upload_lock(
                    &state.active_upload_targets,
                    final_path.clone(),
                    lease_ttl,
                )
                .await
                else {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        409,
                        format!("upload already in progress for '{}'", req.rel_path),
                    )
                    .await?;
                    continue;
                };

                let final_clone = final_path.clone();
                let part_clone = part_path.clone();
                let total_size = req.total_size;
                let expected_hex = req.expected_blake3_hex.clone();
                let digest_cache = Arc::clone(&state.digest_cache);
                let hash_counter = Arc::clone(&state.digest_hash_computations);

                enum InitOutcome {
                    AlreadyCommitted(u64),
                    OpenPart { file: File, resume_offset: u64 },
                }

                let init_res = match tokio::task::spawn_blocking(move || -> Result<InitOutcome, std::io::Error> {
                    if let Some(parent) = final_clone.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    if final_clone.exists() {
                        if let Ok(mut existing) = File::open(&final_clone) {
                            if let Ok(meta) = existing.metadata() {
                                if meta.is_file() && meta.len() == total_size {
                                    let mtime = meta.modified().ok();
                                    if let Ok(digest) = cached_blake3_for_file(
                                        &digest_cache,
                                        &hash_counter,
                                        &final_clone,
                                        &mut existing,
                                        total_size,
                                        mtime,
                                    ) {
                                        if digest == expected_hex {
                                            return Ok(InitOutcome::AlreadyCommitted(total_size));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut file = OpenOptions::new()
                        .create(true)
                        .read(true)
                        .write(true)
                        .open(&part_clone)?;
                    let mut resume_offset = file.metadata()?.len();
                    if resume_offset > total_size {
                        file.set_len(0)?;
                        resume_offset = 0;
                    }
                    file.seek(SeekFrom::Start(resume_offset))?;
                    Ok(InitOutcome::OpenPart {
                        file,
                        resume_offset,
                    })
                })
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?
                {
                    Ok(ok) => ok,
                    Err(e) => {
                        drop(target_lock);
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 500, e.to_string())
                            .await?;
                        continue;
                    }
                };

                match init_res {
                    InitOutcome::AlreadyCommitted(sz) => {
                        drop(target_lock);
                        seq += 1;
                        write_frame(
                            &mut stream,
                            &Frame {
                                stream_id: sid,
                                msg_type: MsgType::CkptUploadAck,
                                flags: FLAG_MAC | FLAG_EOS,
                                seq,
                                payload: encode_cbor(&CkptUploadAckResp {
                                    already_committed: true,
                                    resume_offset: sz,
                                    credit_bytes: initial_credit,
                                })?,
                            },
                            Some(&mac_key),
                        )
                        .await?;
                    }
                    InitOutcome::OpenPart {
                        file,
                        resume_offset,
                    } => {
                        uploads.insert(
                            sid,
                            ActiveUpload {
                                run_id,
                                branch,
                                rel_path: req.rel_path,
                                total_size,
                                expected_blake3_hex: req.expected_blake3_hex,
                                final_path,
                                part_path,
                                file: Some(file),
                                written_offset: resume_offset,
                                _lock: target_lock,
                            },
                        );
                        credits.remove(sid);
                        credits.grant(sid, initial_credit);

                        seq += 1;
                        write_frame(
                            &mut stream,
                            &Frame {
                                stream_id: sid,
                                msg_type: MsgType::CkptUploadAck,
                                flags: FLAG_MAC,
                                seq,
                                payload: encode_cbor(&CkptUploadAckResp {
                                    already_committed: false,
                                    resume_offset,
                                    credit_bytes: initial_credit,
                                })?,
                            },
                            Some(&mac_key),
                        )
                        .await?;
                    }
                }
            }
            MsgType::CkptChunk => {
                let msg: CkptChunkMsg = decode_cbor(&frame.payload)?;
                if aborted_streams.contains(&sid) {
                    // Squelch trailing pipelined chunks after an earlier error on this stream (BUG-10).
                    continue;
                }
                let Some(up) = uploads.get_mut(&sid) else {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "no active upload on stream",
                    )
                    .await?;
                    continue;
                };
                up._lock.renew(lease_ttl);

                let chunk_len = msg.data.len() as u64;
                let avail_before = credits.available(sid);
                if !credits.try_consume(sid, chunk_len) {
                    uploads.remove(&sid);
                    credits.remove(sid);
                    aborted_streams.insert(sid);
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        429,
                        format!(
                            "flow-control credit exceeded on stream {sid}: chunk {chunk_len}B > available {avail_before}B"
                        ),
                    )
                    .await?;
                    continue;
                }

                let end_offset = match msg.offset.checked_add(chunk_len) {
                    Some(end) if msg.offset == up.written_offset && end <= up.total_size => end,
                    _ => {
                        let expected_off = up.written_offset;
                        let total_sz = up.total_size;
                        uploads.remove(&sid);
                        credits.remove(sid);
                        aborted_streams.insert(sid);
                        send_err(
                            &mut stream,
                            sid,
                            &mut seq,
                            Some(&mac_key),
                            400,
                            format!(
                                "invalid chunk range [{}..+{chunk_len}) for expected offset {expected_off} and total_size {total_sz}",
                                msg.offset
                            ),
                        )
                        .await?;
                        continue;
                    }
                };

                let Some(mut file) = up.file.take() else {
                    uploads.remove(&sid);
                    credits.remove(sid);
                    aborted_streams.insert(sid);
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        500,
                        "active upload file handle missing",
                    )
                    .await?;
                    continue;
                };
                let data = msg.data;
                let write_res = tokio::task::spawn_blocking(move || -> Result<File, std::io::Error> {
                    if !data.is_empty() {
                        file.write_all(&data)?;
                    }
                    Ok(file)
                })
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?;

                match write_res {
                    Ok(file) => {
                        up.file = Some(file);
                        up.written_offset = end_offset;
                    }
                    Err(e) => {
                        uploads.remove(&sid);
                        credits.remove(sid);
                        aborted_streams.insert(sid);
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 500, e.to_string())
                            .await?;
                        continue;
                    }
                }

                // Replenish flow-control credits cleanly as chunks are written.
                let avail_after = credits.available(sid);
                if avail_after <= initial_credit / 2 {
                    let add = initial_credit.saturating_sub(avail_after);
                    if add > 0 {
                        credits.grant(sid, add);
                        seq += 1;
                        write_frame(
                            &mut stream,
                            &Frame {
                                stream_id: CONTROL_STREAM,
                                msg_type: MsgType::CreditGrant,
                                flags: FLAG_MAC,
                                seq,
                                payload: encode_cbor(&CreditGrantMsg {
                                    target_stream: sid,
                                    add_bytes: add,
                                })?,
                            },
                            Some(&mac_key),
                        )
                        .await?;
                    }
                }
            }
            MsgType::CkptCommit => {
                let req: CkptCommitReq = decode_cbor(&frame.payload)?;
                if let Err(e) = validate_path_component("run_id", &req.run_id)
                    .and_then(|_| validate_path_component("branch", &req.branch))
                    .and_then(|_| validate_rel_path("rel_path", &req.rel_path))
                {
                    uploads.remove(&sid);
                    credits.remove(sid);
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                        .await?;
                    continue;
                }
                if !is_valid_blake3_hex(&req.expected_blake3_hex) {
                    uploads.remove(&sid);
                    credits.remove(sid);
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "expected_blake3_hex must be 64 lowercase hex characters",
                    )
                    .await?;
                    continue;
                }

                let Some(mut up) = uploads.remove(&sid) else {
                    credits.remove(sid);
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "no active upload to commit",
                    )
                    .await?;
                    continue;
                };
                credits.remove(sid);

                if req.run_id != up.run_id
                    || req.branch != up.branch
                    || req.rel_path != up.rel_path
                    || req.expected_blake3_hex != up.expected_blake3_hex
                {
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        400,
                        "commit metadata does not match active upload",
                    )
                    .await?;
                    continue;
                }

                let part_path = up.part_path.clone();
                let final_path = up.final_path.clone();
                let expected_size = up.total_size;
                let expected_hex = up.expected_blake3_hex.clone();
                let file_opt = up.file.take();
                let digest_cache = Arc::clone(&state.digest_cache);

                let commit_res = tokio::task::spawn_blocking(
                    move || -> Result<(u64, String), (u32, String)> {
                        if let Some(f) = file_opt {
                            f.sync_all().map_err(|e| (500, e.to_string()))?;
                            drop(f);
                        }
                        let (committed_bytes, verified_blake3_hex) =
                            blake3_file_hex(&part_path).map_err(|e| (500, e.to_string()))?;
                        if committed_bytes != expected_size {
                            let _ = fs::remove_file(&part_path);
                            return Err((
                                422,
                                format!(
                                    "size mismatch on commit: expected {expected_size} bytes, got {committed_bytes} bytes"
                                ),
                            ));
                        }
                        if verified_blake3_hex != expected_hex {
                            let _ = fs::remove_file(&part_path);
                            return Err((
                                422,
                                format!(
                                    "BLAKE3 mismatch on commit: expected {expected_hex}, got {verified_blake3_hex}"
                                ),
                            ));
                        }
                        atomic_replace(&part_path, &final_path)
                            .map_err(|e| (500, format!("atomic_replace failed: {e}")))?;

                        let mut cache_guard = digest_cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache_guard.generation = cache_guard.generation.wrapping_add(1);
                        let new_gen = cache_guard.generation;
                        cache_guard.entries.remove(&final_path);
                        if let Ok(meta) = fs::metadata(&final_path) {
                            if let Ok(mtime) = meta.modified() {
                                if cache_guard.entries.len() >= DIGEST_CACHE_MAX_ENTRIES {
                                    cache_guard.entries.clear();
                                }
                                cache_guard.entries.insert(
                                    final_path.clone(),
                                    DigestCacheEntry {
                                        len: committed_bytes,
                                        mtime: Some(mtime),
                                        generation: new_gen,
                                        digest: verified_blake3_hex.clone(),
                                    },
                                );
                            }
                        }
                        // Best-effort GC of stale `.upload_<fname>.*.part` files in parent dir.
                        if let (Some(parent), Some(fname)) =
                            (final_path.parent(), final_path.file_name().and_then(|s| s.to_str()))
                        {
                            let prefix = format!(".upload_{fname}.");
                            let now = SystemTime::now();
                            if let Ok(entries) = fs::read_dir(parent) {
                                for ent in entries.flatten() {
                                    let p = ent.path();
                                    let n = ent.file_name().to_string_lossy().to_string();
                                    if n.starts_with(&prefix) && n.ends_with(".part") {
                                        let is_old = ent
                                            .metadata()
                                            .ok()
                                            .and_then(|m| m.modified().ok())
                                            .and_then(|mt| now.duration_since(mt).ok())
                                            .map_or(false, |age| age > Duration::from_secs(300));
                                        if is_old {
                                            let _ = fs::remove_file(p);
                                        }
                                    }
                                }
                            }
                        }
                        Ok((committed_bytes, verified_blake3_hex))
                    },
                )
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?;

                // Explicitly drop `up` (releasing UploadTargetLock) after atomic_replace finishes.
                drop(up);

                let (committed_bytes, verified_blake3_hex) = match commit_res {
                    Ok(ok) => ok,
                    Err((code, msg)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), code, msg).await?;
                        continue;
                    }
                };

                seq += 1;
                write_frame(
                    &mut stream,
                    &Frame {
                        stream_id: sid,
                        msg_type: MsgType::CkptCommitAck,
                        flags: FLAG_MAC | FLAG_EOS,
                        seq,
                        payload: encode_cbor(&CkptCommitAckResp {
                            committed_bytes,
                            verified_blake3_hex,
                        })?,
                    },
                    Some(&mac_key),
                )
                .await?;
            }
            MsgType::CkptDownloadReq => {
                let req: CkptDownloadReq = decode_cbor(&frame.payload)?;
                let (run_id, branch, rel) = match (
                    validate_path_component("run_id", &req.run_id),
                    validate_path_component("branch", &req.branch),
                    validate_rel_path("rel_path", &req.rel_path),
                ) {
                    (Ok(r), Ok(b), Ok(p)) => (r.to_string(), b.to_string(), p),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };
                let rel_under_ckpt = Path::new(&run_id).join("branches").join(&branch).join(&rel);
                let fp = match join_contained(&state.cfg.ckpt_root, &rel_under_ckpt) {
                    Ok(p) => p,
                    Err(e) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, e.to_string())
                            .await?;
                        continue;
                    }
                };

                let req_offset = req.offset;
                let req_len = req.length;
                let digest_cache = Arc::clone(&state.digest_cache);
                let hash_counter = Arc::clone(&state.digest_hash_computations);

                let dl_res = tokio::task::spawn_blocking(
                    move || -> Result<Option<(u64, String, Vec<u8>)>, (u32, String)> {
                        let mut f = match File::open(&fp) {
                            Ok(f) => f,
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                            Err(e) => return Err((500, e.to_string())),
                        };
                        let meta = f.metadata().map_err(|e| (500, e.to_string()))?;
                        if !meta.is_file() {
                            return Ok(None);
                        }
                        let total_size = meta.len();
                        if req_offset > total_size {
                            return Err((
                                416,
                                format!("offset {req_offset} past file size {total_size}"),
                            ));
                        }
                        let mtime = meta.modified().ok();
                        let blake3_hex = cached_blake3_for_file(
                            &digest_cache,
                            &hash_counter,
                            &fp,
                            &mut f,
                            total_size,
                            mtime,
                        )
                        .map_err(|e| (500, e.to_string()))?;
                        let to_read = (req_len as usize)
                            .min(4 * 1024 * 1024)
                            .min(total_size.saturating_sub(req_offset) as usize);
                        let mut data = vec![0u8; to_read];
                        if to_read > 0 {
                            f.seek(SeekFrom::Start(req_offset))
                                .map_err(|e| (500, e.to_string()))?;
                            f.read_exact(&mut data).map_err(|e| (500, e.to_string()))?;
                        }
                        Ok(Some((total_size, blake3_hex, data)))
                    },
                )
                .await
                .map_err(|e| HubError::Io(std::io::Error::other(e.to_string())))?;

                let Some((total_size, blake3_hex, data)) = (match dl_res {
                    Ok(opt) => opt,
                    Err((code, msg)) => {
                        send_err(&mut stream, sid, &mut seq, Some(&mac_key), code, msg).await?;
                        continue;
                    }
                }) else {
                    seq += 1;
                    write_frame(
                        &mut stream,
                        &Frame {
                            stream_id: sid,
                            msg_type: MsgType::CkptDownloadResp,
                            flags: FLAG_MAC | FLAG_EOS,
                            seq,
                            payload: encode_cbor(&CkptDownloadResp {
                                exists: false,
                                offset: 0,
                                total_size: 0,
                                blake3_hex: String::new(),
                                data: Vec::new(),
                            })?,
                        },
                        Some(&mac_key),
                    )
                    .await?;
                    continue;
                };

                seq += 1;
                write_frame(
                    &mut stream,
                    &Frame {
                        stream_id: sid,
                        msg_type: MsgType::CkptDownloadResp,
                        flags: FLAG_MAC,
                        seq,
                        payload: encode_cbor(&CkptDownloadResp {
                            exists: true,
                            offset: req.offset,
                            total_size,
                            blake3_hex,
                            data,
                        })?,
                    },
                    Some(&mac_key),
                )
                .await?;
            }
            other => {
                send_err(
                    &mut stream,
                    sid,
                    &mut seq,
                    Some(&mac_key),
                    400,
                    format!("unexpected message {other:?}"),
                )
                .await?;
            }
        }
    }
    Ok(())
}

/// Authenticated TLS 1.3 EpochFork Hub client supporting credit-controlled shard pull
/// and resumable byte-range delta-checkpoint push/pull.
pub struct HubClient {
    addr: String,
    server_name: String,
    cert_blake3_hex: String,
    auth_token: String,
    mac_key: [u8; 32],
    stream: Option<tokio_rustls::client::TlsStream<TcpStream>>,
    seq: u64,
    next_stream_id: u32,
    credits: CreditWindow,
    io_timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct UploadSummary {
    pub files_uploaded: usize,
    pub total_bytes_sent: u64,
    pub resumed_bytes: u64,
    pub skipped_already_committed: usize,
}

impl HubClient {
    pub async fn connect(
        addr: &str,
        cert_blake3_hex: &str,
        auth_token: &str,
    ) -> Result<Self, HubError> {
        Self::connect_with_sni(addr, "localhost", cert_blake3_hex, auth_token).await
    }

    pub async fn connect_with_sni(
        addr: &str,
        server_name: &str,
        cert_blake3_hex: &str,
        auth_token: &str,
    ) -> Result<Self, HubError> {
        validate_auth_token(auth_token)?;
        let io_timeout = DEFAULT_IO_TIMEOUT;
        let tls_cfg = build_tls13_client_config(cert_blake3_hex)?;
        let connector = TlsConnector::from(tls_cfg);
        let tcp = tokio::time::timeout(DEFAULT_HANDSHAKE_TIMEOUT, TcpStream::connect(addr))
            .await
            .map_err(|_| {
                HubError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "hub TCP connect timed out",
                ))
            })??;
        configure_tcp_socket(&tcp);
        let sni = ServerName::try_from(server_name.to_string())
            .map_err(|e| HubError::Tls(TlsError::Config(e.to_string())))?;
        let mut tls_stream =
            tokio::time::timeout(DEFAULT_HANDSHAKE_TIMEOUT, connector.connect(sni, tcp))
                .await
                .map_err(|_| {
                    HubError::Io(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "hub TLS handshake timed out",
                    ))
                })??;

        let mac_key = derive_mac_key(auth_token);
        let mut seq = 1u64;
        write_frame_timed(
            &mut tls_stream,
            &Frame {
                stream_id: CONTROL_STREAM,
                msg_type: MsgType::Hello,
                flags: FLAG_MAC,
                seq,
                payload: encode_cbor(&HelloMsg {
                    protocol_version: 1,
                    client_id: "epochfork-client".into(),
                    auth_digest_hex: auth_digest(auth_token),
                })?,
            },
            Some(&mac_key),
            io_timeout,
        )
        .await?;

        let (ack_frame, ack_mac_valid) = tokio::time::timeout(
            DEFAULT_HANDSHAKE_TIMEOUT,
            read_hello_frame_checked(&mut tls_stream, &mac_key, MAX_PRE_AUTH_PAYLOAD_BYTES),
        )
        .await
        .map_err(|_| {
            HubError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "hub HelloAck timed out",
            ))
        })??;
        if ack_frame.msg_type == MsgType::Error {
            let em: ErrorMsg = decode_cbor(&ack_frame.payload)?;
            return Err(HubError::Remote {
                code: em.code,
                message: em.message,
            });
        }
        if !ack_mac_valid {
            return Err(HubError::Proto(ProtoError::MacInvalid));
        }
        if ack_frame.stream_id != CONTROL_STREAM || ack_frame.msg_type != MsgType::HelloAck {
            return Err(HubError::Proto(ProtoError::UnexpectedFrame {
                expected_stream: CONTROL_STREAM,
                actual_stream: ack_frame.stream_id,
                expected_type: MsgType::HelloAck,
                actual_type: ack_frame.msg_type,
            }));
        }
        let ack: HelloAckMsg = decode_cbor(&ack_frame.payload)?;
        if !ack.accepted {
            return Err(HubError::AuthFailed(ack.server_note));
        }
        let mut credits = CreditWindow::new();
        credits.grant(CONTROL_STREAM, ack.initial_credit_bytes);
        seq += 1;

        Ok(Self {
            addr: addr.to_string(),
            server_name: server_name.to_string(),
            cert_blake3_hex: cert_blake3_hex.to_string(),
            auth_token: auth_token.to_string(),
            mac_key,
            stream: Some(tls_stream),
            seq,
            next_stream_id: 1,
            credits,
            io_timeout,
        })
    }

    pub async fn reconnect(&mut self) -> Result<(), HubError> {
        // Cleanly shut down and drop the old TLS stream BEFORE opening the fresh connection.
        if let Some(mut old) = self.stream.take() {
            let _ = old.shutdown().await;
            drop(old);
        }
        self.credits = CreditWindow::new();
        let fresh = Self::connect_with_sni(
            &self.addr,
            &self.server_name,
            &self.cert_blake3_hex,
            &self.auth_token,
        )
        .await?;
        self.stream = fresh.stream;
        self.seq = fresh.seq;
        self.credits = fresh.credits;
        Ok(())
    }

    fn stream_mut(&mut self) -> Result<&mut tokio_rustls::client::TlsStream<TcpStream>, HubError> {
        self.stream.as_mut().ok_or_else(|| {
            HubError::Io(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "hub client stream is disconnected",
            ))
        })
    }

    fn alloc_stream_id(&mut self) -> u32 {
        let id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        id
    }

    async fn send_frame(&mut self, frame: &Frame) -> Result<(), HubError> {
        let mac_key = self.mac_key;
        let timeout = self.io_timeout;
        write_frame_timed(self.stream_mut()?, frame, Some(&mac_key), timeout).await
    }

    async fn send_stream_reset(&mut self, sid: u32) {
        self.seq += 1;
        let f = Frame {
            stream_id: sid,
            msg_type: MsgType::StreamReset,
            flags: FLAG_MAC | FLAG_EOS,
            seq: self.seq,
            payload: Vec::new(),
        };
        let _ = self.send_frame(&f).await;
    }

    async fn read_frame_timed(&mut self) -> Result<Frame, HubError> {
        let mac_key = self.mac_key;
        let timeout = self.io_timeout;
        let f = tokio::time::timeout(timeout, read_frame(self.stream_mut()?, Some(&mac_key)))
            .await
            .map_err(|_| {
                HubError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "hub frame read timed out",
                ))
            })??;
        Ok(f)
    }

    async fn read_expected(
        &mut self,
        expected_sid: u32,
        expected_msg_type: MsgType,
    ) -> Result<Frame, HubError> {
        let mut credit_frames = 0usize;
        loop {
            let f = self.read_frame_timed().await?;
            if f.stream_id == CONTROL_STREAM && f.msg_type == MsgType::CreditGrant {
                credit_frames += 1;
                if credit_frames > MAX_CONSECUTIVE_CREDIT_FRAMES {
                    return Err(HubError::Remote {
                        code: 400,
                        message: "exceeded max consecutive CreditGrant frames".into(),
                    });
                }
                let g: CreditGrantMsg = decode_cbor(&f.payload)?;
                if g.add_bytes == 0 {
                    return Err(HubError::Remote {
                        code: 400,
                        message: "hub sent zero-byte credit grant".into(),
                    });
                }
                if g.target_stream == expected_sid || g.target_stream == CONTROL_STREAM {
                    self.credits.grant(g.target_stream, g.add_bytes);
                }
                continue;
            }
            if f.msg_type == MsgType::Error {
                let em: ErrorMsg = decode_cbor(&f.payload)?;
                return Err(HubError::Remote {
                    code: em.code,
                    message: em.message,
                });
            }
            if f.stream_id != expected_sid || f.msg_type != expected_msg_type {
                return Err(HubError::Proto(ProtoError::UnexpectedFrame {
                    expected_stream: expected_sid,
                    actual_stream: f.stream_id,
                    expected_type: expected_msg_type,
                    actual_type: f.msg_type,
                }));
            }
            return Ok(f);
        }
    }

    async fn wait_for_credit(&mut self, sid: u32) -> Result<(), HubError> {
        let mut irrelevant = 0usize;
        while self.credits.available(sid) == 0 {
            let f = self.read_frame_timed().await?;
            if f.msg_type == MsgType::Error {
                let em: ErrorMsg = decode_cbor(&f.payload)?;
                return Err(HubError::Remote {
                    code: em.code,
                    message: em.message,
                });
            }
            if f.stream_id == CONTROL_STREAM && f.msg_type == MsgType::CreditGrant {
                let g: CreditGrantMsg = decode_cbor(&f.payload)?;
                if g.add_bytes == 0 {
                    return Err(HubError::Remote {
                        code: 400,
                        message: "hub sent zero-byte credit grant".into(),
                    });
                }
                if g.target_stream == sid {
                    self.credits.grant(g.target_stream, g.add_bytes);
                } else {
                    irrelevant += 1;
                    if irrelevant > MAX_CONSECUTIVE_CREDIT_FRAMES {
                        return Err(HubError::Remote {
                            code: 400,
                            message: "hub stalled credit grants for active stream".into(),
                        });
                    }
                }
                continue;
            }
            return Err(HubError::Proto(ProtoError::UnexpectedFrame {
                expected_stream: CONTROL_STREAM,
                actual_stream: f.stream_id,
                expected_type: MsgType::CreditGrant,
                actual_type: f.msg_type,
            }));
        }
        Ok(())
    }

    pub fn tracked_credit_streams(&self) -> usize {
        self.credits.tracked_streams()
    }

    /// Streams an MVCC view manifest + all missing `.epfk` shards into a bounded local LRU cache.
    pub async fn sync_view_to_cache(
        &mut self,
        view_name: &str,
        cache: &mut LocalLruCache,
    ) -> Result<ViewManifest, HubError> {
        let valid_view = validate_view_name(view_name)?;
        let sid = self.alloc_stream_id();
        self.seq += 1;
        let req_frame = Frame {
            stream_id: sid,
            msg_type: MsgType::ViewGet,
            flags: FLAG_MAC,
            seq: self.seq,
            payload: encode_cbor(&ViewGetReq {
                view_name: valid_view.to_string(),
            })?,
        };
        self.send_frame(&req_frame).await?;

        let resp_frame = self.read_expected(sid, MsgType::ViewResp).await?;
        let resp: ViewGetResp = decode_cbor(&resp_frame.payload)?;
        let vm: ViewManifest = decode_cbor(&resp.manifest_cbor)?;

        if resp.view_name != valid_view || vm.name != valid_view {
            return Err(HubError::Integrity {
                path: valid_view.to_string(),
                expected: valid_view.to_string(),
                actual: vm.name,
            });
        }
        let computed_hash = vm.compute_hash();
        if computed_hash != vm.view_hash {
            return Err(HubError::Integrity {
                path: valid_view.to_string(),
                expected: hex::encode(vm.view_hash),
                actual: hex::encode(computed_hash),
            });
        }

        let mut size_map: HashMap<String, u64> = HashMap::with_capacity(resp.shard_sizes.len());
        for (shard_id, sz) in resp.shard_sizes {
            let valid_sid = validate_shard_id(&shard_id)?;
            if sz == 0 {
                return Err(HubError::Integrity {
                    path: valid_sid.to_string(),
                    expected: "> 0 bytes".into(),
                    actual: "0 bytes".into(),
                });
            }
            if let Some(prev) = size_map.insert(valid_sid.to_string(), sz) {
                if prev != sz {
                    return Err(HubError::Integrity {
                        path: valid_sid.to_string(),
                        expected: format!("{prev} bytes"),
                        actual: format!("{sz} bytes"),
                    });
                }
            }
        }

        // Verify all shards listed in `vm.shards` are valid and covered by `resp.shard_sizes` with size > 0.
        let mut plan: Vec<(String, [u8; 32], u64)> = Vec::with_capacity(vm.shards.len());
        for sref in &vm.shards {
            let valid_sid = validate_shard_id(&sref.shard_id)?;
            let Some(&expected_size) = size_map.get(valid_sid) else {
                return Err(HubError::Integrity {
                    path: valid_sid.to_string(),
                    expected: "shard size present in ViewGetResp".into(),
                    actual: "missing".into(),
                });
            };
            if expected_size == 0 {
                return Err(HubError::Integrity {
                    path: valid_sid.to_string(),
                    expected: "> 0 bytes".into(),
                    actual: "0 bytes".into(),
                });
            }
            plan.push((valid_sid.to_string(), sref.merkle_root, expected_size));
        }

        // Verify the view fits inside the cache budget and pin all of this view's shards so
        // downloading later shards cannot self-evict earlier shards of the same view (BUG-19).
        let view_total_bytes: u64 = plan.iter().fold(0u64, |acc, (_, _, sz)| acc.saturating_add(*sz));
        if view_total_bytes > cache.max_bytes() {
            return Err(HubError::Io(std::io::Error::other(format!(
                "view '{valid_view}' requires {view_total_bytes} bytes, exceeding LocalLruCache max_bytes ({})",
                cache.max_bytes()
            ))));
        }
        cache.pin_shards(plan.iter().map(|(id, _, _)| id.as_str()));
        let sync_res = self
            .download_view_shards_pinned(valid_view, &resp.manifest_cbor, plan, cache)
            .await;
        cache.unpin_all();
        sync_res?;
        Ok(vm)
    }

    async fn download_view_shards_pinned(
        &mut self,
        valid_view: &str,
        manifest_cbor: &[u8],
        plan: Vec<(String, [u8; 32], u64)>,
        cache: &mut LocalLruCache,
    ) -> Result<(), HubError> {
        // Download and verify ALL shards BEFORE committing `views/{view_name}.cbor`.
        for (shard_id, expected_merkle, expected_size) in plan {
            let local_sp = cache.shard_path(&shard_id)?;
            if local_sp.exists()
                && fs::metadata(&local_sp).map(|m| m.len()).unwrap_or(0) == expected_size
            {
                let cached_valid = match ShardReader::open(&local_sp) {
                    Ok(reader) => {
                        reader.merkle_root == expected_merkle && reader.verify_integrity().is_ok()
                    }
                    Err(_) => false,
                };
                if cached_valid {
                    cache.touch(&shard_id, expected_size);
                    continue;
                }
                // Cached shard failed verification; re-download and atomically replace below.
            }

            let tmp_sp = unique_temp_path(&local_sp, "shard");
            let mut tmp_guard = TempFileGuard::new(tmp_sp.clone());
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_sp)?;
            let mut offset = 0u64;
            let sh_sid = self.alloc_stream_id();
            while offset < expected_size {
                self.seq += 1;
                let chunk_req = Frame {
                    stream_id: sh_sid,
                    msg_type: MsgType::ShardChunkReq,
                    flags: FLAG_MAC,
                    seq: self.seq,
                    payload: encode_cbor(&ShardChunkReq {
                        shard_id: shard_id.clone(),
                        offset,
                        length: DEFAULT_CHUNK_BYTES as u32,
                    })?,
                };
                self.send_frame(&chunk_req).await?;
                let cframe = self.read_expected(sh_sid, MsgType::ShardChunkResp).await?;
                let chunk: ShardChunkResp = decode_cbor(&cframe.payload)?;
                if chunk.shard_id != shard_id {
                    return Err(HubError::Integrity {
                        path: shard_id.clone(),
                        expected: shard_id,
                        actual: chunk.shard_id,
                    });
                }
                if chunk.offset != offset {
                    return Err(HubError::Integrity {
                        path: shard_id,
                        expected: format!("offset {offset}"),
                        actual: format!("offset {}", chunk.offset),
                    });
                }
                if chunk.total_size != expected_size {
                    return Err(HubError::Integrity {
                        path: shard_id,
                        expected: format!("total_size {expected_size}"),
                        actual: format!("total_size {}", chunk.total_size),
                    });
                }
                if chunk.data.is_empty() {
                    break;
                }
                let next_offset = offset
                    .checked_add(chunk.data.len() as u64)
                    .ok_or_else(|| HubError::Integrity {
                        path: shard_id.clone(),
                        expected: format!("<= {expected_size}"),
                        actual: "offset overflow".into(),
                    })?;
                if next_offset > expected_size {
                    return Err(HubError::Integrity {
                        path: shard_id,
                        expected: format!("<= {expected_size} bytes"),
                        actual: format!("{next_offset} bytes"),
                    });
                }
                out.write_all(&chunk.data)?;
                offset = next_offset;
            }
            out.sync_all()?;
            drop(out);

            if offset != expected_size {
                return Err(HubError::Integrity {
                    path: shard_id,
                    expected: format!("{expected_size} bytes"),
                    actual: format!("{offset} bytes"),
                });
            }

            {
                let reader = ShardReader::open(&tmp_sp).map_err(StoreError::Shard)?;
                if reader.merkle_root != expected_merkle {
                    return Err(HubError::Integrity {
                        path: shard_id,
                        expected: hex::encode(expected_merkle),
                        actual: hex::encode(reader.merkle_root),
                    });
                }
                reader.verify_integrity().map_err(StoreError::Shard)?;
            }

            atomic_replace(&tmp_sp, &local_sp)?;
            tmp_guard.disarm();
            cache.touch(&shard_id, offset);
        }

        let vpath = cache.root().join("views").join(format!("{valid_view}.cbor"));
        atomic_write_bytes(&vpath, manifest_cbor)?;
        Ok(())
    }

    /// Uploads a single file with byte-range resume (`interrupt_after_bytes` is exposed for crash-resume tests).
    pub async fn upload_file_resumable(
        &mut self,
        run_id: &str,
        branch: &str,
        rel_path: &str,
        local_path: &Path,
        interrupt_after_bytes: Option<u64>,
    ) -> Result<(u64, u64, bool), HubError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        validate_rel_path("rel_path", rel_path)?;

        let sid = self.alloc_stream_id();
        let res = self
            .upload_file_resumable_inner(
                sid,
                run_id,
                branch,
                rel_path,
                local_path,
                interrupt_after_bytes,
            )
            .await;
        if res.is_err() && interrupt_after_bytes.is_none() {
            // Notify Hub to release UploadTargetLock on local abort (BUG-10).
            self.send_stream_reset(sid).await;
        }
        self.credits.remove(sid);
        res
    }

    async fn upload_file_resumable_inner(
        &mut self,
        sid: u32,
        run_id: &str,
        branch: &str,
        rel_path: &str,
        local_path: &Path,
        interrupt_after_bytes: Option<u64>,
    ) -> Result<(u64, u64, bool), HubError> {
        let (total_size, expected_blake3_hex) = blake3_file_hex(local_path)?;
        self.seq += 1;
        let init_frame = Frame {
            stream_id: sid,
            msg_type: MsgType::CkptUploadInit,
            flags: FLAG_MAC,
            seq: self.seq,
            payload: encode_cbor(&CkptUploadInitReq {
                run_id: run_id.to_string(),
                branch: branch.to_string(),
                rel_path: rel_path.to_string(),
                total_size,
                expected_blake3_hex: expected_blake3_hex.clone(),
            })?,
        };
        self.send_frame(&init_frame).await?;

        let ack_frame = self.read_expected(sid, MsgType::CkptUploadAck).await?;
        let ack: CkptUploadAckResp = decode_cbor(&ack_frame.payload)?;
        if ack.resume_offset > total_size {
            return Err(HubError::Remote {
                code: 400,
                message: format!(
                    "hub returned invalid resume_offset {} > total_size {}",
                    ack.resume_offset, total_size
                ),
            });
        }
        if ack.already_committed {
            return Ok((0, total_size, true));
        }

        let resume_offset = ack.resume_offset;
        if resume_offset < total_size && ack.credit_bytes == 0 {
            return Err(HubError::Remote {
                code: 400,
                message: "hub granted zero initial upload credits".into(),
            });
        }
        self.credits.grant(sid, ack.credit_bytes);

        let mut f = File::open(local_path)?;
        f.seek(SeekFrom::Start(resume_offset))?;
        let mut offset = resume_offset;
        let mut sent_now = 0u64;
        let mut buf = vec![0u8; DEFAULT_CHUNK_BYTES];

        while offset < total_size {
            if let Some(limit) = interrupt_after_bytes {
                let rem_limit = limit.saturating_sub(sent_now) as usize;
                if rem_limit == 0 {
                    // Simulate abrupt transport disconnect before commit!
                    return Err(HubError::Io(std::io::Error::new(
                        std::io::ErrorKind::ConnectionReset,
                        "simulated mid-transfer disconnect",
                    )));
                }
            }

            while self.credits.available(sid) == 0 {
                self.wait_for_credit(sid).await?;
            }
            let avail = self.credits.available(sid);
            let mut want = ((total_size - offset) as usize)
                .min(buf.len())
                .min(avail.min(usize::MAX as u64) as usize);
            if let Some(limit) = interrupt_after_bytes {
                let rem_limit = limit.saturating_sub(sent_now) as usize;
                want = want.min(rem_limit);
            }

            let n = f.read(&mut buf[..want])?;
            if n == 0 {
                return Err(HubError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("local file '{}' truncated during upload", local_path.display()),
                )));
            }
            if !self.credits.try_consume(sid, n as u64) {
                return Err(HubError::Remote {
                    code: 429,
                    message: "client flow-control credit underflow".into(),
                });
            }

            self.seq += 1;
            let chunk_frame = Frame {
                stream_id: sid,
                msg_type: MsgType::CkptChunk,
                flags: FLAG_MAC,
                seq: self.seq,
                payload: encode_cbor(&CkptChunkMsg {
                    offset,
                    data: buf[..n].to_vec(),
                })?,
            };
            self.send_frame(&chunk_frame).await?;
            offset += n as u64;
            sent_now += n as u64;
        }

        self.seq += 1;
        let commit_frame_req = Frame {
            stream_id: sid,
            msg_type: MsgType::CkptCommit,
            flags: FLAG_MAC | FLAG_EOS,
            seq: self.seq,
            payload: encode_cbor(&CkptCommitReq {
                run_id: run_id.to_string(),
                branch: branch.to_string(),
                rel_path: rel_path.to_string(),
                expected_blake3_hex: expected_blake3_hex.clone(),
            })?,
        };
        self.send_frame(&commit_frame_req).await?;

        let commit_frame = self.read_expected(sid, MsgType::CkptCommitAck).await?;
        let commit_ack: CkptCommitAckResp = decode_cbor(&commit_frame.payload)?;
        if commit_ack.committed_bytes != total_size {
            return Err(HubError::Integrity {
                path: rel_path.to_string(),
                expected: format!("{total_size} bytes"),
                actual: format!("{} bytes", commit_ack.committed_bytes),
            });
        }
        if commit_ack.verified_blake3_hex != expected_blake3_hex {
            return Err(HubError::Integrity {
                path: rel_path.to_string(),
                expected: expected_blake3_hex,
                actual: commit_ack.verified_blake3_hex,
            });
        }
        Ok((sent_now, resume_offset, false))
    }

    /// Uploads a committed checkpoint step (plus its anchored base if not already on Hub and `run.epwal`).
    pub async fn push_checkpoint_step(
        &mut self,
        ckpt_root: &Path,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<UploadSummary, HubError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        let m = load_manifest(ckpt_root, run_id, branch, step)?;
        validate_path_component("data_file", &m.data_file)?;
        if !m.is_base || !m.base_branch.is_empty() {
            validate_path_component("base_branch", &m.base_branch)?;
        }

        let mut items: Vec<(String, String, PathBuf)> = Vec::new();

        // Ensure anchored base checkpoint is present on hub first (O(1) self-contained restore!)
        // Resolve immutable content-addressed base manifest when available (BUG-01 + CKPT-06).
        if !m.is_base {
            let base_bdir = branch_dir(ckpt_root, run_id, &m.base_branch);
            let (base_m, imm_rel_and_path) = if let Some(bh) = m.base_manifest_blake3 {
                let bh_hex = hex::encode(bh);
                let imm_rel = format!("steps/manifests/{bh_hex}.manifest.cbor");
                let imm_path = base_bdir
                    .join("steps")
                    .join("manifests")
                    .join(format!("{bh_hex}.manifest.cbor"));
                if imm_path.exists() {
                    let bytes = fs::read(&imm_path)?;
                    let bm: CheckpointManifest = decode_cbor(&bytes)?;
                    (bm, Some((imm_rel, imm_path)))
                } else {
                    (load_manifest(ckpt_root, run_id, &m.base_branch, m.base_step)?, None)
                }
            } else {
                (load_manifest(ckpt_root, run_id, &m.base_branch, m.base_step)?, None)
            };
            validate_path_component("data_file", &base_m.data_file)?;
            items.push((
                m.base_branch.clone(),
                format!("steps/{}", base_m.data_file),
                base_bdir.join("steps").join(&base_m.data_file),
            ));
            if let Some((imm_rel, imm_path)) = imm_rel_and_path {
                items.push((m.base_branch.clone(), imm_rel, imm_path));
            }
            items.push((
                m.base_branch.clone(),
                format!("steps/step_{:08}.manifest.cbor", m.base_step),
                manifest_path(&base_bdir, m.base_step),
            ));
        }

        let bdir = branch_dir(ckpt_root, run_id, branch);
        items.push((
            branch.to_string(),
            format!("steps/{}", m.data_file),
            bdir.join("steps").join(&m.data_file),
        ));
        if let Some(mh) = m.manifest_blake3 {
            let mh_hex = hex::encode(mh);
            let imm_path = bdir
                .join("steps")
                .join("manifests")
                .join(format!("{mh_hex}.manifest.cbor"));
            if imm_path.exists() {
                items.push((
                    branch.to_string(),
                    format!("steps/manifests/{mh_hex}.manifest.cbor"),
                    imm_path,
                ));
            }
        }
        items.push((
            branch.to_string(),
            format!("steps/step_{step:08}.manifest.cbor"),
            manifest_path(&bdir, step),
        ));
        let wal = bdir.join("run.epwal");
        if wal.exists() {
            items.push((branch.to_string(), "run.epwal".to_string(), wal));
        }

        let mut summary = UploadSummary {
            files_uploaded: 0,
            total_bytes_sent: 0,
            resumed_bytes: 0,
            skipped_already_committed: 0,
        };
        for (b, rel, local) in items {
            let (sent, resumed, skipped) = self
                .upload_file_resumable(run_id, &b, &rel, &local, None)
                .await?;
            if skipped {
                summary.skipped_already_committed += 1;
            } else {
                summary.files_uploaded += 1;
                summary.total_bytes_sent += sent;
                summary.resumed_bytes += resumed;
            }
        }
        Ok(summary)
    }

    async fn download_rel_file(
        &mut self,
        run_id: &str,
        branch: &str,
        rel_path: &str,
        dest: &Path,
    ) -> Result<bool, HubError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        validate_rel_path("rel_path", rel_path)?;

        if let Some(p) = dest.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp = unique_temp_path(dest, "dl");
        let mut tmp_guard = TempFileGuard::new(tmp.clone());
        let mut out: Option<File> = None;
        let mut offset = 0u64;
        let mut expected_total: Option<u64> = None;
        let mut expected_blake3: Option<String> = None;
        let sid = self.alloc_stream_id();

        let (exp_total, exp_hex) = loop {
            self.seq += 1;
            let dl_frame = Frame {
                stream_id: sid,
                msg_type: MsgType::CkptDownloadReq,
                flags: FLAG_MAC,
                seq: self.seq,
                payload: encode_cbor(&CkptDownloadReq {
                    run_id: run_id.to_string(),
                    branch: branch.to_string(),
                    rel_path: rel_path.to_string(),
                    offset,
                    length: DEFAULT_CHUNK_BYTES as u32,
                })?,
            };
            self.send_frame(&dl_frame).await?;
            let f = self.read_expected(sid, MsgType::CkptDownloadResp).await?;
            let resp: CkptDownloadResp = decode_cbor(&f.payload)?;
            if !resp.exists {
                if offset == 0 {
                    tmp_guard.disarm();
                    return Ok(false);
                }
                return Err(HubError::Remote {
                    code: 404,
                    message: format!("file '{rel_path}' vanished mid-download"),
                });
            }
            if resp.offset != offset {
                return Err(HubError::Integrity {
                    path: rel_path.to_string(),
                    expected: format!("offset {offset}"),
                    actual: format!("offset {}", resp.offset),
                });
            }
            match expected_total {
                None => expected_total = Some(resp.total_size),
                Some(prev) if prev != resp.total_size => {
                    return Err(HubError::Integrity {
                        path: rel_path.to_string(),
                        expected: format!("total_size {prev}"),
                        actual: format!("total_size {}", resp.total_size),
                    });
                }
                _ => {}
            }
            match &expected_blake3 {
                None => expected_blake3 = Some(resp.blake3_hex.clone()),
                Some(prev) if prev != &resp.blake3_hex => {
                    return Err(HubError::Integrity {
                        path: rel_path.to_string(),
                        expected: prev.clone(),
                        actual: resp.blake3_hex,
                    });
                }
                _ => {}
            }

            if out.is_none() {
                out = Some(
                    OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&tmp)?,
                );
            }
            if !resp.data.is_empty() {
                let next_offset = offset
                    .checked_add(resp.data.len() as u64)
                    .ok_or_else(|| HubError::Integrity {
                        path: rel_path.to_string(),
                        expected: format!("<= {}", resp.total_size),
                        actual: "offset overflow".into(),
                    })?;
                if next_offset > resp.total_size {
                    return Err(HubError::Integrity {
                        path: rel_path.to_string(),
                        expected: format!("<= {} bytes", resp.total_size),
                        actual: format!("{next_offset} bytes"),
                    });
                }
                out.as_mut().unwrap().write_all(&resp.data)?;
                offset = next_offset;
            }
            if offset == resp.total_size {
                break (resp.total_size, resp.blake3_hex);
            }
            if resp.data.is_empty() {
                return Err(HubError::Integrity {
                    path: rel_path.to_string(),
                    expected: format!("{} bytes", resp.total_size),
                    actual: format!("{offset} bytes (premature empty chunk)"),
                });
            }
        };

        if let Some(f) = out {
            f.sync_all()?;
            drop(f);
        }
        let (actual_len, actual_hex) = blake3_file_hex(&tmp)?;
        if actual_len != exp_total {
            return Err(HubError::Integrity {
                path: rel_path.to_string(),
                expected: format!("{exp_total} bytes"),
                actual: format!("{actual_len} bytes"),
            });
        }
        if actual_hex != exp_hex {
            return Err(HubError::Integrity {
                path: rel_path.to_string(),
                expected: exp_hex,
                actual: actual_hex,
            });
        }
        atomic_replace(&tmp, dest)?;
        tmp_guard.disarm();
        Ok(true)
    }

    /// Pulls a committed checkpoint step (manifest + anchored base + delta + optional `run.epwal`)
    /// from the Hub into `local_ckpt_root`, ready for instant bit-exact `restore_checkpoint`.
    pub async fn pull_checkpoint_step(
        &mut self,
        local_ckpt_root: &Path,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<(), HubError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;

        let bdir = branch_dir(local_ckpt_root, run_id, branch);
        let steps_dir = bdir.join("steps");
        fs::create_dir_all(&steps_dir)?;

        // 1. Download step manifest into a temp file first; only commit AFTER all data files succeed.
        let m_rel = format!("steps/step_{step:08}.manifest.cbor");
        let m_dest = manifest_path(&bdir, step);
        let m_tmp = unique_temp_path(&m_dest, "manifest");
        let mut m_guard = TempFileGuard::new(m_tmp.clone());

        if !self.download_rel_file(run_id, branch, &m_rel, &m_tmp).await? {
            return Err(HubError::Remote {
                code: 404,
                message: format!("manifest {run_id}@{branch}:{step} not found on hub"),
            });
        }

        let m_bytes = fs::read(&m_tmp)?;
        let m: CheckpointManifest = decode_cbor(&m_bytes)?;
        if m.run_id != run_id || m.branch != branch || m.step != step {
            return Err(HubError::Integrity {
                path: m_rel,
                expected: format!("{run_id}/{branch}/{step}"),
                actual: format!("{}/{}/{}", m.run_id, m.branch, m.step),
            });
        }
        validate_path_component("data_file", &m.data_file)?;
        if !m.is_base || !m.base_branch.is_empty() {
            validate_path_component("base_branch", &m.base_branch)?;
        }

        // 2. For delta checkpoints, download and verify base manifest + base `data_file` (BUG-01 + BUG-19).
        if !m.is_base {
            let base_bdir = branch_dir(local_ckpt_root, run_id, &m.base_branch);
            fs::create_dir_all(base_bdir.join("steps").join("manifests"))?;

            let (bm_rel, bm_dest) = if let Some(bh) = m.base_manifest_blake3 {
                let bh_hex = hex::encode(bh);
                (
                    format!("steps/manifests/{bh_hex}.manifest.cbor"),
                    base_bdir
                        .join("steps")
                        .join("manifests")
                        .join(format!("{bh_hex}.manifest.cbor")),
                )
            } else {
                (
                    format!("steps/step_{:08}.manifest.cbor", m.base_step),
                    manifest_path(&base_bdir, m.base_step),
                )
            };
            let bm_tmp = unique_temp_path(&bm_dest, "bmanifest");
            let mut bm_guard = TempFileGuard::new(bm_tmp.clone());

            let got_primary = self
                .download_rel_file(run_id, &m.base_branch, &bm_rel, &bm_tmp)
                .await?;
            let (bm_final_dest, bm_found) = if got_primary {
                (bm_dest, true)
            } else if m.base_manifest_blake3.is_some() {
                // Fallback to legacy step manifest path if hub only stored step_XXXXXXXX.manifest.cbor
                let fallback_rel = format!("steps/step_{:08}.manifest.cbor", m.base_step);
                let fallback_dest = manifest_path(&base_bdir, m.base_step);
                let ok = self
                    .download_rel_file(run_id, &m.base_branch, &fallback_rel, &bm_tmp)
                    .await?;
                (fallback_dest, ok)
            } else {
                (bm_dest, false)
            };
            if !bm_found {
                return Err(HubError::Remote {
                    code: 404,
                    message: format!(
                        "base manifest {run_id}@{}:{} not found on hub",
                        m.base_branch, m.base_step
                    ),
                });
            }

            let bm_bytes = fs::read(&bm_tmp)?;
            let base_m: CheckpointManifest = decode_cbor(&bm_bytes)?;
            if !base_m.is_base
                || base_m.run_id != run_id
                || base_m.branch != m.base_branch
                || base_m.step != m.base_step
            {
                return Err(HubError::Integrity {
                    path: bm_rel,
                    expected: format!("base {run_id}/{}/{}", m.base_branch, m.base_step),
                    actual: format!(
                        "is_base={} {}/{}/{}",
                        base_m.is_base, base_m.run_id, base_m.branch, base_m.step
                    ),
                });
            }
            validate_path_component("data_file", &base_m.data_file)?;

            let bd_rel = format!("steps/{}", base_m.data_file);
            let bd_dest = base_bdir.join("steps").join(&base_m.data_file);
            // Skip re-downloading immutable base data file if already present locally with expected size (BUG-19).
            let already_local = bd_dest.exists()
                && fs::metadata(&bd_dest)
                    .map(|md| md.is_file() && md.len() == base_m.total_compressed_bytes)
                    .unwrap_or(false);
            if !already_local
                && !self
                    .download_rel_file(run_id, &m.base_branch, &bd_rel, &bd_dest)
                    .await?
            {
                return Err(HubError::Remote {
                    code: 404,
                    message: format!(
                        "base data file '{}' for {run_id}@{}:{} not found on hub",
                        bd_rel, m.base_branch, m.base_step
                    ),
                });
            }

            atomic_replace(&bm_tmp, &bm_final_dest)?;
            bm_guard.disarm();
            // Also materialize step_XXXXXXXX.manifest.cbor if missing so standard step lookup succeeds.
            let step_bm_dest = manifest_path(&base_bdir, m.base_step);
            if !step_bm_dest.exists() {
                atomic_write_bytes(&step_bm_dest, &bm_bytes)?;
            }
        }

        // 3. Download step data file.
        let d_rel = format!("steps/{}", m.data_file);
        let d_dest = steps_dir.join(&m.data_file);
        if !self.download_rel_file(run_id, branch, &d_rel, &d_dest).await? {
            return Err(HubError::Remote {
                code: 404,
                message: format!(
                    "checkpoint data file '{}' for {run_id}@{branch}:{step} not found on hub",
                    d_rel
                ),
            });
        }

        // 4. Download optional run.epwal: propagate real errors, only treat Ok(false) as absent.
        let _wal_present = self
            .download_rel_file(run_id, branch, "run.epwal", &bdir.join("run.epwal"))
            .await?;

        // 5. All referenced files verified and committed — now atomically publish step manifest!
        atomic_replace(&m_tmp, &m_dest)?;
        m_guard.disarm();
        Ok(())
    }
}
