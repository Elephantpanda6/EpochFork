//! Multiplexed TCP + TLS 1.3 Hub server (`epochfork serve`) and resumable `HubClient`.

use crate::mux::{CreditWindow, LocalLruCache};
use crate::proto::{
    decode_cbor, derive_mac_key, encode_cbor, read_frame, write_frame, CkptChunkMsg,
    CkptCommitAckResp, CkptCommitReq, CkptDownloadReq, CkptDownloadResp, CkptUploadAckResp,
    CkptUploadInitReq, CreditGrantMsg, ErrorMsg, Frame, HelloAckMsg, HelloMsg, MsgType,
    ProtoError, ShardChunkReq, ShardChunkResp, ViewGetReq, ViewGetResp, CONTROL_STREAM, FLAG_EOS,
    FLAG_MAC,
};
use crate::tls::{build_tls13_client_config, generate_tls13_server_config, TlsError};
use epochfork_ckpt::{branch_dir, load_manifest, manifest_path};
use epochfork_store::ViewManifest;
use rustls::pki_types::ServerName;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_rustls::{TlsAcceptor, TlsConnector};

const INITIAL_CREDIT_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_CHUNK_BYTES: usize = 512 * 1024;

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
    Store(#[from] epochfork_store::StoreError),
}

fn sanitize_rel_path(rel: &str) -> Result<PathBuf, HubError> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(HubError::InvalidPath(rel.to_string()));
    }
    let mut clean = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            _ => return Err(HubError::InvalidPath(rel.to_string())),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(HubError::InvalidPath(rel.to_string()));
    }
    Ok(clean)
}

fn sanitize_name(name: &str) -> Result<String, HubError> {
    if name.is_empty() || name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err(HubError::InvalidPath(name.to_string()));
    }
    Ok(name.to_string())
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

fn auth_digest(token: &str) -> String {
    hex::encode(blake3::derive_key("epochfork.net.auth.v1", token.as_bytes()))
}

#[derive(Clone)]
pub struct HubConfig {
    pub store_root: PathBuf,
    pub ckpt_root: PathBuf,
    pub auth_token: String,
}

pub struct RunningHub {
    pub addr: SocketAddr,
    pub cert_blake3_hex: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl RunningHub {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(j) = self.join.take() {
            let _ = j.await;
        }
    }
}

/// Spawns the TLS 1.3 EpochFork Hub server on `bind_addr`.
pub async fn start_hub(bind_addr: &str, cfg: HubConfig) -> Result<RunningHub, HubError> {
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
    let cfg = Arc::new(cfg);
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _peer)) = accepted else { continue };
                    let acc = acceptor.clone();
                    let state = Arc::clone(&cfg);
                    tokio::spawn(async move {
                        let Ok(tls_stream) = acc.accept(stream).await else { return };
                        let _ = handle_connection(tls_stream, state).await;
                    });
                }
            }
        }
    });

    Ok(RunningHub {
        addr,
        cert_blake3_hex,
        shutdown_tx: Some(shutdown_tx),
        join: Some(join),
    })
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
    write_frame(w, &frame, mac_key).await?;
    Ok(())
}

struct ActiveUpload {
    final_path: PathBuf,
    part_path: PathBuf,
    file: File,
    written_offset: u64,
}

async fn handle_connection(
    mut stream: tokio_rustls::server::TlsStream<TcpStream>,
    cfg: Arc<HubConfig>,
) -> Result<(), HubError> {
    let mac_key = derive_mac_key(&cfg.auth_token);
    let expected_auth = auth_digest(&cfg.auth_token);
    let mut seq = 0u64;

    // 1. Mandatory authenticated Hello handshake on Control Stream 0
    let hello_frame = read_frame(&mut stream, Some(&mac_key)).await?;
    if hello_frame.msg_type != MsgType::Hello || hello_frame.stream_id != CONTROL_STREAM {
        send_err(&mut stream, CONTROL_STREAM, &mut seq, Some(&mac_key), 400, "expected Hello").await?;
        return Err(HubError::AuthFailed("expected Hello".into()));
    }
    let hello: HelloMsg = decode_cbor(&hello_frame.payload)?;
    if hello.auth_digest_hex != expected_auth {
        send_err(&mut stream, CONTROL_STREAM, &mut seq, Some(&mac_key), 401, "invalid token").await?;
        return Err(HubError::AuthFailed("token mismatch".into()));
    }
    seq += 1;
    write_frame(
        &mut stream,
        &Frame {
            stream_id: CONTROL_STREAM,
            msg_type: MsgType::HelloAck,
            flags: FLAG_MAC,
            seq,
            payload: encode_cbor(&HelloAckMsg {
                accepted: true,
                initial_credit_bytes: INITIAL_CREDIT_BYTES,
                server_note: "EpochFork Hub TLS 1.3 ready".into(),
            })?,
        },
        Some(&mac_key),
    )
    .await?;

    let mut uploads: std::collections::HashMap<u32, ActiveUpload> = std::collections::HashMap::new();
    let mut credits = CreditWindow::new();

    // 2. Multiplexed RPC request loop
    loop {
        let frame = match read_frame(&mut stream, Some(&mac_key)).await {
            Ok(f) => f,
            Err(ProtoError::Io(ref e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(HubError::Proto(e)),
        };
        let sid = frame.stream_id;

        match frame.msg_type {
            MsgType::CreditGrant => {
                let g: CreditGrantMsg = decode_cbor(&frame.payload)?;
                credits.grant(g.target_stream, g.add_bytes);
            }
            MsgType::ViewGet => {
                let req: ViewGetReq = decode_cbor(&frame.payload)?;
                let safe = req.view_name.replace(['/', '\\', ':'], "_");
                let vpath = cfg.store_root.join("views").join(format!("{safe}.cbor"));
                if !vpath.exists() {
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 404, format!("view '{}' not found", req.view_name)).await?;
                    continue;
                }
                let manifest_cbor = fs::read(&vpath)?;
                let vm: ViewManifest = decode_cbor(&manifest_cbor)?;
                let mut shard_sizes = Vec::with_capacity(vm.shards.len());
                for s in &vm.shards {
                    let sp = cfg.store_root.join("shards").join(format!("{}.epfk", s.shard_id));
                    let sz = fs::metadata(&sp).map(|m| m.len()).unwrap_or(0);
                    shard_sizes.push((s.shard_id.clone(), sz));
                }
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
                let safe_id = sanitize_name(&req.shard_id)?;
                let sp = cfg.store_root.join("shards").join(format!("{safe_id}.epfk"));
                if !sp.exists() {
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 404, format!("shard '{safe_id}' not found")).await?;
                    continue;
                }
                let mut f = File::open(&sp)?;
                let total_size = f.metadata()?.len();
                let to_read = (req.length as usize)
                    .min(4 * 1024 * 1024)
                    .min(total_size.saturating_sub(req.offset) as usize);
                let mut buf = vec![0u8; to_read];
                if to_read > 0 {
                    f.seek(SeekFrom::Start(req.offset))?;
                    f.read_exact(&mut buf)?;
                }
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
                let run_id = sanitize_name(&req.run_id)?;
                let branch = sanitize_name(&req.branch)?;
                let rel = sanitize_rel_path(&req.rel_path)?;
                let bdir = branch_dir(&cfg.ckpt_root, &run_id, &branch);
                let final_path = bdir.join(&rel);
                if let Some(parent) = final_path.parent() {
                    fs::create_dir_all(parent)?;
                }

                // Check if already committed with exact matching BLAKE3
                if final_path.exists() {
                    if let Ok((sz, digest)) = blake3_file_hex(&final_path) {
                        if sz == req.total_size && digest == req.expected_blake3_hex {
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
                                        credit_bytes: INITIAL_CREDIT_BYTES,
                                    })?,
                                },
                                Some(&mac_key),
                            )
                            .await?;
                            continue;
                        }
                    }
                }

                let fname = final_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("blob");
                let part_path = final_path.with_file_name(format!(".upload_{fname}.part"));
                let mut file = OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .open(&part_path)?;
                let mut resume_offset = file.metadata()?.len();
                if resume_offset > req.total_size {
                    file.set_len(0)?;
                    resume_offset = 0;
                }
                file.seek(SeekFrom::Start(resume_offset))?;

                uploads.insert(
                    sid,
                    ActiveUpload {
                        final_path,
                        part_path,
                        file,
                        written_offset: resume_offset,
                    },
                );
                credits.grant(sid, INITIAL_CREDIT_BYTES);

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
                            credit_bytes: INITIAL_CREDIT_BYTES,
                        })?,
                    },
                    Some(&mac_key),
                )
                .await?;
            }
            MsgType::CkptChunk => {
                let msg: CkptChunkMsg = decode_cbor(&frame.payload)?;
                let Some(up) = uploads.get_mut(&sid) else {
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, "no active upload on stream").await?;
                    continue;
                };
                if msg.offset != up.written_offset {
                    up.file.seek(SeekFrom::Start(msg.offset))?;
                    up.written_offset = msg.offset;
                }
                up.file.write_all(&msg.data)?;
                up.written_offset += msg.data.len() as u64;
                // Periodically replenish client flow-control credit
                if !credits.try_consume(sid, msg.data.len() as u64) || credits.available(sid) < INITIAL_CREDIT_BYTES / 2 {
                    credits.grant(sid, INITIAL_CREDIT_BYTES);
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
                                add_bytes: INITIAL_CREDIT_BYTES,
                            })?,
                        },
                        Some(&mac_key),
                    )
                    .await?;
                }
            }
            MsgType::CkptCommit => {
                let req: CkptCommitReq = decode_cbor(&frame.payload)?;
                let Some(up) = uploads.remove(&sid) else {
                    send_err(&mut stream, sid, &mut seq, Some(&mac_key), 400, "no active upload to commit").await?;
                    continue;
                };
                up.file.sync_all()?;
                drop(up.file);

                let (committed_bytes, verified_blake3_hex) = blake3_file_hex(&up.part_path)?;
                if verified_blake3_hex != req.expected_blake3_hex {
                    let _ = fs::remove_file(&up.part_path);
                    send_err(
                        &mut stream,
                        sid,
                        &mut seq,
                        Some(&mac_key),
                        422,
                        format!(
                            "BLAKE3 mismatch on commit: expected {}, got {}",
                            req.expected_blake3_hex, verified_blake3_hex
                        ),
                    )
                    .await?;
                    continue;
                }
                if up.final_path.exists() {
                    let _ = fs::remove_file(&up.final_path);
                }
                fs::rename(&up.part_path, &up.final_path)?;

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
                let run_id = sanitize_name(&req.run_id)?;
                let branch = sanitize_name(&req.branch)?;
                let rel = sanitize_rel_path(&req.rel_path)?;
                let fp = branch_dir(&cfg.ckpt_root, &run_id, &branch).join(&rel);
                if !fp.exists() {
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
                }
                let (total_size, blake3_hex) = blake3_file_hex(&fp)?;
                let mut f = File::open(&fp)?;
                let to_read = (req.length as usize)
                    .min(4 * 1024 * 1024)
                    .min(total_size.saturating_sub(req.offset) as usize);
                let mut data = vec![0u8; to_read];
                if to_read > 0 {
                    f.seek(SeekFrom::Start(req.offset))?;
                    f.read_exact(&mut data)?;
                }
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
    cert_blake3_hex: String,
    auth_token: String,
    mac_key: [u8; 32],
    stream: tokio_rustls::client::TlsStream<TcpStream>,
    seq: u64,
    next_stream_id: u32,
    credits: CreditWindow,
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
        let tls_cfg = build_tls13_client_config(cert_blake3_hex)?;
        let connector = TlsConnector::from(tls_cfg);
        let tcp = TcpStream::connect(addr).await?;
        let sni = ServerName::try_from("localhost".to_string())
            .map_err(|e| HubError::Tls(TlsError::Config(e.to_string())))?;
        let mut tls_stream = connector.connect(sni, tcp).await?;

        let mac_key = derive_mac_key(auth_token);
        let mut seq = 1u64;
        write_frame(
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
        )
        .await?;

        let ack_frame = read_frame(&mut tls_stream, Some(&mac_key)).await?;
        if ack_frame.msg_type == MsgType::Error {
            let em: ErrorMsg = decode_cbor(&ack_frame.payload)?;
            return Err(HubError::Remote {
                code: em.code,
                message: em.message,
            });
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
            cert_blake3_hex: cert_blake3_hex.to_string(),
            auth_token: auth_token.to_string(),
            mac_key,
            stream: tls_stream,
            seq,
            next_stream_id: 1,
            credits,
        })
    }

    pub async fn reconnect(&mut self) -> Result<(), HubError> {
        let fresh = Self::connect(&self.addr, &self.cert_blake3_hex, &self.auth_token).await?;
        self.stream = fresh.stream;
        self.seq = fresh.seq;
        self.credits = fresh.credits;
        Ok(())
    }

    fn alloc_stream_id(&mut self) -> u32 {
        let id = self.next_stream_id;
        self.next_stream_id = self.next_stream_id.wrapping_add(1).max(1);
        id
    }

    async fn read_non_control(&mut self) -> Result<Frame, HubError> {
        loop {
            let f = read_frame(&mut self.stream, Some(&self.mac_key)).await?;
            if f.stream_id == CONTROL_STREAM && f.msg_type == MsgType::CreditGrant {
                let g: CreditGrantMsg = decode_cbor(&f.payload)?;
                self.credits.grant(g.target_stream, g.add_bytes);
                continue;
            }
            if f.msg_type == MsgType::Error {
                let em: ErrorMsg = decode_cbor(&f.payload)?;
                return Err(HubError::Remote {
                    code: em.code,
                    message: em.message,
                });
            }
            return Ok(f);
        }
    }

    /// Streams an MVCC view manifest + all missing `.epfk` shards into a bounded local LRU cache.
    pub async fn sync_view_to_cache(
        &mut self,
        view_name: &str,
        cache: &mut LocalLruCache,
    ) -> Result<ViewManifest, HubError> {
        let sid = self.alloc_stream_id();
        self.seq += 1;
        write_frame(
            &mut self.stream,
            &Frame {
                stream_id: sid,
                msg_type: MsgType::ViewGet,
                flags: FLAG_MAC,
                seq: self.seq,
                payload: encode_cbor(&ViewGetReq {
                    view_name: view_name.to_string(),
                })?,
            },
            Some(&self.mac_key),
        )
        .await?;

        let resp_frame = self.read_non_control().await?;
        let resp: ViewGetResp = decode_cbor(&resp_frame.payload)?;
        let vm: ViewManifest = decode_cbor(&resp.manifest_cbor)?;

        let safe = view_name.replace(['/', '\\', ':'], "_");
        let vpath = cache.root().join("views").join(format!("{safe}.cbor"));
        fs::write(&vpath, &resp.manifest_cbor)?;

        for (shard_id, expected_size) in resp.shard_sizes {
            let local_sp = cache.shard_path(&shard_id);
            if local_sp.exists() && fs::metadata(&local_sp).map(|m| m.len()).unwrap_or(0) == expected_size {
                cache.touch(&shard_id, expected_size);
                continue;
            }
            let tmp_sp = local_sp.with_extension("epfk.tmp");
            let mut out = File::create(&tmp_sp)?;
            let mut offset = 0u64;
            let sh_sid = self.alloc_stream_id();
            while offset < expected_size {
                self.seq += 1;
                write_frame(
                    &mut self.stream,
                    &Frame {
                        stream_id: sh_sid,
                        msg_type: MsgType::ShardChunkReq,
                        flags: FLAG_MAC,
                        seq: self.seq,
                        payload: encode_cbor(&ShardChunkReq {
                            shard_id: shard_id.clone(),
                            offset,
                            length: DEFAULT_CHUNK_BYTES as u32,
                        })?,
                    },
                    Some(&self.mac_key),
                )
                .await?;
                let cframe = self.read_non_control().await?;
                let chunk: ShardChunkResp = decode_cbor(&cframe.payload)?;
                if chunk.data.is_empty() {
                    break;
                }
                out.write_all(&chunk.data)?;
                offset += chunk.data.len() as u64;
            }
            out.sync_all()?;
            drop(out);
            if local_sp.exists() {
                let _ = fs::remove_file(&local_sp);
            }
            fs::rename(&tmp_sp, &local_sp)?;
            cache.touch(&shard_id, offset);
        }
        Ok(vm)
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
        let (total_size, expected_blake3_hex) = blake3_file_hex(local_path)?;
        let sid = self.alloc_stream_id();
        self.seq += 1;
        write_frame(
            &mut self.stream,
            &Frame {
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
            },
            Some(&self.mac_key),
        )
        .await?;

        let ack_frame = self.read_non_control().await?;
        let ack: CkptUploadAckResp = decode_cbor(&ack_frame.payload)?;
        if ack.already_committed {
            return Ok((0, total_size, true));
        }

        let resume_offset = ack.resume_offset;
        self.credits.grant(sid, ack.credit_bytes);

        let mut f = File::open(local_path)?;
        f.seek(SeekFrom::Start(resume_offset))?;
        let mut offset = resume_offset;
        let mut sent_now = 0u64;
        let mut buf = vec![0u8; DEFAULT_CHUNK_BYTES];

        while offset < total_size {
            let mut want = ((total_size - offset) as usize).min(buf.len());
            if let Some(limit) = interrupt_after_bytes {
                let rem_limit = limit.saturating_sub(sent_now) as usize;
                if rem_limit == 0 {
                    // Simulate abrupt transport disconnect before commit!
                    return Err(HubError::Io(std::io::Error::new(
                        std::io::ErrorKind::ConnectionReset,
                        "simulated mid-transfer disconnect",
                    )));
                }
                want = want.min(rem_limit);
            }
            let n = f.read(&mut buf[..want])?;
            if n == 0 {
                break;
            }
            self.seq += 1;
            write_frame(
                &mut self.stream,
                &Frame {
                    stream_id: sid,
                    msg_type: MsgType::CkptChunk,
                    flags: FLAG_MAC,
                    seq: self.seq,
                    payload: encode_cbor(&CkptChunkMsg {
                        offset,
                        data: buf[..n].to_vec(),
                    })?,
                },
                Some(&self.mac_key),
            )
            .await?;
            offset += n as u64;
            sent_now += n as u64;
        }

        self.seq += 1;
        write_frame(
            &mut self.stream,
            &Frame {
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
            },
            Some(&self.mac_key),
        )
        .await?;

        let commit_frame = self.read_non_control().await?;
        let commit_ack: CkptCommitAckResp = decode_cbor(&commit_frame.payload)?;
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
        let m = load_manifest(ckpt_root, run_id, branch, step)?;
        let mut items: Vec<(String, String, PathBuf)> = Vec::new();

        // Ensure anchored base checkpoint is present on hub first (O(1) self-contained restore!)
        if !m.is_base {
            let base_bdir = branch_dir(ckpt_root, run_id, &m.base_branch);
            let base_data = format!("step_{:08}.epckpt", m.base_step);
            items.push((
                m.base_branch.clone(),
                format!("steps/{base_data}"),
                base_bdir.join("steps").join(&base_data),
            ));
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
            let (sent, resumed, skipped) =
                self.upload_file_resumable(run_id, &b, &rel, &local, None).await?;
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
        if let Some(p) = dest.parent() {
            fs::create_dir_all(p)?;
        }
        let tmp = dest.with_extension("dl.tmp");
        let mut out: Option<File> = None;
        let mut offset = 0u64;
        let sid = self.alloc_stream_id();

        let exp = loop {
            self.seq += 1;
            write_frame(
                &mut self.stream,
                &Frame {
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
                },
                Some(&self.mac_key),
            )
            .await?;
            let f = self.read_non_control().await?;
            let resp: CkptDownloadResp = decode_cbor(&f.payload)?;
            if !resp.exists {
                return Ok(false);
            }
            if out.is_none() {
                out = Some(File::create(&tmp)?);
            }
            if !resp.data.is_empty() {
                out.as_mut().unwrap().write_all(&resp.data)?;
                offset += resp.data.len() as u64;
            }
            if offset >= resp.total_size || resp.data.is_empty() {
                break resp.blake3_hex;
            }
        };
        if let Some(f) = out {
            f.sync_all()?;
        }
        let (_, actual) = blake3_file_hex(&tmp)?;
        if actual != exp {
            let _ = fs::remove_file(&tmp);
            return Err(HubError::Integrity {
                path: rel_path.to_string(),
                expected: exp,
                actual,
            });
        }
        if dest.exists() {
            let _ = fs::remove_file(dest);
        }
        fs::rename(&tmp, dest)?;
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
        let bdir = branch_dir(local_ckpt_root, run_id, branch);
        let m_rel = format!("steps/step_{step:08}.manifest.cbor");
        let m_dest = manifest_path(&bdir, step);
        if !self.download_rel_file(run_id, branch, &m_rel, &m_dest).await? {
            return Err(HubError::Remote {
                code: 404,
                message: format!("manifest {run_id}@{branch}:{step} not found on hub"),
            });
        }
        let m = load_manifest(local_ckpt_root, run_id, branch, step)?;
        if !m.is_base {
            let base_bdir = branch_dir(local_ckpt_root, run_id, &m.base_branch);
            let bm_rel = format!("steps/step_{:08}.manifest.cbor", m.base_step);
            let base_data = format!("step_{:08}.epckpt", m.base_step);
            let bd_rel = format!("steps/{base_data}");
            self.download_rel_file(run_id, &m.base_branch, &bm_rel, &manifest_path(&base_bdir, m.base_step))
                .await?;
            self.download_rel_file(run_id, &m.base_branch, &bd_rel, &base_bdir.join("steps").join(&base_data))
                .await?;
        }
        let d_rel = format!("steps/{}", m.data_file);
        self.download_rel_file(run_id, branch, &d_rel, &bdir.join("steps").join(&m.data_file))
            .await?;
        let _ = self
            .download_rel_file(run_id, branch, "run.epwal", &bdir.join("run.epwal"))
            .await;
        Ok(())
    }
}
