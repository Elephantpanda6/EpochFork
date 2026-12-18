pub mod hub;
pub mod mux;
pub mod proto;
pub mod tls;
pub mod v2;

pub use hub::{
    start_hub, start_hub_with_limits, HubClient, HubConfig, HubError, HubLimits, RunningHub,
    UploadSummary,
};
pub use mux::{CreditWindow, LocalLruCache};
pub use proto::{read_frame_with_limit, Frame, MsgType, ProtoError};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_ckpt::{
        restore_checkpoint, AsyncCheckpointer, CkptConfig, TensorDtype, TensorInput, TensorSource,
    };
    use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
    use tempfile::tempdir;

    #[tokio::test]
    async fn tls13_hub_view_pull_and_resumable_delta_ckpt_push_pull() {
        let hub_dir = tempdir().unwrap();
        let hub_store_dir = hub_dir.path().join("store");
        let hub_ckpt_dir = hub_dir.path().join("ckpts");

        // 1. Seed a verified .epfk dataset view on the Hub
        let hub_store = DatasetStore::open_or_create(&hub_store_dir).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..24)
            .map(|i| {
                let toks: Vec<u32> = (0..128).map(|t| ((i * 131 + t) % 5000) as u32).collect();
                (
                    toks,
                    DocMeta {
                        domain_id: (i % 3) as u16,
                        quality_score: 0.9,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        hub_store
            .ingest_tokens("train_v1", &docs, &IngestOptions::default())
            .unwrap();

        // 2. Start TLS 1.3 Hub on loopback ephemeral port
        let token = "super-secret-epochfork-token";
        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: hub_store_dir.clone(),
                ckpt_root: hub_ckpt_dir.clone(),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // Wrong token must fail closed
        assert!(HubClient::connect(&addr, &fp, "wrong-token").await.is_err());

        // 3. Connect authenticated client and stream view + shards into bounded local LRU cache
        let worker_dir = tempdir().unwrap();
        let mut cache = LocalLruCache::open(worker_dir.path().join("cache"), 32 * 1024 * 1024).unwrap();
        let mut client = HubClient::connect(&addr, &fp, token).await.unwrap();
        let vm = client.sync_view_to_cache("train_v1", &mut cache).await.unwrap();
        assert_eq!(vm.active_doc_count, 24);

        let cached_store = DatasetStore::open_or_create(cache.root()).unwrap();
        let opened = cached_store.open_view("train_v1").unwrap();
        opened.verify_all_shards().unwrap();
        assert_eq!(opened.active_doc_count(), 24);

        // 4. Create a Base (step 0) + O(1) Delta (step 2) checkpoint with realistic pseudo-random FP32 weights
        let worker_ckpt_dir = worker_dir.path().join("ckpts");
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&worker_ckpt_dir, "runA", "main")).unwrap();
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut base_weights = Vec::with_capacity(1_200_000);
        for _ in 0..300_000 {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            let f = (((z ^ (z >> 31)) as f64) / (u64::MAX as f64) - 0.5) as f32;
            base_weights.extend_from_slice(&f.to_le_bytes());
        }
        let mut delta_weights = base_weights.clone();
        for chunk in delta_weights.chunks_exact_mut(4).step_by(7) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap()) + 1e-4;
            chunk.copy_from_slice(&v.to_le_bytes());
        }

        ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![300_000],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(base_weights.clone()),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr.flush().unwrap();

        ckptr
            .save_async(
                2,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![300_000],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(delta_weights.clone()),
                }],
                None,
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        ckptr.flush().unwrap();

        // 5. Simulate mid-transfer disconnect at half the compressed .epckpt file, then reconnect & byte-range resume!
        let base_local = epochfork_ckpt::branch_dir(&worker_ckpt_dir, "runA", "main")
            .join("steps")
            .join("step_00000000.epckpt");
        let base_sz = std::fs::metadata(&base_local).unwrap().len();
        assert!(base_sz > 1024, "base ckpt too small: {base_sz}");
        let cut_at = base_sz / 2;
        let err = client
            .upload_file_resumable(
                "runA",
                "main",
                "steps/step_00000000.epckpt",
                &base_local,
                Some(cut_at),
            )
            .await;
        assert!(err.is_err(), "expected simulated mid-transfer disconnect");

        client.reconnect().await.unwrap();
        let (sent_rem, resumed_off, skipped) = client
            .upload_file_resumable("runA", "main", "steps/step_00000000.epckpt", &base_local, None)
            .await
            .unwrap();
        assert!(!skipped);
        assert_eq!(resumed_off, cut_at, "must resume at exact byte offset");
        assert_eq!(sent_rem, base_sz - cut_at);

        // Push full step 2 (skips already-committed base .epckpt, uploads base manifest + delta step 2)
        let summary = client
            .push_checkpoint_step(&worker_ckpt_dir, "runA", "main", 2)
            .await
            .unwrap();
        assert_eq!(summary.skipped_already_committed, 1);
        assert!(summary.files_uploaded >= 3);

        // 6. Fresh consumer node pulls step 2 from Hub and bit-exact restores!
        let consumer_dir = tempdir().unwrap();
        client
            .pull_checkpoint_step(consumer_dir.path(), "runA", "main", 2)
            .await
            .unwrap();
        let restored = restore_checkpoint(consumer_dir.path(), "runA", "main", 2).unwrap();
        assert_eq!(restored.tensors.len(), 1);
        assert_eq!(restored.tensors[0].bytes, delta_weights);

        hub.shutdown().await;
    }

    #[tokio::test]
    async fn frame_crc_and_mac_tamper_fail_closed() {
        use crate::proto::{derive_mac_key, read_frame, write_frame, FLAG_MAC};
        let key = derive_mac_key("tok");
        let frame = Frame {
            stream_id: 7,
            msg_type: MsgType::CkptChunk,
            flags: FLAG_MAC,
            seq: 42,
            payload: b"hello epochfork tls13 frame".to_vec(),
        };
        let mut wire = Vec::new();
        write_frame(&mut wire, &frame, Some(&key)).await.unwrap();

        // Valid round-trip
        let mut cur = std::io::Cursor::new(wire.clone());
        let ok = read_frame(&mut cur, Some(&key)).await.unwrap();
        assert_eq!(ok.payload, frame.payload);
        assert_eq!(ok.seq, 42);

        // Flip 1 payload bit -> CRC32C fails closed
        let mut bad_crc = wire.clone();
        bad_crc[26] ^= 0x01;
        let err = read_frame(&mut std::io::Cursor::new(bad_crc), Some(&key)).await;
        assert!(matches!(err, Err(ProtoError::CrcMismatch { .. })));

        // Wrong MAC key -> MacInvalid fails closed
        let bad_key = derive_mac_key("other");
        let err2 = read_frame(&mut std::io::Cursor::new(wire), Some(&bad_key)).await;
        assert!(matches!(err2, Err(ProtoError::MacInvalid)));
    }

    // --- Helpers for Wave 3 protocol & Hub regression tests ---

    fn test_auth_digest(token: &str) -> String {
        hex::encode(blake3::derive_key("epochfork.net.auth.v1", token.as_bytes()))
    }

    async fn raw_tls_connect(
        addr: &str,
        cert_fp: &str,
    ) -> tokio_rustls::client::TlsStream<tokio::net::TcpStream> {
        let tls_cfg = crate::tls::build_tls13_client_config(cert_fp).unwrap();
        let connector = tokio_rustls::TlsConnector::from(tls_cfg);
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let sni = rustls::pki_types::ServerName::try_from("localhost".to_string()).unwrap();
        connector.connect(sni, tcp).await.unwrap()
    }

    async fn raw_connect_authed(
        addr: &str,
        cert_fp: &str,
        token: &str,
    ) -> (
        tokio_rustls::client::TlsStream<tokio::net::TcpStream>,
        [u8; 32],
        u64,
    ) {
        use crate::proto::{
            decode_cbor, derive_mac_key, encode_cbor, read_frame, write_frame, HelloAckMsg,
            HelloMsg, CONTROL_STREAM, FLAG_MAC,
        };
        let mut s = raw_tls_connect(addr, cert_fp).await;
        let key = derive_mac_key(token);
        write_frame(
            &mut s,
            &Frame {
                stream_id: CONTROL_STREAM,
                msg_type: MsgType::Hello,
                flags: FLAG_MAC,
                seq: 1,
                payload: encode_cbor(&HelloMsg {
                    protocol_version: 1,
                    client_id: "raw-test".into(),
                    auth_digest_hex: test_auth_digest(token),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let ack_f = read_frame(&mut s, Some(&key)).await.unwrap();
        assert_eq!(ack_f.msg_type, MsgType::HelloAck);
        let ack: HelloAckMsg = decode_cbor(&ack_f.payload).unwrap();
        assert!(ack.accepted);
        (s, key, 2)
    }

    fn seed_test_view(store_dir: &std::path::Path, view_name: &str) -> epochfork_store::IngestReport {
        let store = DatasetStore::open_or_create(store_dir).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..16)
            .map(|i| {
                let toks: Vec<u32> = (0..64).map(|t| ((i * 97 + t) % 4096) as u32).collect();
                (
                    toks,
                    DocMeta {
                        domain_id: (i % 2) as u16,
                        quality_score: 0.95,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        store
            .ingest_tokens(view_name, &docs, &IngestOptions::default())
            .unwrap()
    }

    // Spawn a one-shot custom TLS 1.3 mock Hub that handles Hello and then runs `handler`.
    async fn spawn_mock_hub<F, Fut>(
        token: &str,
        handler: F,
    ) -> (String, String, tokio::task::JoinHandle<()>)
    where
        F: FnOnce(
                tokio_rustls::server::TlsStream<tokio::net::TcpStream>,
                [u8; 32],
            ) -> Fut
            + Send
            + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        use crate::proto::{
            derive_mac_key, encode_cbor, read_frame, write_frame, HelloAckMsg, CONTROL_STREAM,
            FLAG_MAC,
        };
        let tls = crate::tls::generate_tls13_server_config(vec![
            "localhost".into(),
            "127.0.0.1".into(),
        ])
        .unwrap();
        let fp = tls.cert_blake3_hex.clone();
        let acceptor = tokio_rustls::TlsAcceptor::from(tls.config);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let key = derive_mac_key(token);

        let jh = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut s = acceptor.accept(tcp).await.unwrap();
            let hello = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(hello.msg_type, MsgType::Hello);
            write_frame(
                &mut s,
                &Frame {
                    stream_id: CONTROL_STREAM,
                    msg_type: MsgType::HelloAck,
                    flags: FLAG_MAC,
                    seq: 1,
                    payload: encode_cbor(&HelloAckMsg {
                        accepted: true,
                        initial_credit_bytes: 1024 * 1024,
                        server_note: "mock".into(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            handler(s, key).await;
        });

        (addr, fp, jh)
    }

    #[tokio::test]
    async fn efn01_server_rejects_unsafe_paths_across_all_rpcs() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptCommitReq, CkptDownloadReq,
            CkptUploadInitReq, ErrorMsg, ShardChunkReq, ViewGetReq, FLAG_MAC,
        };
        let dir = tempdir().unwrap();
        let token = "efn01-token";
        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: dir.path().join("ckpts"),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();

        let (mut s, key, mut seq) =
            raw_connect_authed(&hub.addr.to_string(), &hub.cert_blake3_hex, token).await;
        let valid_hash = "a".repeat(64);
        let bad_components = [
            "C:",
            "D:evil",
            ".",
            "..",
            "../escape",
            "foo:ads",
            "a\0b",
            "CON",
            "nul.txt",
            "a\\b",
        ];

        for (i, bad) in bad_components.iter().enumerate() {
            let sid = (i as u32) * 10 + 1;

            // 1. ViewGet
            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid,
                    msg_type: MsgType::ViewGet,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&ViewGetReq {
                        view_name: (*bad).into(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "ViewGet must reject {bad:?}");
            let em: ErrorMsg = decode_cbor(&f.payload).unwrap();
            assert_eq!(em.code, 400);

            // 2. ShardChunkReq
            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid + 1,
                    msg_type: MsgType::ShardChunkReq,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&ShardChunkReq {
                        shard_id: (*bad).into(),
                        offset: 0,
                        length: 64,
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "ShardChunkReq must reject {bad:?}");
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);

            // 3. CkptUploadInit (bad run_id, bad rel_path)
            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid + 2,
                    msg_type: MsgType::CkptUploadInit,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&CkptUploadInitReq {
                        run_id: (*bad).into(),
                        branch: "main".into(),
                        rel_path: "steps/step_00000000.epckpt".into(),
                        total_size: 4,
                        expected_blake3_hex: valid_hash.clone(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "CkptUploadInit run_id must reject {bad:?}");
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);

            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid + 3,
                    msg_type: MsgType::CkptUploadInit,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&CkptUploadInitReq {
                        run_id: "run1".into(),
                        branch: "main".into(),
                        rel_path: (*bad).into(),
                        total_size: 4,
                        expected_blake3_hex: valid_hash.clone(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "CkptUploadInit rel_path must reject {bad:?}");
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);

            // 4. CkptCommit
            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid + 4,
                    msg_type: MsgType::CkptCommit,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&CkptCommitReq {
                        run_id: "run1".into(),
                        branch: (*bad).into(),
                        rel_path: "steps/step_00000000.epckpt".into(),
                        expected_blake3_hex: valid_hash.clone(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "CkptCommit must reject {bad:?}");
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);

            // 5. CkptDownloadReq
            seq += 1;
            write_frame(
                &mut s,
                &Frame {
                    stream_id: sid + 5,
                    msg_type: MsgType::CkptDownloadReq,
                    flags: FLAG_MAC,
                    seq,
                    payload: encode_cbor(&CkptDownloadReq {
                        run_id: "run1".into(),
                        branch: "main".into(),
                        rel_path: format!("steps/{bad}"),
                        offset: 0,
                        length: 64,
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error, "CkptDownloadReq must reject {bad:?}");
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);
        }

        drop(s);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn02_client_path_validation_and_ckpt06_rewritten_base_data_file() {
        let dir = tempdir().unwrap();
        let cache = LocalLruCache::open(dir.path().join("cache"), 4 * 1024 * 1024).unwrap();
        assert!(cache.shard_path("0123456789abcdef0123456789abcdef").is_ok());
        for bad in ["../outside", "C:evil", "CON", "short", "0123456789ABCDEF0123456789ABCDEF"] {
            assert!(cache.shard_path(bad).is_err(), "shard_path must reject {bad:?}");
        }

        let token = "efn02-token";
        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("hub_store"),
                ckpt_root: dir.path().join("hub_ckpts"),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let mut client = HubClient::connect(&hub.addr.to_string(), &hub.cert_blake3_hex, token)
            .await
            .unwrap();

        // Invalid run_id / branch rejected locally on push and pull
        assert!(matches!(
            client
                .push_checkpoint_step(dir.path(), "../bad", "main", 0)
                .await,
            Err(HubError::InvalidPath(_))
        ));
        assert!(matches!(
            client
                .pull_checkpoint_step(dir.path(), "run1", "CON", 0)
                .await,
            Err(HubError::InvalidPath(_))
        ));

        // CKPT-06 lockstep: rewrite base step 0 so its `data_file` is `step_00000000_r*.epckpt`
        let worker_ckpt = dir.path().join("worker_ckpts");
        let mut ckptr =
            AsyncCheckpointer::open(CkptConfig::new(&worker_ckpt, "run_r1", "main")).unwrap();
        let w0_old: Vec<u8> = (0..1024u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let w0_new: Vec<u8> = (0..1024u32)
            .flat_map(|i| (i as f32 + 1.5).to_le_bytes())
            .collect();
        let w2_delta: Vec<u8> = (0..1024u32)
            .flat_map(|i| (i as f32 + 1.75).to_le_bytes())
            .collect();

        for (step, bytes, force_base) in [
            (0, w0_old, true),
            (0, w0_new.clone(), true),
            (2, w2_delta.clone(), false),
        ] {
            ckptr
                .save_async(
                    step,
                    vec![TensorInput {
                        name: "w".into(),
                        shape: vec![1024],
                        dtype: TensorDtype::Fp32,
                        source: TensorSource::Host(bytes),
                    }],
                    None,
                    None,
                    "{}".into(),
                    force_base,
                )
                .unwrap();
            ckptr.flush().unwrap();
        }
        drop(ckptr);

        let base_m = epochfork_ckpt::load_manifest(&worker_ckpt, "run_r1", "main", 0).unwrap();
        assert_ne!(
            base_m.data_file, "step_00000000.epckpt",
            "CKPT-06 rewrite must allocate versioned data_file"
        );
        // Remove the old unreferenced `step_00000000.epckpt` so any hardcoded lookup would fail!
        let stale_old = epochfork_ckpt::branch_dir(&worker_ckpt, "run_r1", "main")
            .join("steps")
            .join("step_00000000.epckpt");
        let _ = std::fs::remove_file(&stale_old);

        let summary = client
            .push_checkpoint_step(&worker_ckpt, "run_r1", "main", 2)
            .await
            .unwrap();
        assert!(summary.files_uploaded >= 4);

        let consumer_ckpt = dir.path().join("consumer_ckpts");
        client
            .pull_checkpoint_step(&consumer_ckpt, "run_r1", "main", 2)
            .await
            .unwrap();
        let restored = restore_checkpoint(&consumer_ckpt, "run_r1", "main", 2).unwrap();
        assert_eq!(restored.tensors[0].bytes, w2_delta);

        drop(client);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn03_proto_pre_alloc_mac_limit_and_hub_dos_caps() {
        use crate::proto::{
            derive_mac_key, read_frame, read_frame_with_limit, FLAG_MAC, FRAME_MAGIC,
            MAX_PRE_AUTH_PAYLOAD_BYTES,
        };
        let key = derive_mac_key("efn03-tok");

        // 1. Header declares 16 MiB payload WITHOUT FLAG_MAC and 0 body bytes ->
        // MUST fail immediately with MacInvalid (NOT UnexpectedEof) before allocating payload!
        let mut hdr = [0u8; 24];
        hdr[0..4].copy_from_slice(&FRAME_MAGIC);
        hdr[4..8].copy_from_slice(&0u32.to_le_bytes());
        hdr[8] = MsgType::Hello as u8;
        hdr[9] = 0; // FLAG_MAC missing!
        hdr[10..14].copy_from_slice(&(16u32 * 1024 * 1024).to_le_bytes());
        let err = read_frame(&mut std::io::Cursor::new(hdr.to_vec()), Some(&key)).await;
        assert!(matches!(err, Err(ProtoError::MacInvalid)), "got {err:?}");

        // 2. Pre-auth 64 KiB cap rejects 128 KiB payload header immediately
        hdr[9] = FLAG_MAC;
        hdr[10..14].copy_from_slice(&(128u32 * 1024).to_le_bytes());
        let err2 = read_frame_with_limit(
            &mut std::io::Cursor::new(hdr.to_vec()),
            Some(&key),
            MAX_PRE_AUTH_PAYLOAD_BYTES,
        )
        .await;
        assert!(matches!(err2, Err(ProtoError::PayloadTooLarge(131072))), "got {err2:?}");

        // 3. Stalled 16 MiB payload with only 16 bytes -> clean UnexpectedEof via incremental read
        hdr[10..14].copy_from_slice(&(16u32 * 1024 * 1024).to_le_bytes());
        let mut short_wire = hdr.to_vec();
        short_wire.extend_from_slice(&[0xAB; 16]);
        let err3 = read_frame(&mut std::io::Cursor::new(short_wire), Some(&key)).await;
        assert!(
            matches!(err3, Err(ProtoError::Io(ref e)) if e.kind() == std::io::ErrorKind::UnexpectedEof),
            "got {err3:?}"
        );

        // 4. Hub semaphore connection cap & handshake timeout
        let dir = tempdir().unwrap();
        let token = "efn03-hub";
        let hub = start_hub_with_limits(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: dir.path().join("ckpts"),
                auth_token: token.into(),
            },
            HubLimits {
                max_connections: 2,
                handshake_timeout: std::time::Duration::from_millis(200),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // Stalled raw TCP socket (never sends TLS ClientHello) must be closed by server timeout
        let mut stalled = tokio::net::TcpStream::connect(&addr).await.unwrap();
        let mut one = [0u8; 1];
        let read_res = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            tokio::io::AsyncReadExt::read(&mut stalled, &mut one),
        )
        .await
        .expect("server must close stalled handshake within timeout");
        assert!(matches!(read_res, Ok(0) | Err(_)));
        drop(stalled);

        // Connection cap: 2 active clients saturate semaphore; 3rd waits until 1st drops
        let c1 = HubClient::connect(&addr, &fp, token).await.unwrap();
        let c2 = HubClient::connect(&addr, &fp, token).await.unwrap();
        let addr3 = addr.clone();
        let fp3 = fp.clone();
        let mut third = tokio::spawn(async move { HubClient::connect(&addr3, &fp3, token).await });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(150), &mut third)
                .await
                .is_err(),
            "3rd connection must be blocked while max_connections=2 permits are held"
        );
        drop(c1);
        let c3 = tokio::time::timeout(std::time::Duration::from_secs(2), third)
            .await
            .expect("3rd connection should proceed once a slot frees")
            .unwrap()
            .unwrap();
        drop(c2);
        drop(c3);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn04_credit_window_and_end_to_end_flow_control() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptChunkMsg, CkptUploadAckResp,
            CkptUploadInitReq, CreditGrantMsg, ErrorMsg, CONTROL_STREAM, FLAG_MAC,
        };

        // 1. CreditWindow unit checks: no 0-byte insert for unknown stream, remove cleans up
        let mut cw = CreditWindow::new();
        assert!(!cw.try_consume(42, 0));
        assert_eq!(cw.tracked_streams(), 0);
        cw.grant(7, 100);
        assert!(cw.try_consume(7, 60));
        assert_eq!(cw.available(7), 40);
        assert!(!cw.try_consume(7, 41));
        assert_eq!(cw.remove(7), Some(40));
        assert_eq!(cw.tracked_streams(), 0);

        // 2. End-to-end upload larger than small initial_credit_bytes exercises CreditGrant loop
        let dir = tempdir().unwrap();
        let token = "efn04-tok";
        let hub = start_hub_with_limits(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: dir.path().join("ckpts"),
                auth_token: token.into(),
            },
            HubLimits {
                initial_credit_bytes: 64 * 1024,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let blob_path = dir.path().join("blob.bin");
        let payload: Vec<u8> = (0..320 * 1024).map(|i| (i % 251) as u8).collect();
        std::fs::write(&blob_path, &payload).unwrap();

        let mut client = HubClient::connect(&hub.addr.to_string(), &hub.cert_blake3_hex, token)
            .await
            .unwrap();
        let (sent, resumed, skipped) = client
            .upload_file_resumable("run_fc", "main", "steps/blob.bin", &blob_path, None)
            .await
            .unwrap();
        assert!(!skipped);
        assert_eq!(resumed, 0);
        assert_eq!(sent, payload.len() as u64);
        // Only CONTROL_STREAM remains tracked; stream `sid` was removed on completion.
        assert_eq!(client.tracked_credit_streams(), 1);
        drop(client);

        // 3. Server fails closed with 429 on over-credit chunk & rejects client self-CreditGrant
        let (mut raw, key, mut seq) =
            raw_connect_authed(&hub.addr.to_string(), &hub.cert_blake3_hex, token).await;
        let big = vec![0x55u8; 128 * 1024];
        let digest = hex::encode(blake3::hash(&big).as_bytes());
        seq += 1;
        write_frame(
            &mut raw,
            &Frame {
                stream_id: 9,
                msg_type: MsgType::CkptUploadInit,
                flags: FLAG_MAC,
                seq,
                payload: encode_cbor(&CkptUploadInitReq {
                    run_id: "run_fc".into(),
                    branch: "main".into(),
                    rel_path: "steps/over.bin".into(),
                    total_size: big.len() as u64,
                    expected_blake3_hex: digest,
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let ack_f = read_frame(&mut raw, Some(&key)).await.unwrap();
        assert_eq!(ack_f.msg_type, MsgType::CkptUploadAck);
        let ack: CkptUploadAckResp = decode_cbor(&ack_f.payload).unwrap();
        assert_eq!(ack.credit_bytes, 64 * 1024);

        // Attempt to forge credits via client->server CreditGrant -> rejected with 400
        seq += 1;
        write_frame(
            &mut raw,
            &Frame {
                stream_id: CONTROL_STREAM,
                msg_type: MsgType::CreditGrant,
                flags: FLAG_MAC,
                seq,
                payload: encode_cbor(&CreditGrantMsg {
                    target_stream: 9,
                    add_bytes: 1024 * 1024,
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let err_g = read_frame(&mut raw, Some(&key)).await.unwrap();
        assert_eq!(err_g.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&err_g.payload).unwrap().code, 400);

        // Send 128 KiB chunk (> 64 KiB credit) -> server MUST fail closed with 429
        seq += 1;
        write_frame(
            &mut raw,
            &Frame {
                stream_id: 9,
                msg_type: MsgType::CkptChunk,
                flags: FLAG_MAC,
                seq,
                payload: encode_cbor(&CkptChunkMsg {
                    offset: 0,
                    data: big,
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let err_f = read_frame(&mut raw, Some(&key)).await.unwrap();
        assert_eq!(err_f.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&err_f.payload).unwrap().code, 429);

        drop(raw);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn05_efn06_atomic_publish_and_missing_files_fail_closed() {
        let dir = tempdir().unwrap();
        let hub_ckpt = dir.path().join("hub_ckpts");
        let worker_ckpt = dir.path().join("worker_ckpts");
        let token = "efn05-tok";

        let mut ckptr =
            AsyncCheckpointer::open(CkptConfig::new(&worker_ckpt, "runM", "main")).unwrap();
        let base_w: Vec<u8> = (0..512u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let delta_w: Vec<u8> = (0..512u32)
            .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
            .collect();
        for (step, w, is_b) in [(0, base_w, true), (2, delta_w, false)] {
            ckptr
                .save_async(
                    step,
                    vec![TensorInput {
                        name: "w".into(),
                        shape: vec![512],
                        dtype: TensorDtype::Fp32,
                        source: TensorSource::Host(w),
                    }],
                    None,
                    None,
                    "{}".into(),
                    is_b,
                )
                .unwrap();
            ckptr.flush().unwrap();
        }
        drop(ckptr);

        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("hub_store"),
                ckpt_root: hub_ckpt.clone(),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let mut client = HubClient::connect(&hub.addr.to_string(), &hub.cert_blake3_hex, token)
            .await
            .unwrap();
        client
            .push_checkpoint_step(&worker_ckpt, "runM", "main", 2)
            .await
            .unwrap();

        // Delete base data file on Hub -> pull_checkpoint_step MUST return Remote { code: 404 }
        // and MUST NOT commit step_00000002.manifest.cbor or leave .tmp files!
        let hub_base_data = epochfork_ckpt::branch_dir(&hub_ckpt, "runM", "main")
            .join("steps")
            .join("step_00000000.epckpt");
        std::fs::remove_file(&hub_base_data).unwrap();

        let consumer = dir.path().join("consumer_missing_base");
        let err = client
            .pull_checkpoint_step(&consumer, "runM", "main", 2)
            .await
            .unwrap_err();
        assert!(matches!(err, HubError::Remote { code: 404, .. }), "got {err:?}");

        let consumer_steps = epochfork_ckpt::branch_dir(&consumer, "runM", "main").join("steps");
        assert!(
            !consumer_steps.join("step_00000002.manifest.cbor").exists(),
            "manifest must not be published when base data file is missing"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&consumer_steps)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");

        drop(client);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn06_wal_download_error_propagates_instead_of_swallowing() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptDownloadReq, CkptDownloadResp,
            ErrorMsg, FLAG_EOS, FLAG_MAC,
        };
        let dir = tempdir().unwrap();
        let token = "efn06-wal";

        let mut manifest = epochfork_ckpt::CheckpointManifest {
            version: 1,
            run_id: "runW".into(),
            branch: "main".into(),
            step: 0,
            is_base: true,
            base_branch: "main".into(),
            base_step: 0,
            base_data_file: None,
            base_manifest_blake3: None,
            manifest_blake3: None,
            cursor: None,
            metadata_json: "{}".into(),
            rng_chunk: None,
            tensors: Vec::new(),
            total_raw_bytes: 0,
            total_compressed_bytes: 0,
            stall_us: 0,
            data_file: "step_00000000.epckpt".into(),
        };
        manifest.manifest_blake3 = Some(manifest.compute_manifest_blake3().unwrap());
        let mut mbytes = Vec::new();
        ciborium::into_writer(&manifest, &mut mbytes).unwrap();
        let mhex = hex::encode(blake3::hash(&mbytes).as_bytes());
        let dbytes = b"ckpt-payload".to_vec();
        let dhex = hex::encode(blake3::hash(&dbytes).as_bytes());

        let (maddr, mfp, mjh) = spawn_mock_hub(token, move |mut s, key| async move {
            let mut seq = 1u64;
            for _ in 0..3 {
                let f = read_frame(&mut s, Some(&key)).await.unwrap();
                let req: CkptDownloadReq = decode_cbor(&f.payload).unwrap();
                seq += 1;
                if req.rel_path == "steps/step_00000000.manifest.cbor" {
                    write_frame(
                        &mut s,
                        &Frame {
                            stream_id: f.stream_id,
                            msg_type: MsgType::CkptDownloadResp,
                            flags: FLAG_MAC,
                            seq,
                            payload: encode_cbor(&CkptDownloadResp {
                                exists: true,
                                offset: 0,
                                total_size: mbytes.len() as u64,
                                blake3_hex: mhex.clone(),
                                data: mbytes.clone(),
                            })
                            .unwrap(),
                        },
                        Some(&key),
                    )
                    .await
                    .unwrap();
                } else if req.rel_path == "steps/step_00000000.epckpt" {
                    write_frame(
                        &mut s,
                        &Frame {
                            stream_id: f.stream_id,
                            msg_type: MsgType::CkptDownloadResp,
                            flags: FLAG_MAC,
                            seq,
                            payload: encode_cbor(&CkptDownloadResp {
                                exists: true,
                                offset: 0,
                                total_size: dbytes.len() as u64,
                                blake3_hex: dhex.clone(),
                                data: dbytes.clone(),
                            })
                            .unwrap(),
                        },
                        Some(&key),
                    )
                    .await
                    .unwrap();
                } else if req.rel_path == "run.epwal" {
                    write_frame(
                        &mut s,
                        &Frame {
                            stream_id: f.stream_id,
                            msg_type: MsgType::Error,
                            flags: FLAG_MAC | FLAG_EOS,
                            seq,
                            payload: encode_cbor(&ErrorMsg {
                                code: 500,
                                message: "disk I/O failure reading run.epwal".into(),
                            })
                            .unwrap(),
                        },
                        Some(&key),
                    )
                    .await
                    .unwrap();
                }
            }
        })
        .await;

        let mut client = HubClient::connect(&maddr, &mfp, token).await.unwrap();
        let out = dir.path().join("wal_err");
        let err = client
            .pull_checkpoint_step(&out, "runW", "main", 0)
            .await
            .unwrap_err();
        assert!(matches!(err, HubError::Remote { code: 500, .. }), "got {err:?}");
        // Because WAL errored, step manifest MUST NOT have been atomically published!
        let mdest = epochfork_ckpt::manifest_path(
            &epochfork_ckpt::branch_dir(&out, "runW", "main"),
            0,
        );
        assert!(!mdest.exists());
        let _ = mjh.await;
    }

    #[tokio::test]
    async fn efn07_view_and_shard_integrity_verification() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, ShardChunkReq, ShardChunkResp,
            ViewGetReq, ViewGetResp, FLAG_EOS, FLAG_MAC,
        };
        let dir = tempdir().unwrap();
        let hub_store = dir.path().join("hub_store");
        let report = seed_test_view(&hub_store, "v_int");
        let shard_id = report.shard_ids[0].clone();
        let token = "efn07-tok";

        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: hub_store.clone(),
                ckpt_root: dir.path().join("hub_ckpts"),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // 1. Pull view cleanly, then corrupt cached shard on disk -> next sync_view_to_cache
        // detects corrupted cache hit, re-downloads & heals it!
        let mut cache = LocalLruCache::open(dir.path().join("cache"), 16 * 1024 * 1024).unwrap();
        let mut client = HubClient::connect(&addr, &fp, token).await.unwrap();
        client.sync_view_to_cache("v_int", &mut cache).await.unwrap();
        let cached_sp = cache.shard_path(&shard_id).unwrap();
        {
            let mut raw = std::fs::read(&cached_sp).unwrap();
            raw[72] ^= 0xFF; // flip byte in block payload keeping identical file length!
            std::fs::write(&cached_sp, &raw).unwrap();
        }
        client.sync_view_to_cache("v_int", &mut cache).await.unwrap();
        let ds = DatasetStore::open_existing(cache.root()).unwrap();
        ds.open_view("v_int").unwrap().verify_all_shards().unwrap();

        // 2. Corrupt shard on Hub -> client MUST fail closed BEFORE writing views/v_int.cbor
        let hub_sp = hub_store.join("shards").join(format!("{shard_id}.epfk"));
        let orig_bytes = std::fs::read(&hub_sp).unwrap();
        {
            let mut bad = orig_bytes.clone();
            bad[72] ^= 0x01;
            std::fs::write(&hub_sp, &bad).unwrap();
        }
        let mut cache2 = LocalLruCache::open(dir.path().join("cache2"), 16 * 1024 * 1024).unwrap();
        assert!(client.sync_view_to_cache("v_int", &mut cache2).await.is_err());
        assert!(
            !cache2.root().join("views").join("v_int.cbor").exists(),
            "view manifest must not be committed if shard fails verification"
        );

        // 3. Server ViewGet with 0-byte shard -> fails closed with Error frame (500)
        std::fs::write(&hub_sp, b"").unwrap();
        let err_zero = client.sync_view_to_cache("v_int", &mut cache2).await.unwrap_err();
        assert!(matches!(err_zero, HubError::Remote { code: 500, .. }), "got {err_zero:?}");

        // 4. Server ViewGet with missing shard -> fails closed with Error frame (404)
        std::fs::remove_file(&hub_sp).unwrap();
        let err_miss = client.sync_view_to_cache("v_int", &mut cache2).await.unwrap_err();
        assert!(matches!(err_miss, HubError::Remote { code: 404, .. }), "got {err_miss:?}");

        drop(client);
        hub.shutdown().await;

        // 5. Mock server sending early empty ShardChunkResp -> client fails closed & deletes tmp
        let manifest_bytes = std::fs::read(hub_store.join("views").join("v_int.cbor")).unwrap();
        let shard_id_m = shard_id.clone();
        let orig_len = orig_bytes.len() as u64;
        let (maddr, mfp, mjh) = spawn_mock_hub(token, move |mut s, key| async move {
            let f1 = read_frame(&mut s, Some(&key)).await.unwrap();
            let _req: ViewGetReq = decode_cbor(&f1.payload).unwrap();
            write_frame(
                &mut s,
                &Frame {
                    stream_id: f1.stream_id,
                    msg_type: MsgType::ViewResp,
                    flags: FLAG_MAC | FLAG_EOS,
                    seq: 2,
                    payload: encode_cbor(&ViewGetResp {
                        view_name: "v_int".into(),
                        manifest_cbor: manifest_bytes,
                        shard_sizes: vec![(shard_id_m.clone(), orig_len)],
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f2 = read_frame(&mut s, Some(&key)).await.unwrap();
            let sreq: ShardChunkReq = decode_cbor(&f2.payload).unwrap();
            write_frame(
                &mut s,
                &Frame {
                    stream_id: f2.stream_id,
                    msg_type: MsgType::ShardChunkResp,
                    flags: FLAG_MAC,
                    seq: 3,
                    payload: encode_cbor(&ShardChunkResp {
                        shard_id: sreq.shard_id,
                        offset: 0,
                        total_size: orig_len,
                        data: Vec::new(), // premature empty chunk!
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
        })
        .await;

        let mut cache3 = LocalLruCache::open(dir.path().join("cache3"), 16 * 1024 * 1024).unwrap();
        let mut mclient = HubClient::connect(&maddr, &mfp, token).await.unwrap();
        assert!(matches!(
            mclient.sync_view_to_cache("v_int", &mut cache3).await,
            Err(HubError::Integrity { .. })
        ));
        let tmp_files: Vec<_> = std::fs::read_dir(cache3.root().join("shards"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(tmp_files.is_empty(), "temp file must be deleted on error");
        let _ = mjh.await;
    }

    #[tokio::test]
    async fn efn08_ckpt_download_digest_cache_hashes_once_per_len_mtime() {
        let dir = tempdir().unwrap();
        let hub_ckpt = dir.path().join("hub_ckpts");
        let token = "efn08-tok";

        // Create a multi-chunk (> 1.5 MiB) checkpoint file so download takes 4 chunks of 512 KiB
        let bdir = epochfork_ckpt::branch_dir(&hub_ckpt, "run_cache", "main");
        std::fs::create_dir_all(bdir.join("steps")).unwrap();
        let big_data: Vec<u8> = (0..1_600_000usize).map(|i| (i % 253) as u8).collect();
        let data_path = bdir.join("steps").join("step_00000000.epckpt");
        std::fs::write(&data_path, &big_data).unwrap();

        // Also write a minimal valid base manifest referencing it so pull_checkpoint_step downloads it
        let mut manifest = epochfork_ckpt::CheckpointManifest {
            version: 1,
            run_id: "run_cache".into(),
            branch: "main".into(),
            step: 0,
            is_base: true,
            base_branch: "main".into(),
            base_step: 0,
            base_data_file: None,
            base_manifest_blake3: None,
            manifest_blake3: None,
            cursor: None,
            metadata_json: "{}".into(),
            rng_chunk: None,
            tensors: Vec::new(),
            total_raw_bytes: 0,
            total_compressed_bytes: 0,
            stall_us: 0,
            data_file: "step_00000000.epckpt".into(),
        };
        manifest.manifest_blake3 = Some(manifest.compute_manifest_blake3().unwrap());
        let mut mbytes = Vec::new();
        ciborium::into_writer(&manifest, &mut mbytes).unwrap();
        std::fs::write(epochfork_ckpt::manifest_path(&bdir, 0), &mbytes).unwrap();

        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("hub_store"),
                ckpt_root: hub_ckpt,
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let mut client = HubClient::connect(&hub.addr.to_string(), &hub.cert_blake3_hex, token)
            .await
            .unwrap();

        // First pull: 1 hash for manifest + 1 hash for 4-chunk data file = 2 hashes (NOT 5!)
        let out1 = dir.path().join("out1");
        client
            .pull_checkpoint_step(&out1, "run_cache", "main", 0)
            .await
            .unwrap();
        let count_after_first = hub.digest_hash_count();
        assert_eq!(
            count_after_first, 2,
            "expected exactly 1 hash for manifest + 1 hash for multi-chunk data file"
        );

        // Second pull with unchanged files: 0 additional hashes!
        let out2 = dir.path().join("out2");
        client
            .pull_checkpoint_step(&out2, "run_cache", "main", 0)
            .await
            .unwrap();
        assert_eq!(hub.digest_hash_count(), count_after_first);

        // Modify file length -> cache invalidates and re-hashes once
        let mut big_data2 = big_data;
        big_data2.extend_from_slice(&[9u8; 4096]);
        std::fs::write(&data_path, &big_data2).unwrap();
        let out3 = dir.path().join("out3");
        client
            .pull_checkpoint_step(&out3, "run_cache", "main", 0)
            .await
            .unwrap();
        assert_eq!(hub.digest_hash_count(), count_after_first + 1);
        assert_eq!(
            std::fs::read(
                epochfork_ckpt::branch_dir(&out3, "run_cache", "main")
                    .join("steps")
                    .join("step_00000000.epckpt")
            )
            .unwrap(),
            big_data2
        );

        drop(client);
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn efn09_upload_integrity_part_scoping_locking_and_caps() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptChunkMsg, CkptCommitReq,
            CkptUploadInitReq, ErrorMsg, FLAG_MAC,
        };
        let dir = tempdir().unwrap();
        let hub_ckpt = dir.path().join("hub_ckpts");
        let token = "efn09-tok";
        let hub = start_hub_with_limits(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: hub_ckpt.clone(),
                auth_token: token.into(),
            },
            HubLimits {
                max_uploads_per_connection: 2,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // 1. .part scoping by digest prefix prevents stale resume when file contents change
        let v1_path = dir.path().join("v1.bin");
        let v2_path = dir.path().join("v2.bin");
        let v1_bytes = vec![0x11u8; 8192];
        let v2_bytes = vec![0x22u8; 8192];
        std::fs::write(&v1_path, &v1_bytes).unwrap();
        std::fs::write(&v2_path, &v2_bytes).unwrap();

        let mut c = HubClient::connect(&addr, &fp, token).await.unwrap();
        assert!(c
            .upload_file_resumable("run9", "main", "steps/target.bin", &v1_path, Some(4096))
            .await
            .is_err());
        c.reconnect().await.unwrap();
        // Uploading v2 (different digest) to same rel_path must start at resume_offset 0!
        let (sent, resumed, skipped) = c
            .upload_file_resumable("run9", "main", "steps/target.bin", &v2_path, None)
            .await
            .unwrap();
        assert!(!skipped);
        assert_eq!(resumed, 0);
        assert_eq!(sent, v2_bytes.len() as u64);
        assert_eq!(
            std::fs::read(
                epochfork_ckpt::branch_dir(&hub_ckpt, "run9", "main")
                    .join("steps")
                    .join("target.bin")
            )
            .unwrap(),
            v2_bytes
        );
        drop(c);

        // 2. Raw protocol checks: invalid blake3 hex, concurrent target lock (409),
        // offset mismatch / past total_size, commit mismatch, and max_uploads_per_connection (429)
        let (mut r1, key, mut seq1) = raw_connect_authed(&addr, &fp, token).await;
        let (mut r2, _, mut seq2) = raw_connect_authed(&addr, &fp, token).await;

        // Invalid expected_blake3_hex (uppercase / short)
        for bad_hex in ["short", &"A".repeat(64), &"z".repeat(64)] {
            seq1 += 1;
            write_frame(
                &mut r1,
                &Frame {
                    stream_id: 1,
                    msg_type: MsgType::CkptUploadInit,
                    flags: FLAG_MAC,
                    seq: seq1,
                    payload: encode_cbor(&CkptUploadInitReq {
                        run_id: "run9".into(),
                        branch: "main".into(),
                        rel_path: "steps/badhex.bin".into(),
                        total_size: 4,
                        expected_blake3_hex: bad_hex.into(),
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
            let f = read_frame(&mut r1, Some(&key)).await.unwrap();
            assert_eq!(f.msg_type, MsgType::Error);
            assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);
        }

        // r1 starts upload on steps/lock.bin (slot 1 of 2)
        let d_lock = hex::encode(blake3::hash(b"abcd").as_bytes());
        seq1 += 1;
        write_frame(
            &mut r1,
            &Frame {
                stream_id: 10,
                msg_type: MsgType::CkptUploadInit,
                flags: FLAG_MAC,
                seq: seq1,
                payload: encode_cbor(&CkptUploadInitReq {
                    run_id: "run9".into(),
                    branch: "main".into(),
                    rel_path: "steps/lock.bin".into(),
                    total_size: 4,
                    expected_blake3_hex: d_lock.clone(),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        assert_eq!(
            read_frame(&mut r1, Some(&key)).await.unwrap().msg_type,
            MsgType::CkptUploadAck
        );

        // r2 concurrently attempts same target -> 409 conflict
        seq2 += 1;
        write_frame(
            &mut r2,
            &Frame {
                stream_id: 10,
                msg_type: MsgType::CkptUploadInit,
                flags: FLAG_MAC,
                seq: seq2,
                payload: encode_cbor(&CkptUploadInitReq {
                    run_id: "run9".into(),
                    branch: "main".into(),
                    rel_path: "steps/lock.bin".into(),
                    total_size: 4,
                    expected_blake3_hex: d_lock.clone(),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let f_lock = read_frame(&mut r2, Some(&key)).await.unwrap();
        assert_eq!(f_lock.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&f_lock.payload).unwrap().code, 409);

        // r1 starts slot 2 of 2 on steps/slot2.bin, then slot 3 -> 429 cap!
        seq1 += 1;
        write_frame(
            &mut r1,
            &Frame {
                stream_id: 11,
                msg_type: MsgType::CkptUploadInit,
                flags: FLAG_MAC,
                seq: seq1,
                payload: encode_cbor(&CkptUploadInitReq {
                    run_id: "run9".into(),
                    branch: "main".into(),
                    rel_path: "steps/slot2.bin".into(),
                    total_size: 4,
                    expected_blake3_hex: d_lock.clone(),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        assert_eq!(
            read_frame(&mut r1, Some(&key)).await.unwrap().msg_type,
            MsgType::CkptUploadAck
        );

        seq1 += 1;
        write_frame(
            &mut r1,
            &Frame {
                stream_id: 12,
                msg_type: MsgType::CkptUploadInit,
                flags: FLAG_MAC,
                seq: seq1,
                payload: encode_cbor(&CkptUploadInitReq {
                    run_id: "run9".into(),
                    branch: "main".into(),
                    rel_path: "steps/slot3.bin".into(),
                    total_size: 4,
                    expected_blake3_hex: d_lock.clone(),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let f_cap = read_frame(&mut r1, Some(&key)).await.unwrap();
        assert_eq!(f_cap.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&f_cap.payload).unwrap().code, 429);

        // Out-of-bounds chunk past total_size on stream 11 -> 400
        seq1 += 1;
        write_frame(
            &mut r1,
            &Frame {
                stream_id: 11,
                msg_type: MsgType::CkptChunk,
                flags: FLAG_MAC,
                seq: seq1,
                payload: encode_cbor(&CkptChunkMsg {
                    offset: 0,
                    data: vec![1, 2, 3, 4, 5], // 5 > total_size 4
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let f_oob = read_frame(&mut r1, Some(&key)).await.unwrap();
        assert_eq!(f_oob.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&f_oob.payload).unwrap().code, 400);

        // Commit metadata mismatch on stream 10 -> 400
        seq1 += 1;
        write_frame(
            &mut r1,
            &Frame {
                stream_id: 10,
                msg_type: MsgType::CkptCommit,
                flags: FLAG_MAC,
                seq: seq1,
                payload: encode_cbor(&CkptCommitReq {
                    run_id: "run9".into(),
                    branch: "other_branch".into(),
                    rel_path: "steps/lock.bin".into(),
                    expected_blake3_hex: d_lock,
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let f_cm = read_frame(&mut r1, Some(&key)).await.unwrap();
        assert_eq!(f_cm.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&f_cm.payload).unwrap().code, 400);

        drop(r1);
        drop(r2);
        hub.shutdown().await;
    }

    #[test]
    fn efn10_lru_cache_hygiene_and_locked_eviction() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("cache");
        let shards_dir = root.join("shards");
        std::fs::create_dir_all(&shards_dir).unwrap();

        let id1 = "11111111111111111111111111111111";
        std::fs::write(shards_dir.join(format!("{id1}.epfk")), vec![1u8; 600 * 1024]).unwrap();
        std::fs::write(shards_dir.join("stale.epfk.tmp"), b"stale").unwrap();
        std::fs::write(shards_dir.join(".hidden.tmp"), b"stale2").unwrap();
        std::fs::write(shards_dir.join("not_a_shard.epfk"), b"junk").unwrap();
        std::fs::write(shards_dir.join("notes.txt"), b"ignore").unwrap();

        #[allow(unused_mut)]
        let mut cache = LocalLruCache::open(&root, 1024 * 1024).unwrap();
        assert!(!shards_dir.join("stale.epfk.tmp").exists(), "stale .epfk.tmp must be purged");
        assert!(!shards_dir.join(".hidden.tmp").exists(), "stale .tmp must be purged");
        assert_eq!(cache.tracked_count(), 1);
        assert_eq!(cache.total_bytes(), 600 * 1024);

        // Windows exclusive handle locks id1 so remove_file fails during eviction
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let id2 = "22222222222222222222222222222222";
            let lock_file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(shards_dir.join(format!("{id1}.epfk")))
                .unwrap();

            std::fs::write(shards_dir.join(format!("{id2}.epfk")), vec![2u8; 600 * 1024]).unwrap();
            cache.touch(id2, 600 * 1024);

            // id1 could not be deleted, so BOTH shards must remain tracked with accurate total_bytes!
            assert_eq!(cache.tracked_count(), 2);
            assert_eq!(cache.total_bytes(), 1200 * 1024);
            assert!(shards_dir.join(format!("{id1}.epfk")).exists());

            drop(lock_file);
            // Now touch id2 again -> eviction removes id1 cleanly
            cache.touch(id2, 600 * 1024);
            assert_eq!(cache.tracked_count(), 1);
            assert_eq!(cache.total_bytes(), 600 * 1024);
            assert!(!shards_dir.join(format!("{id1}.epfk")).exists());
        }

        // Propagate read_dir error when `shards` is a regular file
        let bad_root = dir.path().join("bad_cache");
        std::fs::create_dir_all(&bad_root).unwrap();
        std::fs::write(bad_root.join("shards"), b"not-a-dir").unwrap();
        assert!(LocalLruCache::open(&bad_root, 1024 * 1024).is_err());
    }

    #[tokio::test]
    async fn efn11_auth_token_protocol_version_and_frame_validation() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptUploadAckResp, ErrorMsg,
            HelloMsg, CONTROL_STREAM, FLAG_MAC,
        };
        let dir = tempdir().unwrap();

        // 1. Empty / whitespace-only tokens rejected in start_hub and HubClient::connect
        for bad_tok in ["", "   ", "\t\n"] {
            assert!(matches!(
                start_hub(
                    "127.0.0.1:0",
                    HubConfig {
                        store_root: dir.path().join("s"),
                        ckpt_root: dir.path().join("c"),
                        auth_token: bad_tok.into(),
                    }
                )
                .await,
                Err(HubError::AuthFailed(_))
            ));
            assert!(matches!(
                HubClient::connect("127.0.0.1:1", &"0".repeat(64), bad_tok).await,
                Err(HubError::AuthFailed(_))
            ));
        }

        // 2. protocol_version != 1 rejected by server
        let token = "efn11-tok";
        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: dir.path().join("ckpts"),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let mut s = raw_tls_connect(&hub.addr.to_string(), &hub.cert_blake3_hex).await;
        let key = crate::proto::derive_mac_key(token);
        write_frame(
            &mut s,
            &Frame {
                stream_id: CONTROL_STREAM,
                msg_type: MsgType::Hello,
                flags: FLAG_MAC,
                seq: 1,
                payload: encode_cbor(&HelloMsg {
                    protocol_version: 2,
                    client_id: "bad-ver".into(),
                    auth_digest_hex: test_auth_digest(token),
                })
                .unwrap(),
            },
            Some(&key),
        )
        .await
        .unwrap();
        let f = read_frame(&mut s, Some(&key)).await.unwrap();
        assert_eq!(f.msg_type, MsgType::Error);
        assert_eq!(decode_cbor::<ErrorMsg>(&f.payload).unwrap().code, 400);
        drop(s);
        hub.shutdown().await;

        // 3. Mock server returning mismatched stream_id -> read_expected rejects with UnexpectedFrame
        let (maddr1, mfp1, mjh1) = spawn_mock_hub(token, |mut s, key| async move {
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            write_frame(
                &mut s,
                &Frame {
                    stream_id: f.stream_id + 99, // wrong stream_id!
                    msg_type: MsgType::CkptUploadAck,
                    flags: FLAG_MAC,
                    seq: 2,
                    payload: encode_cbor(&CkptUploadAckResp {
                        already_committed: true,
                        resume_offset: 0,
                        credit_bytes: 1024,
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
        })
        .await;
        let fpath = dir.path().join("tiny.bin");
        std::fs::write(&fpath, b"hello").unwrap();
        let mut mc1 = HubClient::connect(&maddr1, &mfp1, token).await.unwrap();
        assert!(matches!(
            mc1.upload_file_resumable("r", "main", "steps/t.bin", &fpath, None)
                .await,
            Err(HubError::Proto(ProtoError::UnexpectedFrame { .. }))
        ));
        let _ = mjh1.await;

        // 4. Mock server returning resume_offset > total_size -> upload_file_resumable rejects
        let (maddr2, mfp2, mjh2) = spawn_mock_hub(token, |mut s, key| async move {
            let f = read_frame(&mut s, Some(&key)).await.unwrap();
            write_frame(
                &mut s,
                &Frame {
                    stream_id: f.stream_id,
                    msg_type: MsgType::CkptUploadAck,
                    flags: FLAG_MAC,
                    seq: 2,
                    payload: encode_cbor(&CkptUploadAckResp {
                        already_committed: false,
                        resume_offset: 9999, // > total_size 5!
                        credit_bytes: 1024,
                    })
                    .unwrap(),
                },
                Some(&key),
            )
            .await
            .unwrap();
        })
        .await;
        let mut mc2 = HubClient::connect(&maddr2, &mfp2, token).await.unwrap();
        assert!(matches!(
            mc2.upload_file_resumable("r", "main", "steps/t.bin", &fpath, None)
                .await,
            Err(HubError::Remote { code: 400, .. })
        ));
        let _ = mjh2.await;
    }

    #[tokio::test]
    async fn efn12_graceful_shutdown_drains_active_connections() {
        let dir = tempdir().unwrap();
        let token = "efn12-tok";
        let hub = start_hub_with_limits(
            "127.0.0.1:0",
            HubConfig {
                store_root: dir.path().join("store"),
                ckpt_root: dir.path().join("ckpts"),
                auth_token: token.into(),
            },
            HubLimits {
                shutdown_drain_timeout: std::time::Duration::from_secs(2),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // Keep 3 active clients open while calling hub.shutdown()
        let _c1 = HubClient::connect(&addr, &fp, token).await.unwrap();
        let _c2 = HubClient::connect(&addr, &fp, token).await.unwrap();
        let _c3 = HubClient::connect(&addr, &fp, token).await.unwrap();

        let t0 = std::time::Instant::now();
        hub.shutdown().await;
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(1),
            "watch shutdown signal should wake and drain active connections promptly"
        );
        // Listener must be closed after shutdown
        assert!(HubClient::connect(&addr, &fp, token).await.is_err());
    }

    #[tokio::test]
    async fn efn13_cbor_bytes_compact_encoding_and_seq_u48_guard() {
        use crate::proto::{
            decode_cbor, encode_cbor, read_frame, write_frame, CkptChunkMsg, CkptDownloadResp,
            ShardChunkResp, ViewGetResp, MAX_FRAME_SEQ,
        };

        // 16 KiB of 0xFF would take >32 KiB if serialized as CBOR integer array; as CBOR byte
        // string (major type 2) overhead is only a few dozen bytes.
        let blob = vec![0xFFu8; 16 * 1024];

        let enc_v = encode_cbor(&ViewGetResp {
            view_name: "v".into(),
            manifest_cbor: blob.clone(),
            shard_sizes: vec![],
        })
        .unwrap();
        assert!(enc_v.len() < blob.len() + 128, "ViewGetResp len={}", enc_v.len());
        assert_eq!(decode_cbor::<ViewGetResp>(&enc_v).unwrap().manifest_cbor, blob);

        let enc_s = encode_cbor(&ShardChunkResp {
            shard_id: "0123456789abcdef0123456789abcdef".into(),
            offset: 0,
            total_size: blob.len() as u64,
            data: blob.clone(),
        })
        .unwrap();
        assert!(enc_s.len() < blob.len() + 128, "ShardChunkResp len={}", enc_s.len());
        assert_eq!(decode_cbor::<ShardChunkResp>(&enc_s).unwrap().data, blob);

        let enc_c = encode_cbor(&CkptChunkMsg {
            offset: 0,
            data: blob.clone(),
        })
        .unwrap();
        assert!(enc_c.len() < blob.len() + 128, "CkptChunkMsg len={}", enc_c.len());
        assert_eq!(decode_cbor::<CkptChunkMsg>(&enc_c).unwrap().data, blob);

        let enc_d = encode_cbor(&CkptDownloadResp {
            exists: true,
            offset: 0,
            total_size: blob.len() as u64,
            blake3_hex: "0".repeat(64),
            data: blob.clone(),
        })
        .unwrap();
        assert!(enc_d.len() < blob.len() + 160, "CkptDownloadResp len={}", enc_d.len());
        assert_eq!(decode_cbor::<CkptDownloadResp>(&enc_d).unwrap().data, blob);

        // seq u48 boundary: MAX_FRAME_SEQ succeeds, (1 << 48) fails closed with SeqOverflow
        let mut ok_wire = Vec::new();
        write_frame(
            &mut ok_wire,
            &Frame {
                stream_id: 1,
                msg_type: MsgType::CkptChunk,
                flags: 0,
                seq: MAX_FRAME_SEQ,
                payload: b"ok".to_vec(),
            },
            None,
        )
        .await
        .unwrap();
        let decoded = read_frame(&mut std::io::Cursor::new(ok_wire), None)
            .await
            .unwrap();
        assert_eq!(decoded.seq, MAX_FRAME_SEQ);

        let mut bad_wire = Vec::new();
        let err = write_frame(
            &mut bad_wire,
            &Frame {
                stream_id: 1,
                msg_type: MsgType::CkptChunk,
                flags: 0,
                seq: 1u64 << 48,
                payload: b"overflow".to_vec(),
            },
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, ProtoError::SeqOverflow(s) if s == (1u64 << 48)));
    }

    #[tokio::test]
    async fn efn14_wave0e_auth_401_cache_pinning_sibling_tmp_and_immutable_manifests() {
        let dir = tempdir().unwrap();
        let hub_store = dir.path().join("hub_store");
        let hub_ckpt = dir.path().join("hub_ckpt");
        let _rep = seed_test_view(&hub_store, "v_pin");
        let token = "efn14-secret-token";

        let hub = start_hub(
            "127.0.0.1:0",
            HubConfig {
                store_root: hub_store.clone(),
                ckpt_root: hub_ckpt.clone(),
                auth_token: token.into(),
            },
        )
        .await
        .unwrap();
        let addr = hub.addr.to_string();
        let fp = hub.cert_blake3_hex.clone();

        // 1. Wrong token returns crisp Remote 401 / AuthFailed instead of raw MacInvalid!
        let err = match HubClient::connect(&addr, &fp, "wrong-token-14").await {
            Ok(_) => panic!("wrong token must not connect"),
            Err(e) => e,
        };
        assert!(
            matches!(err, HubError::Remote { code: 401, .. } | HubError::AuthFailed(_)),
            "wrong token must fail with 401/AuthFailed, got {err:?}"
        );

        // 2. LocalLruCache smaller than view size rejects sync cleanly (prevents self-eviction)
        let mut tiny_cache = LocalLruCache::open(dir.path().join("tiny_cache"), 64).unwrap();
        let mut client = HubClient::connect(&addr, &fp, token).await.unwrap();
        assert!(
            client.sync_view_to_cache("v_pin", &mut tiny_cache).await.is_err(),
            "view larger than cache max_bytes must fail closed instead of self-evicting"
        );

        // 3. LocalLruCache::open preserves fresh sibling-PID `.shard.<other_pid>.<seq>.tmp`
        let sib_root = dir.path().join("sib_cache");
        let sib_shards = sib_root.join("shards");
        std::fs::create_dir_all(&sib_shards).unwrap();
        let other_pid = std::process::id().wrapping_add(11111).max(2);
        let sib_tmp = sib_shards.join(format!(".abcd.shard.{other_pid}.1.tmp"));
        std::fs::write(&sib_tmp, b"in-flight").unwrap();
        let _sib_cache = LocalLruCache::open(&sib_root, 1024 * 1024).unwrap();
        assert!(sib_tmp.exists(), "fresh sibling PID temp file must not be deleted");

        // 4. Immutable `steps/manifests/<hash>.manifest.cbor` survives base step 0 re-save across push+pull!
        let prod_ckpt = dir.path().join("prod_ckpt");
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&prod_ckpt, "run14", "main")).unwrap();
        let w0: Vec<u8> = (0..128u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let w1: Vec<u8> = (0..128u32).flat_map(|i| ((i + 1) as f32).to_le_bytes()).collect();
        let w0_v2: Vec<u8> = (0..128u32).flat_map(|i| ((i + 99) as f32).to_le_bytes()).collect();

        ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![128],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(w0),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr.flush().unwrap();
        ckptr
            .save_async(
                1,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![128],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(w1.clone()),
                }],
                None,
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        ckptr.flush().unwrap();
        // Overwrite base step 0 with new weights; delta step 1 stays pinned to the immutable original base!
        ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![128],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(w0_v2),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr.flush().unwrap();
        drop(ckptr);

        client
            .push_checkpoint_step(&prod_ckpt, "run14", "main", 1)
            .await
            .unwrap();
        let pull_dir = dir.path().join("pull14");
        client
            .pull_checkpoint_step(&pull_dir, "run14", "main", 1)
            .await
            .unwrap();
        let restored = restore_checkpoint(&pull_dir, "run14", "main", 1).unwrap();
        assert_eq!(restored.tensors[0].bytes, w1);

        drop(client);
        hub.shutdown().await;
    }
}
