//! EpochFork Net v2: full-duplex EFN2 multiplexed framing, wire-level CAS deduplication
//! & WAL delta synchronization, multi-tenant RBAC + reloadable TLS cert store, and
//! pluggable frame transport abstraction.

pub mod cas_wire;
pub mod mux_v2;
pub mod security;
pub mod transport;

pub use cas_wire::{
    compute_missing_hashes, decode_cbor, encode_cbor, encode_presence_bitmap, is_hash_present,
    CasHasBatchReq, CasHasBatchResp, CasPutChunkAck, CasPutChunkReq, CasWireBackend,
    CasWireConfig, CasWireEngine, CasWireError, CasWireStats, InMemoryCasBackend, WalDeltaSyncReq,
    WalDeltaSyncResp,
};
pub use mux_v2::{
    decode_frame, decode_frame_exact, derive_v2_mac_key, encode_frame, FullDuplexDemuxer,
    MuxV2Config, MuxV2Error, MuxV2Frame, MuxV2MsgType, CONTROL_STREAM_V2, EFN2_HEADER_LEN,
    EFN2_MAC_LEN, EFN2_MAGIC, FLAG_V2_EOS, FLAG_V2_MAC, FLAG_V2_PRIORITY, MAX_FRAME_PAYLOAD,
};
pub use security::{
    encode_pem, hash_rbac_token, CertBundleConfig, CertStoreSnapshot, Permission, RbacConfig,
    RbacPolicyEngine, ReloadableCertStore, Role, SecurityError, TenantPrincipal,
};
pub use transport::{
    FrameTransport, FramedStreamTransport, InMemoryDuplexTransport, QuicTransportConfig,
    TransportKind,
};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{
        clear_failpoint, register_failpoint, snapshot_events, FailpointAction,
    };
    use std::collections::VecDeque;
    use std::io::{self, Read, Write};
    use std::sync::{OnceLock, RwLock};
    use std::thread;

    /// Coordinates tests that arm global `"net_v2.mux.dispatch"` failpoints so parallel
    /// `cargo test` execution remains 100% deterministic.
    fn failpoint_lock() -> &'static RwLock<()> {
        static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
        LOCK.get_or_init(|| RwLock::new(()))
    }

    struct FailpointGuard(&'static str);

    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    fn make_self_signed_bundle(
        san: &str,
        ca_fps: Vec<[u8; 32]>,
    ) -> (CertBundleConfig, [u8; 32]) {
        let ck = rcgen::generate_simple_self_signed(vec![san.to_string()]).unwrap();
        let cert_der = ck.cert.der().to_vec();
        let key_der = ck.key_pair.serialize_der();
        let fp = *blake3::hash(&cert_der).as_bytes();
        let bundle = CertBundleConfig {
            cert_pem: encode_pem("CERTIFICATE", &cert_der),
            key_pem: encode_pem("PRIVATE KEY", &key_der),
            client_ca_fingerprints: ca_fps,
        };
        (bundle, fp)
    }

    #[test]
    fn efn2_frame_roundtrip_and_tamper_fail_closed() {
        let mac_key = derive_v2_mac_key("super-secret-v2-key");
        let wrong_key = derive_v2_mac_key("different-key");
        let frame = MuxV2Frame::new(7, MuxV2MsgType::CasPutChunk, 42, b"tensor-chunk-01".to_vec())
            .with_flags(FLAG_V2_EOS);

        // 1. Signed round-trip
        let wire = encode_frame(&frame, Some(&mac_key)).unwrap();
        assert_eq!(&wire[0..4], &EFN2_MAGIC);
        let decoded = decode_frame_exact(&wire, Some(&mac_key)).unwrap();
        assert_eq!(decoded.stream_id, 7);
        assert_eq!(decoded.msg_type, MuxV2MsgType::CasPutChunk);
        assert_eq!(decoded.seq, 42);
        assert_eq!(decoded.payload, b"tensor-chunk-01");
        assert!(decoded.is_eos());
        assert_ne!(decoded.flags & FLAG_V2_MAC, 0);

        // 2. Unsigned round-trip
        let wire_unsigned = encode_frame(&frame, None).unwrap();
        let decoded_unsigned = decode_frame_exact(&wire_unsigned, None).unwrap();
        assert_eq!(decoded_unsigned.payload, frame.payload);
        assert_eq!(decoded_unsigned.flags & FLAG_V2_MAC, 0);

        // 3. Payload byte flip -> CRC mismatch
        let mut crc_tampered = wire.clone();
        crc_tampered[EFN2_HEADER_LEN] ^= 0x55;
        assert!(matches!(
            decode_frame_exact(&crc_tampered, Some(&mac_key)),
            Err(MuxV2Error::CrcMismatch { .. })
        ));

        // 4. MAC tag byte flip -> MAC invalid
        let mut mac_tampered = wire.clone();
        let last = mac_tampered.len() - 1;
        mac_tampered[last] ^= 0x01;
        assert_eq!(
            decode_frame_exact(&mac_tampered, Some(&mac_key)),
            Err(MuxV2Error::MacInvalid)
        );

        // 5. Header seq tamper (CRC unchanged because CRC covers payload) -> MAC invalid
        let mut hdr_tampered = wire.clone();
        hdr_tampered[20] ^= 0x01;
        assert_eq!(
            decode_frame_exact(&hdr_tampered, Some(&mac_key)),
            Err(MuxV2Error::MacInvalid)
        );

        // 6. Wrong key -> MAC invalid
        assert_eq!(
            decode_frame_exact(&wire, Some(&wrong_key)),
            Err(MuxV2Error::MacInvalid)
        );

        // 7. Missing MAC when key required, or unexpected MAC when key is None -> fail closed
        assert_eq!(
            decode_frame_exact(&wire_unsigned, Some(&mac_key)),
            Err(MuxV2Error::MacInvalid)
        );
        assert_eq!(
            decode_frame_exact(&wire, None),
            Err(MuxV2Error::MacInvalid)
        );

        // 8. Bad magic, trailing bytes, and oversized payload
        let mut bad_magic = wire.clone();
        bad_magic[3] = b'1';
        assert!(matches!(
            decode_frame_exact(&bad_magic, Some(&mac_key)),
            Err(MuxV2Error::BadMagic(_))
        ));

        let mut trailing = wire.clone();
        trailing.push(0xAA);
        assert!(matches!(
            decode_frame_exact(&trailing, Some(&mac_key)),
            Err(MuxV2Error::TrailingBytes { .. })
        ));

        let huge = MuxV2Frame::new(
            1,
            MuxV2MsgType::CasPutChunk,
            1,
            vec![0u8; MAX_FRAME_PAYLOAD + 1],
        );
        assert!(matches!(
            encode_frame(&huge, Some(&mac_key)),
            Err(MuxV2Error::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn full_duplex_out_of_order_four_streams_over_in_memory_transport() {
        let _lock = failpoint_lock().read().unwrap_or_else(|e| e.into_inner());
        let mac_key = derive_v2_mac_key("duplex-test-token");
        let (client_tx, server_tx) = InMemoryDuplexTransport::pair_with_mac(16, mac_key);
        assert_eq!(client_tx.transport_kind(), TransportKind::InMemoryDuplex);
        assert_eq!(server_tx.capacity(), 16);

        // Spawn server thread receiving out-of-order frames across 4 streams and echoing replies.
        let server_handle = thread::spawn(move || {
            let cfg = MuxV2Config {
                max_active_streams: 8,
                max_queue_per_stream: 16,
                initial_stream_credit_bytes: 1024,
                ..MuxV2Config::default()
            };
            let mut demux = FullDuplexDemuxer::new(cfg).unwrap();

            while let Some(frame) = server_tx.recv_frame().unwrap() {
                if frame.msg_type == MuxV2MsgType::StreamReset {
                    demux.dispatch(frame).unwrap();
                    continue;
                }
                let sid = frame.stream_id;
                let seq = frame.seq;
                demux.dispatch(frame).unwrap();

                if let Some(queued) = demux.pop_stream_frame(sid) {
                    let mut reply_payload = b"ack:".to_vec();
                    reply_payload.extend_from_slice(&queued.payload);
                    let reply =
                        MuxV2Frame::new(sid, MuxV2MsgType::CasPutAck, seq, reply_payload);
                    server_tx.send_frame(reply).unwrap();
                }
            }
            assert!(demux.is_stream_reset(4));
            demux.dispatched_frames()
        });

        // Interleave frames out-of-order across streams 1, 2, 3, 4 (3 frames each = 12 data frames).
        let stream_order = [4u32, 1, 3, 2, 2, 4, 1, 3, 3, 2, 4, 1];
        for (idx, &sid) in stream_order.iter().enumerate() {
            let payload = format!("s{sid}-msg-{idx}").into_bytes();
            let frame = MuxV2Frame::new(sid, MuxV2MsgType::CasPutChunk, idx as u64, payload);
            client_tx.send_frame(frame).unwrap();
        }

        // Send a StreamReset for stream 4 after its messages are sent.
        client_tx
            .send_frame(MuxV2Frame::stream_reset(4, 999, "cancel-stream-4"))
            .unwrap();

        // Collect all 12 replies and route them through client-side demuxer.
        let mut client_demux = FullDuplexDemuxer::new(MuxV2Config::default()).unwrap();
        for _ in 0..12 {
            let reply = client_tx.recv_frame().unwrap().expect("expected reply");
            client_demux.dispatch(reply).unwrap();
        }
        assert_eq!(client_demux.active_stream_ids(), vec![1, 2, 3, 4]);
        for sid in 1u32..=4 {
            assert_eq!(client_demux.queued_len(sid), 3);
            let mut got = Vec::new();
            while let Some(f) = client_demux.pop_stream_frame(sid) {
                got.push(String::from_utf8(f.payload).unwrap());
            }
            assert_eq!(got.len(), 3);
            assert!(got.iter().all(|s| s.starts_with(&format!("ack:s{sid}-"))));
        }

        // Close client so server loop terminates cleanly.
        client_tx.close();
        let server_dispatched = server_handle.join().unwrap();
        assert_eq!(server_dispatched, 12);

        // Verify per-stream credit exhaustion, FlowCredit replenishment, and StreamReset rejection.
        let tight_cfg = MuxV2Config {
            initial_stream_credit_bytes: 16,
            ..MuxV2Config::default()
        };
        let mut flow_demux = FullDuplexDemuxer::new(tight_cfg).unwrap();
        flow_demux
            .dispatch(MuxV2Frame::new(10, MuxV2MsgType::CasPutChunk, 1, vec![1u8; 16]))
            .unwrap();
        assert_eq!(flow_demux.available_credit(10), 0);

        let err = flow_demux
            .dispatch(MuxV2Frame::new(10, MuxV2MsgType::CasPutChunk, 2, vec![2u8; 8]))
            .unwrap_err();
        assert!(matches!(err, MuxV2Error::FlowControlExceeded { stream_id: 10, .. }));

        // Replenish via FlowCredit wire frame.
        flow_demux
            .dispatch(MuxV2Frame::flow_credit(10, 3, 32))
            .unwrap();
        assert_eq!(flow_demux.available_credit(10), 32);
        flow_demux
            .dispatch(MuxV2Frame::new(10, MuxV2MsgType::CasPutChunk, 4, vec![2u8; 8]))
            .unwrap();
        assert_eq!(flow_demux.queued_len(10), 2);

        // StreamReset drops queued frames and rejects subsequent data frames.
        flow_demux
            .dispatch(MuxV2Frame::stream_reset(10, 5, "abort"))
            .unwrap();
        assert_eq!(flow_demux.queued_len(10), 0);
        assert_eq!(flow_demux.dropped_on_reset(), 2);
        assert_eq!(
            flow_demux.dispatch(MuxV2Frame::new(10, MuxV2MsgType::CasPutChunk, 6, vec![3u8; 4])),
            Err(MuxV2Error::StreamReset(10))
        );
    }

    #[test]
    fn cas_wire_bitmap_dedup_chunked_upload_and_wal_delta_sync() {
        let mut engine = CasWireEngine::in_memory(CasWireConfig::default()).unwrap();

        // Seed 3 blobs directly into backend.
        let blobs: Vec<Vec<u8>> = (0..6)
            .map(|i| format!("epochfork-cas-blob-payload-{i}-data").into_bytes())
            .collect();
        let hashes: Vec<[u8; 32]> = blobs
            .iter()
            .map(|b| *blake3::hash(b).as_bytes())
            .collect();
        for i in [0usize, 2, 4] {
            engine.backend().put_blob(hashes[i], blobs[i].clone()).unwrap();
        }

        // 1. Wire CAS has-batch bitmap probe + CBOR codec round-trip
        let req = CasHasBatchReq {
            hashes: hashes.clone(),
        };
        let req_bytes = encode_cbor(&req).unwrap();
        let req_decoded: CasHasBatchReq = decode_cbor(&req_bytes).unwrap();
        assert_eq!(req, req_decoded);

        let resp = engine.handle_has_batch(&req_decoded).unwrap();
        assert_eq!(resp.present_bitmap.len(), 1);
        assert!(is_hash_present(&resp.present_bitmap, 0));
        assert!(!is_hash_present(&resp.present_bitmap, 1));
        assert!(is_hash_present(&resp.present_bitmap, 2));
        assert!(!is_hash_present(&resp.present_bitmap, 3));
        assert!(is_hash_present(&resp.present_bitmap, 4));
        assert!(!is_hash_present(&resp.present_bitmap, 5));

        let missing = compute_missing_hashes(&hashes, &resp.present_bitmap).unwrap();
        assert_eq!(missing, vec![hashes[1], hashes[3], hashes[5]]);
        assert!(matches!(
            compute_missing_hashes(&hashes, &[]),
            Err(CasWireError::TruncatedBitmap { .. })
        ));

        // 2. Multi-chunk upload of missing blob[1]
        let payload = &blobs[1];
        let total = payload.len() as u64;
        let split1 = 10usize;
        let split2 = 22usize;

        let ack1 = engine
            .handle_put_chunk(CasPutChunkReq {
                hash: hashes[1],
                offset: 0,
                total_size: total,
                data: payload[..split1].to_vec(),
            })
            .unwrap();
        assert!(!ack1.complete);
        assert_eq!(ack1.accepted_bytes, split1 as u64);
        assert_eq!(engine.inflight_upload_count(), 1);

        let ack2 = engine
            .handle_put_chunk(CasPutChunkReq {
                hash: hashes[1],
                offset: split1 as u64,
                total_size: total,
                data: payload[split1..split2].to_vec(),
            })
            .unwrap();
        assert!(!ack2.complete);
        assert_eq!(ack2.accepted_bytes, split2 as u64);

        let ack3 = engine
            .handle_put_chunk(CasPutChunkReq {
                hash: hashes[1],
                offset: split2 as u64,
                total_size: total,
                data: payload[split2..].to_vec(),
            })
            .unwrap();
        assert!(ack3.complete);
        assert!(!ack3.deduplicated);
        assert_eq!(engine.inflight_upload_count(), 0);
        assert_eq!(engine.backend().get_blob(&hashes[1]).as_deref(), Some(payload.as_slice()));

        // Re-uploading already present hash short-circuits as deduplicated.
        let dedup_ack = engine
            .handle_put_chunk(CasPutChunkReq {
                hash: hashes[1],
                offset: 0,
                total_size: total,
                data: payload.clone(),
            })
            .unwrap();
        assert!(dedup_ack.complete);
        assert!(dedup_ack.deduplicated);

        // Corrupted payload under hashes[3] fails closed with HashMismatch.
        let mut corrupt = blobs[3].clone();
        corrupt[0] ^= 0xFF;
        assert!(matches!(
            engine.handle_put_chunk(CasPutChunkReq {
                hash: hashes[3],
                offset: 0,
                total_size: corrupt.len() as u64,
                data: corrupt,
            }),
            Err(CasWireError::HashMismatch { .. })
        ));
        assert!(!engine.backend().has_blob(&hashes[3]));

        // 3. Incremental WAL delta sync across two appends + tamper rejection
        let part1 = b"EPWAL-record-001|step=100\n";
        let part2 = b"EPWAL-record-002|step=200\n";
        engine.backend().append_wal("run_alpha", "main", part1).unwrap();

        let empty_hash = *blake3::hash(b"").as_bytes();
        let sync1 = engine
            .handle_wal_delta_sync(&WalDeltaSyncReq {
                run_id: "run_alpha".to_string(),
                branch: "main".to_string(),
                from_byte_offset: 0,
                expected_prefix_hash: empty_hash,
            })
            .unwrap();
        assert_eq!(sync1.appended_bytes, part1);
        assert_eq!(sync1.new_offset, part1.len() as u64);
        assert_eq!(sync1.head_hash, *blake3::hash(part1).as_bytes());

        // Append second WAL record and sync incrementally using verified head_hash.
        engine.backend().append_wal("run_alpha", "main", part2).unwrap();
        let sync2 = engine
            .handle_wal_delta_sync(&WalDeltaSyncReq {
                run_id: "run_alpha".to_string(),
                branch: "main".to_string(),
                from_byte_offset: sync1.new_offset,
                expected_prefix_hash: sync1.head_hash,
            })
            .unwrap();
        assert_eq!(sync2.appended_bytes, part2);
        let mut full = Vec::new();
        full.extend_from_slice(part1);
        full.extend_from_slice(part2);
        assert_eq!(sync2.new_offset, full.len() as u64);
        assert_eq!(sync2.head_hash, *blake3::hash(&full).as_bytes());

        // Diverged prefix hash fails closed.
        let mut bad_prefix = sync1.head_hash;
        bad_prefix[0] ^= 0x01;
        assert_eq!(
            engine.handle_wal_delta_sync(&WalDeltaSyncReq {
                run_id: "run_alpha".to_string(),
                branch: "main".to_string(),
                from_byte_offset: sync1.new_offset,
                expected_prefix_hash: bad_prefix,
            }),
            Err(CasWireError::WalPrefixMismatch {
                offset: sync1.new_offset
            })
        );

        // Path traversal rejected.
        assert!(matches!(
            engine.handle_wal_delta_sync(&WalDeltaSyncReq {
                run_id: "../escape".to_string(),
                branch: "main".to_string(),
                from_byte_offset: 0,
                expected_prefix_hash: empty_hash,
            }),
            Err(CasWireError::InvalidIdentifier(_))
        ));
    }

    #[test]
    fn rbac_multi_tenant_allow_deny_scoping_and_audit() {
        let engine = RbacPolicyEngine::new(RbacConfig::default()).unwrap();

        let admin_a = TenantPrincipal {
            tenant_id: "tenant_a".to_string(),
            subject: "alice-admin".to_string(),
            role: Role::Admin,
            allowed_runs: vec![],
            allowed_views: vec![],
        };
        let trainer_a = TenantPrincipal {
            tenant_id: "tenant_a".to_string(),
            subject: "bob-trainer".to_string(),
            role: Role::Trainer,
            allowed_runs: vec!["run_01".to_string()],
            allowed_views: vec!["view_web".to_string()],
        };
        let reader_a = TenantPrincipal {
            tenant_id: "tenant_a".to_string(),
            subject: "carol-reader".to_string(),
            role: Role::Reader,
            allowed_runs: vec!["run_01".to_string()],
            allowed_views: vec!["view_web".to_string()],
        };
        let auditor_a = TenantPrincipal {
            tenant_id: "tenant_a".to_string(),
            subject: "dave-auditor".to_string(),
            role: Role::Auditor,
            allowed_runs: vec![],
            allowed_views: vec![],
        };

        let tok_admin = "tok-admin-a-001";
        let tok_trainer = "tok-trainer-a-002";
        let tok_reader = "tok-reader-a-003";
        let tok_auditor = "tok-auditor-a-004";

        let _d_admin = engine.register_token(tok_admin, admin_a).unwrap();
        let d_trainer = engine.register_token(tok_trainer, trainer_a).unwrap();
        let _d_reader = engine.register_token(tok_reader, reader_a).unwrap();
        let _d_auditor = engine.register_token(tok_auditor, auditor_a).unwrap();
        assert_eq!(engine.token_count(), 4);

        // Admin: full access inside tenant_a, denied in tenant_b.
        assert!(engine
            .authenticate_and_authorize(tok_admin, "tenant_a", Permission::WriteView, Some("any_view"))
            .is_ok());
        assert!(matches!(
            engine.authenticate_and_authorize(tok_admin, "tenant_b", Permission::ReadView, Some("any_view")),
            Err(SecurityError::AccessDenied { .. })
        ));

        // Trainer: scoped allow on run_01 & view_web, denied WriteView and unscoped runs.
        assert!(engine
            .authenticate_and_authorize(tok_trainer, "tenant_a", Permission::ReadView, Some("view_web"))
            .is_ok());
        assert!(engine
            .authenticate_and_authorize(tok_trainer, "tenant_a", Permission::WriteCkpt, Some("run_01"))
            .is_ok());
        assert!(engine
            .authenticate_and_authorize(tok_trainer, "tenant_a", Permission::ManageBranches, Some("run_01"))
            .is_ok());
        assert!(matches!(
            engine.authenticate_and_authorize(tok_trainer, "tenant_a", Permission::WriteView, Some("view_web")),
            Err(SecurityError::AccessDenied { .. })
        ));
        assert!(matches!(
            engine.authenticate_and_authorize(tok_trainer, "tenant_a", Permission::WriteCkpt, Some("run_02")),
            Err(SecurityError::AccessDenied { .. })
        ));
        assert!(matches!(
            engine.authenticate_and_authorize(tok_trainer, "tenant_a", Permission::ReadView, None),
            Err(SecurityError::AccessDenied { .. })
        ));

        // Reader: read-only on allowed resources.
        assert!(engine
            .authenticate_and_authorize(tok_reader, "tenant_a", Permission::ReadCkpt, Some("run_01"))
            .is_ok());
        assert!(matches!(
            engine.authenticate_and_authorize(tok_reader, "tenant_a", Permission::WriteCkpt, Some("run_01")),
            Err(SecurityError::AccessDenied { .. })
        ));

        // Auditor: telemetry only.
        assert!(engine
            .authenticate_and_authorize(tok_auditor, "tenant_a", Permission::ReadTelemetry, None)
            .is_ok());
        assert!(matches!(
            engine.authenticate_and_authorize(tok_auditor, "tenant_a", Permission::ReadCkpt, Some("run_01")),
            Err(SecurityError::AccessDenied { .. })
        ));

        // Unknown token & revoked token rejected.
        assert_eq!(engine.authenticate("wrong-token"), Err(SecurityError::Unauthenticated));
        assert!(engine.revoke_token_digest(&d_trainer));
        assert_eq!(engine.authenticate(tok_trainer), Err(SecurityError::Unauthenticated));

        // Verify audit events were recorded into global diagnostic ring.
        let events = snapshot_events();
        assert!(
            events
                .iter()
                .any(|e| e.subsystem == "net_v2.security" && e.op == "rbac_decision"),
            "expected RBAC audit events in diagnostic ring"
        );
    }

    #[test]
    fn reloadable_cert_store_generation_bump_and_invalid_rollback() {
        let ca1 = *blake3::hash(b"client-ca-v1").as_bytes();
        let ca2 = *blake3::hash(b"client-ca-v2").as_bytes();
        let (bundle1, fp1) = make_self_signed_bundle("hub-v1.local", vec![ca1]);
        let (bundle2, fp2) = make_self_signed_bundle("hub-v2.local", vec![ca2]);

        let store = ReloadableCertStore::new(bundle1.clone()).unwrap();
        assert_eq!(store.generation(), 1);
        assert_eq!(store.server_cert_fingerprint(), fp1);
        assert!(store.is_trusted_client_ca_fingerprint(&ca1));
        assert!(!store.is_trusted_client_ca_fingerprint(&ca2));
        let _cfg1 = store.server_config();

        // Valid hot-reload bumps generation and swaps cert + CA bundle atomically.
        let gen2 = store.reload(bundle2.clone()).unwrap();
        assert_eq!(gen2, 2);
        assert_eq!(store.generation(), 2);
        assert_eq!(store.server_cert_fingerprint(), fp2);
        assert!(!store.is_trusted_client_ca_fingerprint(&ca1));
        assert!(store.is_trusted_client_ca_fingerprint(&ca2));

        // Invalid PEM fails closed and rolls back cleanly (generation stays 2).
        let bad_pem = CertBundleConfig {
            cert_pem: "-----BEGIN CERTIFICATE-----\nNOT_VALID_BASE64!!!\n-----END CERTIFICATE-----\n"
                .to_string(),
            key_pem: bundle2.key_pem.clone(),
            client_ca_fingerprints: vec![ca1],
        };
        assert!(store.reload(bad_pem).is_err());
        assert_eq!(store.generation(), 2);
        assert_eq!(store.server_cert_fingerprint(), fp2);
        assert!(store.is_trusted_client_ca_fingerprint(&ca2));
        assert!(!store.is_trusted_client_ca_fingerprint(&ca1));

        // Mismatched cert/key pair fails rustls validation and preserves generation 2.
        let mismatched = CertBundleConfig {
            cert_pem: bundle1.cert_pem,
            key_pem: bundle2.key_pem,
            client_ca_fingerprints: vec![ca1],
        };
        assert!(matches!(
            store.reload(mismatched),
            Err(SecurityError::TlsConfig(_))
        ));
        assert_eq!(store.generation(), 2);
        assert_eq!(store.server_cert_fingerprint(), fp2);
        let snap = store.snapshot();
        assert_eq!(snap.generation, 2);
        assert_eq!(snap.client_ca_fingerprints, vec![ca2]);
    }

    #[test]
    fn failpoint_injection_on_net_v2_mux_dispatch() {
        let _lock = failpoint_lock().write().unwrap_or_else(|e| e.into_inner());
        let _guard = FailpointGuard("net_v2.mux.dispatch");

        let mut demux = FullDuplexDemuxer::new(MuxV2Config::default()).unwrap();
        register_failpoint(
            "net_v2.mux.dispatch",
            FailpointAction::Error("injected_mux_dispatch_error".to_string()),
        );

        let err = demux
            .dispatch(MuxV2Frame::new(1, MuxV2MsgType::Ping, 1, b"ping".to_vec()))
            .unwrap_err();
        match err {
            MuxV2Error::Failpoint(msg) => {
                assert!(msg.contains("injected_mux_dispatch_error"), "got: {msg}");
            }
            other => panic!("expected Failpoint error, got {other:?}"),
        }

        clear_failpoint("net_v2.mux.dispatch");
        demux
            .dispatch(MuxV2Frame::new(1, MuxV2MsgType::Ping, 2, b"ping".to_vec()))
            .unwrap();
        assert_eq!(demux.queued_len(1), 1);
    }

    #[test]
    fn config_validation_and_framed_stream_transport_roundtrip() {
        assert!(MuxV2Config::default().validate().is_ok());
        let mut bad_mux = MuxV2Config::default();
        bad_mux.max_active_streams = 0;
        assert!(bad_mux.validate().is_err());

        assert!(CasWireConfig::default().validate().is_ok());
        let mut bad_cas = CasWireConfig::default();
        bad_cas.max_chunk_bytes = 0;
        assert!(bad_cas.validate().is_err());

        assert!(RbacConfig::default().validate().is_ok());
        let bad_rbac = RbacConfig {
            default_deny: false,
            ..RbacConfig::default()
        };
        assert!(bad_rbac.validate().is_err());

        assert!(QuicTransportConfig::default().validate().is_ok());
        let bad_quic = QuicTransportConfig {
            alpn: String::new(),
            ..QuicTransportConfig::default()
        };
        assert!(bad_quic.validate().is_err());

        // Exercise FramedStreamTransport over split in-memory byte FIFO handles (zero OS sockets).
        #[derive(Clone)]
        struct MemByteStream(std::sync::Arc<std::sync::Mutex<VecDeque<u8>>>);
        impl Read for MemByteStream {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let mut q = self.0.lock().unwrap_or_else(|e| e.into_inner());
                let mut n = 0;
                while n < buf.len() {
                    let Some(b) = q.pop_front() else {
                        break;
                    };
                    buf[n] = b;
                    n += 1;
                }
                Ok(n)
            }
        }
        impl Write for MemByteStream {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let mut q = self.0.lock().unwrap_or_else(|e| e.into_inner());
                q.extend(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let key = derive_v2_mac_key("stream-transport-key");
        let pipe = MemByteStream(std::sync::Arc::new(std::sync::Mutex::new(VecDeque::new())));
        let transport = FramedStreamTransport::new(
            pipe.clone(),
            pipe,
            TransportKind::Tls13Tcp,
            Some(key),
        );
        assert_eq!(transport.transport_kind(), TransportKind::Tls13Tcp);

        let f1 = MuxV2Frame::new(3, MuxV2MsgType::WalDeltaReq, 10, b"wal-req".to_vec());
        transport.send_frame(f1.clone()).unwrap();
        let got = transport.recv_frame().unwrap().unwrap();
        assert_eq!(got.stream_id, f1.stream_id);
        assert_eq!(got.msg_type, f1.msg_type);
        assert_eq!(got.seq, f1.seq);
        assert_eq!(got.payload, f1.payload);
        assert_eq!(transport.recv_frame().unwrap(), None);
    }
}
