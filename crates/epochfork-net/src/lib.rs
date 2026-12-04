pub mod hub;
pub mod mux;
pub mod proto;
pub mod tls;

pub use hub::{start_hub, HubClient, HubConfig, HubError, RunningHub, UploadSummary};
pub use mux::{CreditWindow, LocalLruCache};
pub use proto::{Frame, MsgType, ProtoError};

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
}
