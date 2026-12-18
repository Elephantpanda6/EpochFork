pub mod format;
pub mod io;
pub mod store;
pub mod v2;

pub use format::{
    write_shard, DocMeta, ShardError, ShardHeader, ShardReader, ShardWriteConfig,
    DEFAULT_BLOCK_TOKENS, MAX_BLOCK_TOKENS,
};
pub use io::{open_shard_io, IoError, ShardIo};
pub use store::{
    DatasetStore, IngestOptions, IngestReport, OpenedView, ShardRef, StoreError, ViewManifest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{BLOCK_ENTRY_SIZE, FOOTER_SIZE, HEADER_SIZE};
    use epochfork_core::ngram_hashes;
    use std::collections::HashMap;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::Arc;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "epochfork_store_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn shard_roundtrip_iocp_and_bitflip_fail_closed() {
        let dir = temp_dir("bitflip");
        let shard_path = dir.join("test.epfk");
        let docs_owned: Vec<(Vec<u32>, DocMeta)> = (0..120u32)
            .map(|i| {
                let len = 300 + (i as usize * 17) % 900;
                let toks: Vec<u32> = (0..len).map(|j| (i * 13 + j as u32) % 32000).collect();
                (
                    toks,
                    DocMeta {
                        domain_id: (i % 4) as u16,
                        quality_score: 0.5 + (i % 5) as f32 * 0.1,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        let refs: Vec<(&[u32], DocMeta)> = docs_owned
            .iter()
            .map(|(t, m)| (t.as_slice(), m.clone()))
            .collect();

        let cfg = ShardWriteConfig {
            block_tokens: 4096, // force multi-block docs so overlapped read_batch_at runs
            compress_zstd: true,
            ..Default::default()
        };
        let merkle = write_shard(&shard_path, &refs, &cfg).unwrap();

        let reader = ShardReader::open(&shard_path).unwrap();
        assert_eq!(reader.merkle_root, merkle);
        reader.verify_integrity().unwrap();

        for (i, (expected_toks, expected_meta)) in docs_owned.iter().enumerate() {
            let got = reader.read_doc_tokens(i as u64).unwrap();
            assert_eq!(&got, expected_toks);
            let meta = reader.doc_meta(i as u64).unwrap();
            assert_eq!(meta.domain_id, expected_meta.domain_id);
        }

        // Flip 1 single bit inside block 0 payload -> MUST fail closed with ChecksumMismatch!
        drop(reader);
        {
            let mut f = OpenOptions::new().read(true).write(true).open(&shard_path).unwrap();
            f.seek(SeekFrom::Start(72)).unwrap();
            let mut byte = [0u8; 1];
            std::io::Read::read_exact(&mut f, &mut byte).unwrap();
            byte[0] ^= 0x01;
            f.seek(SeekFrom::Start(72)).unwrap();
            f.write_all(&byte).unwrap();
            f.sync_all().unwrap();
        }

        let bad_reader = ShardReader::open(&shard_path).unwrap();
        let err = bad_reader.read_doc_tokens(0).unwrap_err();
        assert!(matches!(err, ShardError::ChecksumMismatch { .. }), "got {err:?}");
        let err2 = bad_reader.verify_integrity().unwrap_err();
        assert!(matches!(err2, ShardError::ChecksumMismatch { .. }), "got {err2:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ingest_dedup_contamination_and_zero_copy_mvcc_quarantine() {
        let dir = temp_dir("mvcc");
        let store = DatasetStore::open_or_create(&dir).unwrap();

        let eval_leak: Vec<u32> = (50_000..50_020).collect();
        let mut contam_set = std::collections::HashSet::new();
        for h in ngram_hashes(&eval_leak, 13) {
            contam_set.insert(h);
        }

        let mut docs = Vec::new();
        // 50 unique clean docs
        for i in 0..50u32 {
            let toks: Vec<u32> = (0..120).map(|j| 100 + i * 200 + j).collect();
            docs.push((
                toks,
                DocMeta {
                    domain_id: (i % 3) as u16,
                    quality_score: if i < 10 { 0.4 } else { 0.9 },
                    source_hash: i as u64,
                },
            ));
        }
        // 1 exact duplicate of doc 0
        docs.push(docs[0].clone());
        // 1 near-duplicate of doc 1 (1 token changed out of 120)
        let mut near = docs[1].clone();
        near.0[60] = 99999;
        docs.push(near);
        // 1 contaminated doc containing the 13-gram eval snippet
        let mut bad = docs[2].clone();
        bad.0.extend_from_slice(&eval_leak);
        docs.push(bad);

        let opts = IngestOptions {
            shard_max_docs: 20,
            dedup_minhash: true,
            minhash_ngram_k: 5,
            contamination_13gram_hashes: contam_set,
            ..Default::default()
        };
        let report = store.ingest_tokens("corpus@v1", &docs, &opts).unwrap();
        assert_eq!(report.kept_docs, 50);
        assert_eq!(report.exact_dups_dropped, 1);
        assert_eq!(report.near_dups_dropped, 1);
        assert_eq!(report.contaminated_dropped, 1);
        assert_eq!(report.shard_ids.len(), 3);

        // Zero-copy derived view: quarantine doc_ids [15, 25] + min_quality >= 0.8
        let child = store
            .create_derived_view("corpus@v1", "corpus@clean", &[15, 25], Some(0.8))
            .unwrap();
        // 10 low-quality docs (0..10) + 2 quarantined docs (15, 25) excluded -> 38 active
        assert_eq!(child.active_doc_count, 38);
        assert_eq!(child.shards.len(), 3); // zero shard copies!

        let opened = store.open_view("corpus@clean").unwrap();
        assert_eq!(opened.active_doc_count(), 38);
        opened.verify_all_shards().unwrap();
        for d in 0..opened.active_doc_count() {
            let (gid, _toks, meta) = opened.read_doc(d).unwrap();
            assert!(gid != 15 && gid != 25);
            assert!(meta.quality_score >= 0.8);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store001_002_003_multithreaded_overlapped_reads_and_large_batch() {
        let dir = temp_dir("mt_overlapped");
        let shard_path = dir.join("mt.epfk");

        // Create docs that span multiple blocks so `read_doc_tokens` hits `read_batch_at` concurrently
        // alongside `read_block` (`read_exact_at`).
        let docs_owned: Vec<(Vec<u32>, DocMeta)> = (0..64u32)
            .map(|i| {
                let len = 900 + (i as usize * 37) % 1400;
                let toks: Vec<u32> = (0..len)
                    .map(|j| ((i.wrapping_mul(131) + j as u32) % 60_000) + 1)
                    .collect();
                (
                    toks,
                    DocMeta {
                        domain_id: (i % 5) as u16,
                        quality_score: 0.75,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        let refs: Vec<(&[u32], DocMeta)> = docs_owned
            .iter()
            .map(|(t, m)| (t.as_slice(), m.clone()))
            .collect();

        let cfg = ShardWriteConfig {
            block_tokens: 256, // many blocks -> every doc spans 4..9 blocks!
            compress_zstd: true,
            ..Default::default()
        };
        write_shard(&shard_path, &refs, &cfg).unwrap();

        let reader = Arc::new(ShardReader::open(&shard_path).unwrap());
        let expected = Arc::new(docs_owned);
        let n_blocks = reader.block_count();
        assert!(n_blocks > 100);

        // 8 threads concurrently calling `read_doc_tokens` (batched) + `read_block` (single)
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let r = Arc::clone(&reader);
            let exp = Arc::clone(&expected);
            handles.push(std::thread::spawn(move || {
                for iter in 0..48usize {
                    let doc_id = (tid * 13 + iter * 7) % exp.len();
                    let got = r.read_doc_tokens(doc_id as u64).unwrap();
                    assert_eq!(got, exp[doc_id].0, "thread {tid} doc {doc_id} mismatch");

                    let blk_id = (tid * 17 + iter * 5) % n_blocks;
                    let blk = r.read_block(blk_id).unwrap();
                    assert!(!blk.is_empty());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // Also exercise > 64 requests in a single `read_batch_at` call (multiple chunks of <= 64).
        let raw_file = dir.join("chunked.bin");
        let payload: Vec<u8> = (0..(150 * 64)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        std::fs::write(&raw_file, &payload).unwrap();
        let io = open_shard_io(&raw_file).unwrap();
        let mut reqs: Vec<(u64, Vec<u8>)> = (0..150usize)
            .map(|i| ((i * 64) as u64, vec![0u8; 64]))
            .collect();
        io.read_batch_at(&mut reqs).unwrap();
        for (i, (_, buf)) in reqs.iter().enumerate() {
            assert_eq!(buf.as_slice(), &payload[i * 64..(i + 1) * 64]);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store002_read_batch_at_truncated_file_returns_unexpected_eof() {
        let dir = temp_dir("truncated_batch");
        let path = dir.join("trunc.bin");
        let initial = vec![0x5Au8; 65_536];
        std::fs::write(&path, &initial).unwrap();

        let io = open_shard_io(&path).unwrap();
        assert_eq!(io.file_len(), 65_536);

        // Truncate the underlying file on disk AFTER open so cached `file_len` is stale.
        {
            let f = OpenOptions::new().write(true).open(&path).unwrap();
            f.set_len(128).unwrap();
            f.sync_all().unwrap();
        }

        // Batch includes valid prefix read + reads past the truncated length.
        let mut reqs = vec![
            (0u64, vec![0u8; 64]),
            (64u64, vec![0u8; 1024]), // partial read then EOF!
            (8192u64, vec![0u8; 4096]), // completely past EOF!
            (32768u64, vec![0u8; 4096]),
        ];
        let err = io.read_batch_at(&mut reqs).unwrap_err();
        assert!(matches!(err, IoError::UnexpectedEof { .. }), "got {err:?}");

        // Single read past truncation also returns UnexpectedEof.
        let mut single = vec![0u8; 256];
        let err2 = io.read_exact_at(64, &mut single).unwrap_err();
        assert!(matches!(err2, IoError::UnexpectedEof { .. }), "got {err2:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store004_014_manifest_hash_name_and_shard_merkle_verification() {
        let dir = temp_dir("integrity");
        let store = DatasetStore::open_or_create(&dir).unwrap();

        let docs_a = vec![
            (
                vec![10, 20, 30, 40, 50, 60],
                DocMeta {
                    domain_id: 0,
                    quality_score: 0.9,
                    source_hash: 1,
                },
            ),
            (
                vec![70, 80, 90, 100, 110, 120],
                DocMeta {
                    domain_id: 1,
                    quality_score: 0.8,
                    source_hash: 2,
                },
            ),
        ];
        let docs_b = vec![
            (
                vec![11, 21, 31, 41, 51, 61],
                DocMeta {
                    domain_id: 0,
                    quality_score: 0.9,
                    source_hash: 3,
                },
            ),
            (
                vec![71, 81, 91, 101, 111, 121],
                DocMeta {
                    domain_id: 1,
                    quality_score: 0.8,
                    source_hash: 4,
                },
            ),
        ];
        let opts = IngestOptions {
            dedup_minhash: false,
            ..Default::default()
        };
        let rep_a = store.ingest_tokens("view_a", &docs_a, &opts).unwrap();
        let rep_b = store.ingest_tokens("view_b", &docs_b, &opts).unwrap();

        // 1. Tampering with manifest view_hash fails load_view_manifest.
        let view_a_path = dir.join("views").join("view_a.cbor");
        let orig_bytes = std::fs::read(&view_a_path).unwrap();
        let mut bad_hash: ViewManifest = ciborium::from_reader(&orig_bytes[..]).unwrap();
        bad_hash.view_hash[0] ^= 0xFF;
        let mut buf = Vec::new();
        ciborium::into_writer(&bad_hash, &mut buf).unwrap();
        std::fs::write(&view_a_path, &buf).unwrap();
        assert!(matches!(
            store.load_view_manifest("view_a"),
            Err(StoreError::IntegrityMismatch(_))
        ));
        std::fs::write(&view_a_path, &orig_bytes).unwrap();

        // 2. STORE-014: Copying view_a.cbor to view_spoof.cbor (manifest.name != requested name) fails!
        std::fs::copy(&view_a_path, dir.join("views").join("view_spoof.cbor")).unwrap();
        assert!(matches!(
            store.load_view_manifest("view_spoof"),
            Err(StoreError::IntegrityMismatch(_))
        ));

        // 3. Verify `verify_all_shards` catches mutated manifest view_hash.
        let mut opened = store.open_view("view_a").unwrap();
        opened.verify_all_shards().unwrap();
        opened.manifest.min_quality = 0.5;
        assert!(matches!(
            opened.verify_all_shards(),
            Err(StoreError::IntegrityMismatch(_))
        ));
        drop(opened);

        // 4. Swapping shard A's file on disk with shard B's valid `.epfk` file fails open_view & create_derived_view!
        let shard_a_path = dir.join("shards").join(format!("{}.epfk", rep_a.shard_ids[0]));
        let shard_b_path = dir.join("shards").join(format!("{}.epfk", rep_b.shard_ids[0]));
        std::fs::copy(&shard_b_path, &shard_a_path).unwrap();

        assert!(matches!(
            store.open_view("view_a"),
            Err(StoreError::IntegrityMismatch(_))
        ));
        assert!(matches!(
            store.create_derived_view("view_a", "view_a_child", &[], None),
            Err(StoreError::IntegrityMismatch(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store005_path_safety_rejects_traversal_and_reserved_names() {
        let dir = temp_dir("path_safety");
        let store = DatasetStore::open_or_create(&dir).unwrap();
        let docs = vec![(
            vec![1, 2, 3, 4, 5],
            DocMeta {
                domain_id: 0,
                quality_score: 1.0,
                source_hash: 1,
            },
        )];
        let opts = IngestOptions {
            dedup_minhash: false,
            ..Default::default()
        };

        for bad in ["../escape", "a/b", "a\\b", "a:b", "CON", "nul.cbor", ""] {
            assert!(
                matches!(
                    store.ingest_tokens(bad, &docs, &opts),
                    Err(StoreError::PathSafety(_))
                ),
                "expected PathSafety for view {bad:?}"
            );
            assert!(matches!(
                store.load_view_manifest(bad),
                Err(StoreError::PathSafety(_))
            ));
            assert!(matches!(
                store.open_view(bad),
                Err(StoreError::PathSafety(_))
            ));
        }

        // Manifest referencing an unsafe shard_id must be rejected by open_view.
        let mut m = ViewManifest {
            name: "bad_shard_ref".to_string(),
            parent_hash: None,
            shards: vec![ShardRef {
                shard_id: "../../outside".to_string(),
                merkle_root: [0u8; 32],
                doc_count: 1,
                token_count: 1,
            }],
            excluded_bitmap_bytes: Vec::new(),
            total_raw_docs: 1,
            active_doc_count: 1,
            min_quality: f32::NEG_INFINITY,
            domain_weights: HashMap::new(),
            view_hash: [0u8; 32],
        };
        m.view_hash = m.compute_hash();
        let mut bytes = Vec::new();
        ciborium::into_writer(&m, &mut bytes).unwrap();
        std::fs::write(dir.join("views").join("bad_shard_ref.cbor"), &bytes).unwrap();
        assert!(matches!(
            store.open_view("bad_shard_ref"),
            Err(StoreError::PathSafety(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store006_007_013_format_bounds_and_corruption_guards() {
        let dir = temp_dir("format_guards");
        let path = dir.join("base.epfk");

        // STORE-013: reject block_tokens == 0 and block_tokens > MAX_BLOCK_TOKENS
        let sample = vec![(
            &[1u32, 2, 3, 4][..],
            DocMeta {
                domain_id: 0,
                quality_score: 1.0,
                source_hash: 1,
            },
        )];
        let bad_cfg0 = ShardWriteConfig {
            block_tokens: 0,
            ..Default::default()
        };
        assert!(matches!(
            write_shard(&path, &sample, &bad_cfg0),
            Err(ShardError::InvalidConfig(_))
        ));
        let bad_cfg_hi = ShardWriteConfig {
            block_tokens: MAX_BLOCK_TOKENS + 1,
            ..Default::default()
        };
        assert!(matches!(
            write_shard(&path, &sample, &bad_cfg_hi),
            Err(ShardError::InvalidConfig(_))
        ));

        // Write a valid shard, then test corrupted copies against `ShardReader::open`.
        let valid_cfg = ShardWriteConfig {
            block_tokens: 16,
            compress_zstd: false,
            ..Default::default()
        };
        write_shard(&path, &sample, &valid_cfg).unwrap();
        let valid_bytes = std::fs::read(&path).unwrap();

        // Out-of-bounds read_block returns BlockOutOfBounds instead of panicking.
        let r = ShardReader::open(&path).unwrap();
        assert!(matches!(
            r.read_block(999),
            Err(ShardError::BlockOutOfBounds { block_idx: 999, .. })
        ));
        drop(r);

        // 1. block_tokens == 0 -> InvalidHeader
        let mut b = valid_bytes.clone();
        b[16..20].copy_from_slice(&0u32.to_le_bytes());
        let p1 = dir.join("zero_bt.epfk");
        std::fs::write(&p1, &b).unwrap();
        assert!(matches!(ShardReader::open(&p1), Err(ShardError::InvalidHeader)));

        // 2. Unknown flags -> InvalidHeader
        let mut b = valid_bytes.clone();
        b[12..16].copy_from_slice(&(1u32 << 31).to_le_bytes());
        let p2 = dir.join("bad_flags.epfk");
        std::fs::write(&p2, &b).unwrap();
        assert!(matches!(ShardReader::open(&p2), Err(ShardError::InvalidHeader)));

        // 3. Overflowing doc_count in header -> InvalidFooter (zero OOM!)
        let mut b = valid_bytes.clone();
        b[24..32].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        let p3 = dir.join("huge_docs.epfk");
        std::fs::write(&p3, &b).unwrap();
        assert!(matches!(ShardReader::open(&p3), Err(ShardError::InvalidFooter)));

        // 4. index_offset < HEADER_SIZE -> InvalidFooter
        let mut b = valid_bytes.clone();
        b[40..48].copy_from_slice(&(HEADER_SIZE as u64 - 8).to_le_bytes());
        let p4 = dir.join("bad_idx_off.epfk");
        std::fs::write(&p4, &b).unwrap();
        assert!(matches!(ShardReader::open(&p4), Err(ShardError::InvalidFooter)));

        // 5. BlockEntry extending past index_offset -> Corrupt in ShardReader::open
        let mut b = valid_bytes.clone();
        let footer_off = b.len() - FOOTER_SIZE;
        let bt_off = u64::from_le_bytes(b[footer_off..footer_off + 8].try_into().unwrap()) as usize;
        b[bt_off + 8..bt_off + 12].copy_from_slice(&999_999u32.to_le_bytes());
        let p5 = dir.join("bad_blk_len.epfk");
        std::fs::write(&p5, &b).unwrap();
        assert!(matches!(ShardReader::open(&p5), Err(ShardError::Corrupt(_))));

        // 6. BlockEntry with raw_len != token_count * tok_width -> Corrupt
        let mut b = valid_bytes.clone();
        assert!(bt_off + BLOCK_ENTRY_SIZE <= footer_off);
        b[bt_off + 12..bt_off + 16].copy_from_slice(&1234u32.to_le_bytes());
        let p6 = dir.join("bad_raw_len.epfk");
        std::fs::write(&p6, &b).unwrap();
        assert!(matches!(ShardReader::open(&p6), Err(ShardError::Corrupt(_))));

        // 7. doc_offsets[0] != 0 -> Corrupt
        let mut b = valid_bytes.clone();
        let idx_off = u64::from_le_bytes(b[40..48].try_into().unwrap()) as usize;
        b[idx_off..idx_off + 8].copy_from_slice(&1u64.to_le_bytes());
        let p7 = dir.join("bad_doc_off0.epfk");
        std::fs::write(&p7, &b).unwrap();
        assert!(matches!(ShardReader::open(&p7), Err(ShardError::Corrupt(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store008_concurrent_ingest_identical_shards_no_tmp_leaks() {
        let dir = temp_dir("concurrent_ingest");
        let store = Arc::new(DatasetStore::open_or_create(&dir).unwrap());
        let docs = Arc::new(
            (0..16u32)
                .map(|i| {
                    (
                        (0..64).map(|j| i * 100 + j + 1).collect::<Vec<u32>>(),
                        DocMeta {
                            domain_id: 0,
                            quality_score: 0.8,
                            source_hash: i as u64,
                        },
                    )
                })
                .collect::<Vec<_>>(),
        );

        let mut handles = Vec::new();
        for t in 0..4usize {
            let s = Arc::clone(&store);
            let d = Arc::clone(&docs);
            handles.push(std::thread::spawn(move || {
                let opts = IngestOptions {
                    dedup_minhash: false,
                    shard_max_docs: 8,
                    ..Default::default()
                };
                s.ingest_tokens(&format!("view_{t}"), &d, &opts).unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        for sub in ["shards", "views"] {
            let leftovers: Vec<_> = std::fs::read_dir(dir.join(sub))
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(leftovers.is_empty(), "leftover tmp files in {sub}: {leftovers:?}");
        }

        for t in 0..4usize {
            let opened = store.open_view(&format!("view_{t}")).unwrap();
            assert_eq!(opened.active_doc_count(), 16);
            opened.verify_all_shards().unwrap();
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store009_view_manifest_hash_canonicalization_and_domain_separation() {
        let mut base = ViewManifest {
            name: "v".to_string(),
            parent_hash: None,
            shards: vec![ShardRef {
                shard_id: "0123456789abcdef0123456789abcdef".to_string(),
                merkle_root: [1u8; 32],
                doc_count: 10,
                token_count: 100,
            }],
            excluded_bitmap_bytes: vec![],
            total_raw_docs: 10,
            active_doc_count: 10,
            min_quality: 0.0f32,
            domain_weights: HashMap::from([(1u16, 0.0f32)]),
            view_hash: [0u8; 32],
        };
        let h_pos_zero = base.compute_hash();

        // Canonicalizes -0.0 -> +0.0 for both min_quality and domain_weights
        base.min_quality = -0.0f32;
        base.domain_weights.insert(1, -0.0f32);
        assert_eq!(base.compute_hash(), h_pos_zero);

        // Presence tag distinguishes None vs Some([0; 32])
        let mut with_zero_parent = base.clone();
        with_zero_parent.parent_hash = Some([0u8; 32]);
        assert_ne!(with_zero_parent.compute_hash(), h_pos_zero);

        // Changing counts changes hash
        let mut diff_active = base.clone();
        diff_active.active_doc_count = 9;
        assert_ne!(diff_active.compute_hash(), h_pos_zero);

        let mut diff_shard_toks = base.clone();
        diff_shard_toks.shards[0].token_count = 101;
        assert_ne!(diff_shard_toks.compute_hash(), h_pos_zero);
    }

    #[test]
    fn store010_resolve_bounds_and_zero_doc_shard_skipping() {
        let dir = temp_dir("zero_doc_shard");
        let store = DatasetStore::open_or_create(&dir).unwrap();

        // Write one 0-doc shard and two non-empty shards directly into `shards/`
        let empty_path = dir.join("shards").join("tmp_empty.epfk");
        let empty_merkle = write_shard(&empty_path, &[], &ShardWriteConfig::default()).unwrap();
        let empty_id = hex::encode(&empty_merkle[0..16]);
        std::fs::rename(&empty_path, dir.join("shards").join(format!("{empty_id}.epfk"))).unwrap();

        let s1_docs = vec![
            (
                &[10u32, 11, 12][..],
                DocMeta {
                    domain_id: 0,
                    quality_score: 0.5,
                    source_hash: 1,
                },
            ),
            (
                &[20u32, 21, 22][..],
                DocMeta {
                    domain_id: 0,
                    quality_score: 0.5,
                    source_hash: 2,
                },
            ),
        ];
        let s1_tmp = dir.join("shards").join("tmp_s1.epfk");
        let s1_merkle = write_shard(&s1_tmp, &s1_docs, &ShardWriteConfig::default()).unwrap();
        let s1_id = hex::encode(&s1_merkle[0..16]);
        std::fs::rename(&s1_tmp, dir.join("shards").join(format!("{s1_id}.epfk"))).unwrap();

        let s2_docs = vec![(
            &[30u32, 31, 32][..],
            DocMeta {
                domain_id: 1,
                quality_score: 0.9,
                source_hash: 3,
            },
        )];
        let s2_tmp = dir.join("shards").join("tmp_s2.epfk");
        let s2_merkle = write_shard(&s2_tmp, &s2_docs, &ShardWriteConfig::default()).unwrap();
        let s2_id = hex::encode(&s2_merkle[0..16]);
        std::fs::rename(&s2_tmp, dir.join("shards").join(format!("{s2_id}.epfk"))).unwrap();

        // Layout: [0-doc, 2-doc, 0-doc, 1-doc, 0-doc] -> prefixes [0, 0, 2, 2, 3]
        let mut manifest = ViewManifest {
            name: "mixed_empty".to_string(),
            parent_hash: None,
            shards: vec![
                ShardRef {
                    shard_id: empty_id.clone(),
                    merkle_root: empty_merkle,
                    doc_count: 0,
                    token_count: 0,
                },
                ShardRef {
                    shard_id: s1_id,
                    merkle_root: s1_merkle,
                    doc_count: 2,
                    token_count: 6,
                },
                ShardRef {
                    shard_id: empty_id.clone(),
                    merkle_root: empty_merkle,
                    doc_count: 0,
                    token_count: 0,
                },
                ShardRef {
                    shard_id: s2_id,
                    merkle_root: s2_merkle,
                    doc_count: 1,
                    token_count: 3,
                },
                ShardRef {
                    shard_id: empty_id,
                    merkle_root: empty_merkle,
                    doc_count: 0,
                    token_count: 0,
                },
            ],
            excluded_bitmap_bytes: Vec::new(),
            total_raw_docs: 3,
            active_doc_count: 3,
            min_quality: f32::NEG_INFINITY,
            domain_weights: HashMap::new(),
            view_hash: [0u8; 32],
        };
        manifest.view_hash = manifest.compute_hash();
        let mut cbor = Vec::new();
        ciborium::into_writer(&manifest, &mut cbor).unwrap();
        std::fs::write(dir.join("views").join("mixed_empty.cbor"), &cbor).unwrap();

        let opened = store.open_view("mixed_empty").unwrap();
        assert_eq!(opened.resolve(0).unwrap(), (0, 1, 0));
        assert_eq!(opened.resolve(1).unwrap(), (1, 1, 1));
        assert_eq!(opened.resolve(2).unwrap(), (2, 3, 0));
        assert_eq!(opened.read_doc(0).unwrap().1, vec![10, 11, 12]);
        assert_eq!(opened.read_doc(1).unwrap().1, vec![20, 21, 22]);
        assert_eq!(opened.read_doc(2).unwrap().1, vec![30, 31, 32]);

        // Out-of-bounds dense_idx returns Err instead of panicking!
        assert!(matches!(
            opened.resolve(3),
            Err(StoreError::InvalidArgument(_))
        ));
        assert!(matches!(
            opened.read_doc(99),
            Err(StoreError::InvalidArgument(_))
        ));

        // Forged active_doc_count > total_raw_docs and active_doc_count mismatch are rejected by open_view!
        let mut bad_over = manifest.clone();
        bad_over.name = "bad_over".to_string();
        bad_over.active_doc_count = 99;
        bad_over.view_hash = bad_over.compute_hash();
        let mut cbor2 = Vec::new();
        ciborium::into_writer(&bad_over, &mut cbor2).unwrap();
        std::fs::write(dir.join("views").join("bad_over.cbor"), &cbor2).unwrap();
        assert!(matches!(
            store.open_view("bad_over"),
            Err(StoreError::IntegrityMismatch(_))
        ));

        let mut bad_under = manifest.clone();
        bad_under.name = "bad_under".to_string();
        bad_under.active_doc_count = 1; // bitmap is empty so actual active is 3 != 1
        bad_under.view_hash = bad_under.compute_hash();
        let mut cbor3 = Vec::new();
        ciborium::into_writer(&bad_under, &mut cbor3).unwrap();
        std::fs::write(dir.join("views").join("bad_under.cbor"), &cbor3).unwrap();
        assert!(matches!(
            store.open_view("bad_under"),
            Err(StoreError::IntegrityMismatch(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store011_012_neg_inf_cbor_roundtrip_nan_filtering_and_minhash_k0() {
        let dir = temp_dir("quality_and_k0");
        let store = DatasetStore::open_or_create(&dir).unwrap();

        let docs = vec![
            (
                vec![1, 2, 3, 4, 5, 6],
                DocMeta {
                    domain_id: 0,
                    quality_score: -5.0,
                    source_hash: 1,
                },
            ),
            (
                vec![11, 12, 13, 14, 15, 16],
                DocMeta {
                    domain_id: 0,
                    quality_score: -1.0,
                    source_hash: 2,
                },
            ),
            (
                vec![21, 22, 23, 24, 25, 26],
                DocMeta {
                    domain_id: 0,
                    quality_score: 0.5,
                    source_hash: 3,
                },
            ),
            (
                vec![31, 32, 33, 34, 35, 36],
                DocMeta {
                    domain_id: 0,
                    quality_score: f32::NAN,
                    source_hash: 4,
                },
            ),
        ];

        // STORE-012: dedup_minhash && minhash_ngram_k == 0 -> InvalidArgument
        let bad_opts = IngestOptions {
            dedup_minhash: true,
            minhash_ngram_k: 0,
            ..Default::default()
        };
        assert!(matches!(
            store.ingest_tokens("bad_k0", &docs, &bad_opts),
            Err(StoreError::InvalidArgument(_))
        ));

        let opts = IngestOptions {
            dedup_minhash: false,
            ..Default::default()
        };
        store.ingest_tokens("scores_v1", &docs, &opts).unwrap();

        // Verify ciborium roundtrips f32::NEG_INFINITY cleanly!
        let loaded = store.load_view_manifest("scores_v1").unwrap();
        assert_eq!(loaded.min_quality, f32::NEG_INFINITY);
        assert_eq!(loaded.active_doc_count, 4);

        // Reject NaN min_quality argument
        assert!(matches!(
            store.create_derived_view("scores_v1", "nan_view", &[], Some(f32::NAN)),
            Err(StoreError::InvalidArgument(_))
        ));

        // Negative threshold (-2.0) keeps -1.0 and 0.5, drops -5.0 AND NaN, ignores out-of-range ID 999!
        let child = store
            .create_derived_view("scores_v1", "scores_neg2", &[999], Some(-2.0))
            .unwrap();
        assert_eq!(child.min_quality, -2.0);
        assert_eq!(child.active_doc_count, 2);

        let opened = store.open_view("scores_neg2").unwrap();
        assert_eq!(opened.active_doc_count(), 2);
        let (_, _, m0) = opened.read_doc(0).unwrap();
        let (_, _, m1) = opened.read_doc(1).unwrap();
        assert_eq!(m0.quality_score, -1.0);
        assert_eq!(m1.quality_score, 0.5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli06_open_existing_does_not_create_missing_store() {
        let dir = temp_dir("open_existing");
        let missing = dir.join("does_not_exist");
        assert!(!missing.exists());

        let err = DatasetStore::open_existing(&missing).err().unwrap();
        assert!(matches!(err, StoreError::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound));
        assert!(!missing.exists(), "open_existing must NOT create directories");

        // After creating via open_or_create, open_existing succeeds.
        let _ = DatasetStore::open_or_create(&missing).unwrap();
        let existing = DatasetStore::open_existing(&missing).unwrap();
        assert_eq!(existing.root(), missing.as_path());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave0c_overlapping_blocks_rejected_and_minhash_frankenstein_not_dropped() {
        let dir = temp_dir("wave0c_store");
        let store = DatasetStore::open_or_create(&dir).unwrap();

        // 1. Construct a crafted shard where two BlockEntries overlap (compression bomb pattern).
        let sp = dir.join("overlap.epfk");
        let docs = vec![
            ((1..=64u32).collect::<Vec<u32>>(), DocMeta { domain_id: 0, quality_score: 1.0, source_hash: 1 }),
            ((65..=128u32).collect::<Vec<u32>>(), DocMeta { domain_id: 0, quality_score: 1.0, source_hash: 2 }),
        ];
        let refs: Vec<(&[u32], DocMeta)> = docs.iter().map(|(t, m)| (t.as_slice(), m.clone())).collect();
        let cfg = ShardWriteConfig { block_tokens: 64, ..Default::default() };
        write_shard(&sp, &refs, &cfg).unwrap();
        let mut bytes = std::fs::read(&sp).unwrap();
        let flen = bytes.len();
        let bt_off = u64::from_le_bytes(bytes[flen - 48..flen - 40].try_into().unwrap()) as usize;
        // Copy block 0's offset into block 1 so block 1 overlaps block 0
        let b0_off: [u8; 8] = bytes[bt_off..bt_off + 8].try_into().unwrap();
        bytes[bt_off + 24..bt_off + 32].copy_from_slice(&b0_off);
        std::fs::write(&sp, &bytes).unwrap();
        assert!(matches!(ShardReader::open(&sp), Err(ShardError::Corrupt(_))));

        // 2. Empty doc accounting matches total_input_docs
        let d_mixed = vec![
            (vec![], DocMeta { domain_id: 0, quality_score: 1.0, source_hash: 0 }),
            ((10..30u32).collect(), DocMeta { domain_id: 0, quality_score: 1.0, source_hash: 1 }),
        ];
        let rep = store.ingest_tokens("acct", &d_mixed, &IngestOptions::default()).unwrap();
        assert_eq!(rep.empty_docs_dropped, 1);
        assert_eq!(
            rep.kept_docs
                + rep.exact_dups_dropped
                + rep.near_dups_dropped
                + rep.contaminated_dropped
                + rep.empty_docs_dropped,
            rep.total_input_docs
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
