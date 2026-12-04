pub mod format;
pub mod io;
pub mod store;

pub use format::{
    write_shard, DocMeta, ShardError, ShardHeader, ShardReader, ShardWriteConfig,
    DEFAULT_BLOCK_TOKENS,
};
pub use io::{open_shard_io, IoError, ShardIo};
pub use store::{DatasetStore, IngestOptions, IngestReport, OpenedView, ShardRef, ViewManifest, StoreError};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::ngram_hashes;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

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
            block_tokens: 4096, // force multi-block docs so IOCP read_batch_at runs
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
}
