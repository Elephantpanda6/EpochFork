//! EpochFork streaming dataset ingest, $O(N)$ rolling decontamination, SuperMinHash LSH
//! deduplication, native multi-format readers, and `.epfk` v1/v2 shard emission.

pub mod dedup;
pub mod formats;
pub mod pipeline;

use thiserror::Error;

/// Unified error type for all `epochfork-ingest` operations.
#[derive(Debug, Error)]
pub enum IngestError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("store error: {0}")]
    Store(#[from] epochfork_store::StoreError),
    #[error("invalid ingest configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid ingest record: {0}")]
    InvalidRecord(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("corrupt input format: {0}")]
    CorruptFormat(String),
    #[error("CBOR codec error: {0}")]
    Cbor(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
}

pub use dedup::{
    hash_token_u32, ContaminationGate, DedupConfig, DedupDecision, NtHashIter, NtHashRolling,
    StreamingDeduplicator, SuperMinHash, DEFAULT_CONTAMINATION_K, DEFAULT_MINHASH_K,
    SUPERMINHASH_LEN,
};
pub use formats::{
    encode_megatron_bin_idx, finish_tar_archive, mime_tag_for_ext, parse_jsonl_record,
    write_epcol_stream, write_tar_entry, ColumnarBatch, ColumnarBatchReader, ColumnarBatchSource,
    EpcolStreamSource, InMemoryRecordStream, IngestRecord, JsonlTokenReader, MegatronBinIdxReader,
    MegatronDtype, ReadSeekSend, RecordStream, VecBatchSource, WebDatasetTarReader, EPCOL_MAGIC,
    MEGATRON_IDX_MAGIC, MIME_TAG_BIN, MIME_TAG_FLAC, MIME_TAG_JPEG, MIME_TAG_MP3, MIME_TAG_MP4,
    MIME_TAG_PNG, MIME_TAG_WAV, MIME_TAG_WEBP,
};
pub use pipeline::{
    FsShardSink, InMemoryShardSink, IngestPipelineConfig, PipelineReport, ShardSink,
    StreamingIngestPipeline,
};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use epochfork_store::v2::V2ShardReader;
    use epochfork_store::ShardReader;
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static FAILPOINT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct FailpointGuard(&'static str);
    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "epochfork_ingest_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn config_validation_rejects_invalid_settings() {
        assert!(DedupConfig::default().validate().is_ok());
        assert!(IngestPipelineConfig::default().validate().is_ok());

        let mut bad_k = DedupConfig::default();
        bad_k.contamination_k = 0;
        assert!(matches!(bad_k.validate(), Err(IngestError::InvalidConfig(_))));

        let mut bad_bands = DedupConfig::default();
        bad_bands.lsh_bands = 5;
        assert!(matches!(
            bad_bands.validate(),
            Err(IngestError::InvalidConfig(_))
        ));

        let mut bad_thresh = DedupConfig::default();
        bad_thresh.minhash_threshold = 0.0;
        assert!(matches!(
            bad_thresh.validate(),
            Err(IngestError::InvalidConfig(_))
        ));

        let mut nan_thresh = DedupConfig::default();
        nan_thresh.minhash_threshold = f64::NAN;
        assert!(matches!(
            nan_thresh.validate(),
            Err(IngestError::InvalidConfig(_))
        ));

        let mut bad_pipe = IngestPipelineConfig::default();
        bad_pipe.shard_max_docs = 0;
        assert!(matches!(
            bad_pipe.validate(),
            Err(IngestError::InvalidConfig(_))
        ));

        let mut bad_zstd = IngestPipelineConfig::default();
        bad_zstd.zstd_level = 99;
        assert!(matches!(
            bad_zstd.validate(),
            Err(IngestError::InvalidConfig(_))
        ));
    }

    #[test]
    fn nthash_rolling_determinism_and_contamination_gate() {
        let tokens: Vec<u32> = (0..256u32)
            .map(|i| i.wrapping_mul(2654435761) % 128_000)
            .collect();

        for k in [1usize, 5, 13, 64, 70] {
            let h1 = NtHashRolling::new(k).unwrap();
            let h2 = NtHashRolling::new(k).unwrap();
            let seq1 = h1.hash_all(&tokens);
            let seq2 = h2.hash_all(&tokens);
            assert_eq!(seq1, seq2, "NtHashRolling must be deterministic for k={k}");
            assert_eq!(seq1.len(), tokens.len() - k + 1);
            for (i, &rolling_hash) in seq1.iter().enumerate() {
                let direct = NtHashRolling::hash_kmer(&tokens[i..i + k]);
                assert_eq!(
                    rolling_hash, direct,
                    "rolling hash diverged from direct k-mer hash at pos={i}, k={k}"
                );
            }
        }

        // Contamination gate with default k = 13.
        let mut gate = ContaminationGate::with_default_k();
        let benchmark_doc: Vec<u32> = (90_000..90_030).collect();
        let added = gate.add_benchmark_doc(&benchmark_doc);
        assert_eq!(added, 30 - 13 + 1);
        assert!(!gate.is_empty());

        // 12-gram overlap (1 token short of 13-gram) must NOT trigger contamination.
        let mut twelve_overlap: Vec<u32> = (1000..1050).collect();
        twelve_overlap.extend_from_slice(&benchmark_doc[0..12]);
        twelve_overlap.extend(2000..2050);
        assert!(!gate.is_contaminated(&twelve_overlap));

        // 13-gram leak embedded mid-document MUST trigger contamination.
        let mut leaked: Vec<u32> = (3000..3050).collect();
        leaked.extend_from_slice(&benchmark_doc[7..20]);
        leaked.extend(4000..4050);
        assert!(gate.is_contaminated(&leaked));
    }

    #[test]
    fn superminhash_jaccard_accuracy_and_no_frankenstein_false_positives() {
        let mh = SuperMinHash::default();

        let doc_a: Vec<u32> = (100..600).collect();
        let doc_b: Vec<u32> = (10_000..10_500).collect();
        // ~50% shingle overlap with doc_a (shared prefix 100..433 vs unique tails).
        let mut doc_half: Vec<u32> = (100..433).collect();
        doc_half.extend(20_000..20_167);
        // ~90% shingle overlap with doc_a.
        let mut doc_near = doc_a.clone();
        for tok in doc_near.iter_mut().take(20) {
            *tok += 77_000;
        }

        let sig_a = mh.signature(&doc_a);
        let sig_a2 = mh.signature(&doc_a);
        let sig_b = mh.signature(&doc_b);
        let sig_half = mh.signature(&doc_half);
        let sig_near = mh.signature(&doc_near);

        assert_eq!(sig_a, sig_a2);
        assert_eq!(SuperMinHash::jaccard_estimate(&sig_a, &sig_a2), 1.0);
        let j_disjoint = SuperMinHash::jaccard_estimate(&sig_a, &sig_b);
        assert!(
            j_disjoint < 0.15,
            "expected disjoint Jaccard < 0.15, got {j_disjoint}"
        );
        let j_half = SuperMinHash::jaccard_estimate(&sig_a, &sig_half);
        assert!(
            (0.25..=0.75).contains(&j_half),
            "expected ~0.50 Jaccard in [0.25, 0.75], got {j_half}"
        );
        let j_near = SuperMinHash::jaccard_estimate(&sig_a, &sig_near);
        assert!(
            j_near >= 0.75,
            "expected near-dup Jaccard >= 0.75, got {j_near}"
        );

        // StreamingDeduplicator: exact, near-dup, contamination, and Frankenstein FP prevention.
        let mut dedup = StreamingDeduplicator::new(DedupConfig::default()).unwrap();
        let eval_doc: Vec<u32> = (500_000..500_025).collect();
        dedup.add_benchmark_doc(&eval_doc);

        let mut base_docs: Vec<Vec<u32>> = Vec::new();
        for i in 0..8u32 {
            let d: Vec<u32> = (0..200).map(|j| 1_000 + i * 1_000 + j).collect();
            assert_eq!(dedup.check_and_insert(&d), DedupDecision::Keep);
            base_docs.push(d);
        }

        // Empty doc
        assert_eq!(dedup.check_and_insert(&[]), DedupDecision::DropEmpty);
        // Exact duplicate of doc 0
        assert_eq!(
            dedup.check_and_insert(&base_docs[0]),
            DedupDecision::DropExactDuplicate
        );
        // Near-duplicate of doc 1 (3 tokens altered out of 200)
        let mut near1 = base_docs[1].clone();
        near1[100] = 999_001;
        near1[101] = 999_002;
        near1[102] = 999_003;
        assert_eq!(
            dedup.check_and_insert(&near1),
            DedupDecision::DropNearDuplicate { matched_doc_idx: 1 }
        );
        // Contaminated doc
        let mut bad = (60_000..60_100).collect::<Vec<u32>>();
        bad.extend_from_slice(&eval_doc[3..18]);
        assert_eq!(dedup.check_and_insert(&bad), DedupDecision::DropContaminated);

        // Frankenstein doc: stitches 25-token slices from all 8 distinct kept docs.
        // Its Jaccard with any single kept doc is ~0.10 (<< 0.75), so per-candidate
        // exact signature verification MUST keep it!
        let mut frankenstein = Vec::with_capacity(200);
        for d in &base_docs {
            frankenstein.extend_from_slice(&d[0..25]);
        }
        assert_eq!(dedup.check_and_insert(&frankenstein), DedupDecision::Keep);
        assert_eq!(dedup.kept_count(), 9);
    }

    #[test]
    fn jsonl_token_reader_plain_and_zstd() {
        let dir = temp_dir("jsonl");
        let jsonl_text = concat!(
            "{\"tokens\": [10, 20, 30, 40, 50, 60, 70, 80, 90], \"domain_id\": 3, ",
            "\"quality_score\": 0.875, \"loss_mask\": [1, 0, 1, 1, 0, 0, 0, 0, 1], ",
            "\"group_id\": 42, \"group_role\": 1, ",
            "\"meta\": {\"url\": \"https://example.org/\\\"a\\\"\", \"flags\": [true, false, null, -1.5e2]}}\n",
            "\n",
            "   {\"tokens\": [1, 2, 3]}\n"
        );

        let plain_path = dir.join("data.jsonl");
        std::fs::write(&plain_path, jsonl_text.as_bytes()).unwrap();

        let zst_path = dir.join("data.jsonl.zst");
        let compressed = zstd::stream::encode_all(Cursor::new(jsonl_text.as_bytes()), 3).unwrap();
        std::fs::write(&zst_path, &compressed).unwrap();

        for path in [&plain_path, &zst_path] {
            let mut reader = JsonlTokenReader::open(path).unwrap();
            let r1 = reader.next_record().unwrap().expect("expected record 1");
            assert_eq!(r1.tokens, vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);
            assert_eq!(r1.domain_id, 3);
            assert!((r1.quality_score - 0.875).abs() < 1e-6);
            assert_eq!(r1.loss_mask_bits, Some(vec![0b0000_1101, 0b0000_0001]));
            assert_eq!(r1.group_id, Some(42));
            assert_eq!(r1.group_role, 1);

            let r2 = reader.next_record().unwrap().expect("expected record 2");
            assert_eq!(r2.tokens, vec![1, 2, 3]);
            assert_eq!(r2.domain_id, 0);
            assert_eq!(r2.quality_score, 1.0);
            assert_eq!(r2.loss_mask_bits, None);

            assert!(reader.next_record().unwrap().is_none());
        }

        // Malformed / missing-tokens lines fail closed.
        assert!(matches!(
            parse_jsonl_record("{\"domain_id\": 1}"),
            Err(IngestError::Parse(_))
        ));
        assert!(matches!(
            parse_jsonl_record("{\"tokens\": [1, 2]} trailing"),
            Err(IngestError::Parse(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn webdataset_tar_reader_plain_and_zstd() {
        let mut tar_bytes = Vec::new();
        let toks1: Vec<u8> = [11u32, 22, 33, 44]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let jpg_bytes = b"\xFF\xD8\xFF\xE0FAKE_JPEG_DATA".to_vec();
        let wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();

        let toks2: Vec<u8> = [100u32, 200, 300]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let png_bytes = b"\x89PNG\r\n\x1a\nFAKE_PNG".to_vec();
        let mask2 = vec![0b0000_0111];
        let bin2 = vec![0xDE, 0xAD, 0xBE, 0xEF];

        write_tar_entry(&mut tar_bytes, "batch/s0001.tokens", &toks1).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0001.jpg", &jpg_bytes).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0001.wav", &wav_bytes).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0002.tokens", &toks2).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0002.png", &png_bytes).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0002.mask", &mask2).unwrap();
        write_tar_entry(&mut tar_bytes, "batch/s0002.bin", &bin2).unwrap();
        finish_tar_archive(&mut tar_bytes);

        let tar_zst = zstd::stream::encode_all(Cursor::new(&tar_bytes), 3).unwrap();

        for payload in [tar_bytes, tar_zst] {
            let mut reader = WebDatasetTarReader::from_reader(Box::new(Cursor::new(payload))).unwrap();

            let s1 = reader.next_record().unwrap().expect("sample 1");
            assert_eq!(s1.tokens, vec![11, 22, 33, 44]);
            assert_eq!(
                s1.media_blobs,
                vec![
                    (MIME_TAG_JPEG, jpg_bytes.clone()),
                    (MIME_TAG_WAV, wav_bytes.clone()),
                ]
            );

            let s2 = reader.next_record().unwrap().expect("sample 2");
            assert_eq!(s2.tokens, vec![100, 200, 300]);
            assert_eq!(s2.loss_mask_bits, Some(mask2.clone()));
            assert_eq!(
                s2.media_blobs,
                vec![
                    (MIME_TAG_PNG, png_bytes.clone()),
                    (MIME_TAG_BIN, bin2.clone()),
                ]
            );

            assert!(reader.next_record().unwrap().is_none());
        }
    }

    #[test]
    fn megatron_bin_idx_reader_u16_i32_u32() {
        let docs = vec![
            vec![1u32, 2, 3, 4, 5],
            vec![100, 200, 300],
            vec![42, 65_000, 7, 8, 9, 10],
        ];

        for dtype in [MegatronDtype::U16, MegatronDtype::I32, MegatronDtype::U32] {
            let (idx, bin) = encode_megatron_bin_idx(&docs, dtype).unwrap();
            let mut reader =
                MegatronBinIdxReader::from_idx_and_bin(&idx, Box::new(Cursor::new(bin)))
                    .unwrap()
                    .with_domain_id(5);
            assert_eq!(reader.doc_count(), 3);
            assert_eq!(reader.dtype(), dtype);
            for expected in &docs {
                let rec = reader.next_record().unwrap().expect("expected doc");
                assert_eq!(&rec.tokens, expected);
                assert_eq!(rec.domain_id, 5);
            }
            assert!(reader.next_record().unwrap().is_none());
        }

        // Negative i32 token in .bin must fail closed.
        let (idx_i32, mut bin_i32) =
            encode_megatron_bin_idx(&[vec![10, 20]], MegatronDtype::I32).unwrap();
        bin_i32[0..4].copy_from_slice(&(-5i32).to_le_bytes());
        let mut bad_reader =
            MegatronBinIdxReader::from_idx_and_bin(&idx_i32, Box::new(Cursor::new(bin_i32)))
                .unwrap();
        assert!(matches!(
            bad_reader.next_record(),
            Err(IngestError::CorruptFormat(_))
        ));

        // Corrupt magic must fail closed.
        let mut bad_idx = idx_i32;
        bad_idx[0] = b'X';
        assert!(matches!(
            MegatronBinIdxReader::from_idx_and_bin(&bad_idx, Box::new(Cursor::new(Vec::new()))),
            Err(IngestError::CorruptFormat(_))
        ));
    }

    #[test]
    fn columnar_batch_reader_epcol_and_crc_guard() {
        let recs_a = vec![
            IngestRecord {
                tokens: vec![5, 6, 7, 8],
                loss_mask_bits: Some(vec![0b0000_1111]),
                group_id: Some(77),
                group_role: 1,
                media_blobs: Vec::new(),
                domain_id: 2,
                quality_score: 0.95,
            },
            IngestRecord {
                tokens: vec![9, 10],
                loss_mask_bits: None,
                group_id: None,
                group_role: 0,
                media_blobs: Vec::new(),
                domain_id: 1,
                quality_score: 0.5,
            },
        ];
        let recs_b = vec![IngestRecord::from_tokens(vec![101, 102, 103])];

        let batch_a = ColumnarBatch::from_records(&recs_a);
        let batch_b = ColumnarBatch::from_records(&recs_b);

        // 1. Direct in-memory adapter.
        let mut mem_reader =
            ColumnarBatchReader::from_batches(vec![batch_a.clone(), batch_b.clone()]);
        assert_eq!(mem_reader.next_record().unwrap(), Some(recs_a[0].clone()));
        assert_eq!(mem_reader.next_record().unwrap(), Some(recs_a[1].clone()));
        assert_eq!(mem_reader.next_record().unwrap(), Some(recs_b[0].clone()));
        assert_eq!(mem_reader.next_record().unwrap(), None);

        // 2. Native EPCOL\x01\x00\x00 framed binary stream roundtrip.
        let mut epcol_bytes = Vec::new();
        write_epcol_stream(&mut epcol_bytes, &[batch_a, batch_b]).unwrap();
        assert_eq!(&epcol_bytes[0..8], &EPCOL_MAGIC);

        let mut epcol_reader =
            ColumnarBatchReader::from_epcol_reader(Box::new(Cursor::new(epcol_bytes.clone())))
                .unwrap();
        assert_eq!(epcol_reader.next_record().unwrap(), Some(recs_a[0].clone()));
        assert_eq!(epcol_reader.next_record().unwrap(), Some(recs_a[1].clone()));
        assert_eq!(epcol_reader.next_record().unwrap(), Some(recs_b[0].clone()));
        assert_eq!(epcol_reader.next_record().unwrap(), None);

        // 3. Single bitflip inside EPCOL payload triggers CRC32C rejection.
        let mut corrupted = epcol_bytes;
        let last_idx = corrupted.len() - 1;
        corrupted[last_idx] ^= 0x01;
        let mut bad_reader =
            ColumnarBatchReader::from_epcol_reader(Box::new(Cursor::new(corrupted))).unwrap();
        // Batch 0 reads fine, batch 1 fails CRC32C.
        assert!(bad_reader.next_record().unwrap().is_some());
        assert!(bad_reader.next_record().unwrap().is_some());
        assert!(matches!(
            bad_reader.next_record(),
            Err(IngestError::CorruptFormat(_))
        ));
    }

    #[test]
    fn streaming_ingest_pipeline_v2_v1_mock_and_failpoint() {
        let _lock = FAILPOINT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _fp_guard = FailpointGuard("ingest.pipeline.emit_shard");
        clear_failpoint("ingest.pipeline.emit_shard");

        let dir = temp_dir("pipeline");
        let eval_leak: Vec<u32> = (800_000..800_020).collect();

        // Build 5 clean docs + 1 empty + 1 exact dup + 1 near dup + 1 contaminated = 9 total.
        let mut clean_docs = Vec::new();
        for i in 0..5u32 {
            let toks: Vec<u32> = (0..150).map(|j| 500 + i * 500 + j).collect();
            clean_docs.push(IngestRecord {
                tokens: toks,
                loss_mask_bits: Some(vec![0xAA, 0x55]),
                group_id: Some(1000 + i as u64),
                group_role: (i % 2) as u8,
                media_blobs: vec![(MIME_TAG_JPEG, vec![0xFF, 0xD8, i as u8])],
                domain_id: (i % 3) as u16,
                quality_score: 0.8 + i as f32 * 0.02,
            });
        }

        let mut all_records = clean_docs.clone();
        all_records.push(IngestRecord::from_tokens(Vec::new())); // empty
        all_records.push(clean_docs[0].clone()); // exact dup
        let mut near = clean_docs[1].clone();
        near.tokens[75] = 999_999; // 1 token diff out of 150 -> near dup
        all_records.push(near);
        let mut contam = IngestRecord::from_tokens((9000..9050).collect());
        contam.tokens.extend_from_slice(&eval_leak);
        all_records.push(contam);

        // 1. Emit verified `.epfk` v2 shards (shard_max_docs = 3 => 2 shards: 3 docs + 2 docs).
        let tok_hash = *blake3::hash(b"llama3-tokenizer").as_bytes();
        let cfg_v2 = IngestPipelineConfig {
            output_v2: true,
            shard_max_docs: 3,
            zstd_level: 3,
            tokenizer_hash: tok_hash,
            dedup: DedupConfig::default(),
        };
        let mut pipe_v2 = StreamingIngestPipeline::new(cfg_v2).unwrap();
        pipe_v2.add_benchmark_doc(&eval_leak);

        let v2_dir = dir.join("v2_out");
        let mut stream = InMemoryRecordStream::new(all_records.clone());
        let rep = pipe_v2.run(&mut stream, &v2_dir).unwrap();
        assert_eq!(rep.total_seen, 9);
        assert_eq!(rep.kept_docs, 5);
        assert_eq!(rep.empty_dropped, 1);
        assert_eq!(rep.exact_dups_dropped, 1);
        assert_eq!(rep.near_dups_dropped, 1);
        assert_eq!(rep.contaminated_dropped, 1);
        assert_eq!(rep.shards_written.len(), 2);

        // Verify emitted `.epfk` v2 shards roundtrip cleanly with V2ShardReader.
        let r0 = V2ShardReader::open(&rep.shards_written[0]).unwrap();
        r0.verify_integrity().unwrap();
        assert_eq!(r0.doc_count(), 3);
        assert_eq!(r0.header().tokenizer_hash, tok_hash);
        let d0 = r0.read_doc(0).unwrap();
        assert_eq!(d0.doc_id, 0);
        assert_eq!(d0.tokens, clean_docs[0].tokens);
        assert_eq!(d0.loss_mask_bits, clean_docs[0].loss_mask_bits);
        assert_eq!(d0.group_id, clean_docs[0].group_id);
        assert_eq!(d0.group_role, clean_docs[0].group_role);
        assert_eq!(d0.media_blobs, clean_docs[0].media_blobs);
        assert_eq!(d0.domain_id, clean_docs[0].domain_id);

        let r1 = V2ShardReader::open(&rep.shards_written[1]).unwrap();
        r1.verify_integrity().unwrap();
        assert_eq!(r1.doc_count(), 2);
        let d4 = r1.read_doc(1).unwrap();
        assert_eq!(d4.doc_id, 4);
        assert_eq!(d4.tokens, clean_docs[4].tokens);

        // 2. Emit verified `.epfk` v1 shards via `epochfork_store::DatasetStore`.
        let cfg_v1 = IngestPipelineConfig {
            output_v2: false,
            shard_max_docs: 3,
            zstd_level: 3,
            tokenizer_hash: tok_hash,
            dedup: DedupConfig::default(),
        };
        let mut pipe_v1 = StreamingIngestPipeline::new(cfg_v1).unwrap();
        pipe_v1.add_benchmark_doc(&eval_leak);
        let v1_dir = dir.join("v1_out");
        let mut stream_v1 = InMemoryRecordStream::new(all_records.clone());
        let rep_v1 = pipe_v1.run(&mut stream_v1, &v1_dir).unwrap();
        assert_eq!(rep_v1.kept_docs, 5);
        assert_eq!(rep_v1.shards_written.len(), 2);
        for sp in &rep_v1.shards_written {
            let sr = ShardReader::open(sp).unwrap();
            sr.verify_integrity().unwrap();
        }

        // 3. Zero-disk InMemoryShardSink + failpoint abort on `"ingest.pipeline.emit_shard"`.
        let mut pipe_fp = StreamingIngestPipeline::new(IngestPipelineConfig {
            shard_max_docs: 2,
            ..Default::default()
        })
        .unwrap();
        register_failpoint(
            "ingest.pipeline.emit_shard",
            FailpointAction::Error("simulated_disk_full".to_string()),
        );
        let mut mem_sink = InMemoryShardSink::new();
        let mut stream_fp = InMemoryRecordStream::new(clean_docs);
        let err = pipe_fp.run_with_sink(&mut stream_fp, &mut mem_sink).unwrap_err();
        match err {
            IngestError::Failpoint(msg) => {
                assert!(
                    msg.contains("simulated_disk_full"),
                    "unexpected failpoint message: {msg}"
                );
            }
            other => panic!("expected IngestError::Failpoint, got {other:?}"),
        }
        assert!(mem_sink.emitted_shards.is_empty());

        clear_failpoint("ingest.pipeline.emit_shard");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
