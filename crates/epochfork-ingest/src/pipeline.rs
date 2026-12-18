//! Streaming ingest pipeline combining [`RecordStream`], [`StreamingDeduplicator`],
//! failpoint-guarded shard emission, and pluggable [`ShardSink`] backends (`.epfk` v1 via
//! `epochfork_store::DatasetStore`, `.epfk` v2 via `epochfork_store::v2::write_v2_shard`,
//! or deterministic [`InMemoryShardSink`]).

use crate::dedup::{DedupConfig, DedupDecision, StreamingDeduplicator};
use crate::formats::RecordStream;
use crate::IngestError;
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, InvariantMode,
};
use epochfork_store::v2::{write_v2_shard, V2Document};
use epochfork_store::{
    DatasetStore, DocMeta, IngestOptions, ShardWriteConfig, DEFAULT_BLOCK_TOKENS,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Configuration for [`StreamingIngestPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestPipelineConfig {
    pub output_v2: bool,
    pub shard_max_docs: usize,
    pub zstd_level: i32,
    pub tokenizer_hash: [u8; 32],
    pub dedup: DedupConfig,
}

impl Default for IngestPipelineConfig {
    fn default() -> Self {
        Self {
            output_v2: true,
            shard_max_docs: 100_000,
            zstd_level: 3,
            tokenizer_hash: [0u8; 32],
            dedup: DedupConfig::default(),
        }
    }
}

impl IngestPipelineConfig {
    /// Validates pipeline & deduplication configuration, failing closed on invalid settings.
    pub fn validate(&self) -> Result<(), IngestError> {
        if self.shard_max_docs == 0 {
            return Err(IngestError::InvalidConfig(
                "IngestPipelineConfig.shard_max_docs must be >= 1".to_string(),
            ));
        }
        if self.zstd_level < -131_072 || self.zstd_level > 22 {
            return Err(IngestError::InvalidConfig(format!(
                "IngestPipelineConfig.zstd_level ({}) out of valid range -131072..=22",
                self.zstd_level
            )));
        }
        self.dedup.validate()?;
        Ok(())
    }
}

/// Accounting summary returned by [`StreamingIngestPipeline::run`] and [`StreamingIngestPipeline::run_with_sink`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineReport {
    pub total_seen: u64,
    pub kept_docs: u64,
    pub empty_dropped: u64,
    pub exact_dups_dropped: u64,
    pub near_dups_dropped: u64,
    pub contaminated_dropped: u64,
    pub shards_written: Vec<PathBuf>,
}

impl PipelineReport {
    fn new() -> Self {
        Self {
            total_seen: 0,
            kept_docs: 0,
            empty_dropped: 0,
            exact_dups_dropped: 0,
            near_dups_dropped: 0,
            contaminated_dropped: 0,
            shards_written: Vec::new(),
        }
    }
}

/// Pluggable output sink for emitted shards (enables zero-disk deterministic debugging).
pub trait ShardSink: Send {
    fn emit_shard(
        &mut self,
        shard_index: usize,
        docs: &[V2Document],
        cfg: &IngestPipelineConfig,
    ) -> Result<PathBuf, IngestError>;
}

/// Production filesystem sink writing verified `.epfk` v2 shards via `write_v2_shard`
/// or `.epfk` v1 shards + MVCC view manifests via `epochfork_store::DatasetStore`.
#[derive(Debug, Clone)]
pub struct FsShardSink {
    output_dir: PathBuf,
}

impl FsShardSink {
    pub fn new(output_dir: impl AsRef<Path>) -> Self {
        Self {
            output_dir: output_dir.as_ref().to_path_buf(),
        }
    }

    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }
}

impl ShardSink for FsShardSink {
    fn emit_shard(
        &mut self,
        shard_index: usize,
        docs: &[V2Document],
        cfg: &IngestPipelineConfig,
    ) -> Result<PathBuf, IngestError> {
        if cfg.output_v2 {
            std::fs::create_dir_all(&self.output_dir)?;
            let shard_path = self.output_dir.join(format!("shard_{shard_index:06}.epfk"));
            let _hdr = write_v2_shard(&shard_path, docs, cfg.tokenizer_hash, cfg.zstd_level)?;
            Ok(shard_path)
        } else {
            let store = DatasetStore::open_or_create(&self.output_dir)?;
            let mut tok_hash_16 = [0u8; 16];
            tok_hash_16.copy_from_slice(&cfg.tokenizer_hash[0..16]);
            let v1_docs: Vec<(Vec<u32>, DocMeta)> = docs
                .iter()
                .map(|d| {
                    (
                        d.tokens.clone(),
                        DocMeta {
                            domain_id: d.domain_id,
                            quality_score: d.quality_score,
                            source_hash: d.doc_id,
                        },
                    )
                })
                .collect();
            let opts = IngestOptions {
                shard_max_docs: docs.len().max(1),
                dedup_minhash: false,
                minhash_ngram_k: 5,
                contamination_13gram_hashes: HashSet::new(),
                write_cfg: ShardWriteConfig {
                    block_tokens: DEFAULT_BLOCK_TOKENS,
                    compress_zstd: true,
                    zstd_level: cfg.zstd_level,
                    tokenizer_hash: tok_hash_16,
                },
            };
            let view_name = format!("ingest_shard_{shard_index:06}");
            let rep = store.ingest_tokens(&view_name, &v1_docs, &opts)?;
            let shard_id = rep.shard_ids.into_iter().next().ok_or_else(|| {
                IngestError::Invariant(
                    "DatasetStore::ingest_tokens emitted zero shards for non-empty batch"
                        .to_string(),
                )
            })?;
            Ok(self
                .output_dir
                .join("shards")
                .join(format!("{shard_id}.epfk")))
        }
    }
}

/// Deterministic in-memory mock [`ShardSink`] for zero-disk testing and debugging.
#[derive(Debug, Default, Clone)]
pub struct InMemoryShardSink {
    pub emitted_shards: Vec<Vec<V2Document>>,
}

impl InMemoryShardSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ShardSink for InMemoryShardSink {
    fn emit_shard(
        &mut self,
        shard_index: usize,
        docs: &[V2Document],
        _cfg: &IngestPipelineConfig,
    ) -> Result<PathBuf, IngestError> {
        self.emitted_shards.push(docs.to_vec());
        Ok(PathBuf::from(format!("mem://shard_{shard_index:06}.epfk")))
    }
}

/// End-to-end streaming ingest pipeline: reads from any [`RecordStream`], filters through
/// [`StreamingDeduplicator`], batches up to `shard_max_docs`, checks failpoint
/// `"ingest.pipeline.emit_shard"`, emits verified `.epfk` v1/v2 shards, and records diagnostics.
pub struct StreamingIngestPipeline {
    cfg: IngestPipelineConfig,
    dedup: StreamingDeduplicator,
    next_doc_id: u64,
    next_shard_index: usize,
}

impl StreamingIngestPipeline {
    /// Creates a new [`StreamingIngestPipeline`] after validating `cfg`.
    pub fn new(cfg: IngestPipelineConfig) -> Result<Self, IngestError> {
        cfg.validate()?;
        let dedup = StreamingDeduplicator::new(cfg.dedup.clone())?;
        Ok(Self {
            cfg,
            dedup,
            next_doc_id: 0,
            next_shard_index: 0,
        })
    }

    /// Creates a pipeline with a pre-configured [`StreamingDeduplicator`] (e.g., pre-loaded
    /// with benchmark decontamination n-grams).
    pub fn with_deduplicator(
        cfg: IngestPipelineConfig,
        dedup: StreamingDeduplicator,
    ) -> Result<Self, IngestError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            dedup,
            next_doc_id: 0,
            next_shard_index: 0,
        })
    }

    pub fn config(&self) -> &IngestPipelineConfig {
        &self.cfg
    }

    /// Registers a benchmark evaluation document into the pipeline's contamination gate.
    pub fn add_benchmark_doc(&mut self, tokens: &[u32]) -> usize {
        self.dedup.add_benchmark_doc(tokens)
    }

    /// Runs the streaming pipeline against `stream`, writing verified `.epfk` shards into `output_dir`.
    pub fn run<S: RecordStream>(
        &mut self,
        stream: &mut S,
        output_dir: &Path,
    ) -> Result<PipelineReport, IngestError> {
        let mut sink = FsShardSink::new(output_dir);
        self.run_with_sink(stream, &mut sink)
    }

    /// Runs the streaming pipeline against `stream`, emitting shard batches to a pluggable [`ShardSink`].
    pub fn run_with_sink<S: RecordStream, K: ShardSink>(
        &mut self,
        stream: &mut S,
        sink: &mut K,
    ) -> Result<PipelineReport, IngestError> {
        let mut report = PipelineReport::new();
        let mut batch: Vec<V2Document> =
            Vec::with_capacity(self.cfg.shard_max_docs.min(4096));

        while let Some(rec) = stream.next_record()? {
            report.total_seen += 1;
            if rec.quality_score.is_nan() {
                return Err(IngestError::InvalidRecord(format!(
                    "record {} has NaN quality_score",
                    report.total_seen - 1
                )));
            }

            match self.dedup.check_and_insert(&rec.tokens) {
                DedupDecision::DropEmpty => {
                    report.empty_dropped += 1;
                    continue;
                }
                DedupDecision::DropExactDuplicate => {
                    report.exact_dups_dropped += 1;
                    continue;
                }
                DedupDecision::DropContaminated => {
                    report.contaminated_dropped += 1;
                    continue;
                }
                DedupDecision::DropNearDuplicate { .. } => {
                    report.near_dups_dropped += 1;
                    continue;
                }
                DedupDecision::Keep => {
                    let doc_id = self.next_doc_id;
                    self.next_doc_id += 1;
                    report.kept_docs += 1;
                    batch.push(V2Document {
                        doc_id,
                        tokens: rec.tokens,
                        loss_mask_bits: rec.loss_mask_bits,
                        group_id: rec.group_id,
                        group_role: rec.group_role,
                        media_blobs: rec.media_blobs,
                        domain_id: rec.domain_id,
                        quality_score: rec.quality_score,
                    });
                    if batch.len() >= self.cfg.shard_max_docs {
                        let path = self.flush_batch(&mut batch, sink)?;
                        report.shards_written.push(path);
                    }
                }
            }
        }

        if !batch.is_empty() {
            let path = self.flush_batch(&mut batch, sink)?;
            report.shards_written.push(path);
        }

        if debug_config().invariant_mode != InvariantMode::Off {
            let accounted = report.kept_docs
                + report.empty_dropped
                + report.exact_dups_dropped
                + report.near_dups_dropped
                + report.contaminated_dropped;
            check_invariant(
                "ingest.pipeline",
                accounted == report.total_seen,
                "pipeline document accounting mismatch",
            )
            .map_err(IngestError::Invariant)?;
        }

        record_event(
            "ingest.pipeline",
            "run_complete",
            format!(
                "seen={} kept={} empty={} exact_dup={} near_dup={} contam={} shards={}",
                report.total_seen,
                report.kept_docs,
                report.empty_dropped,
                report.exact_dups_dropped,
                report.near_dups_dropped,
                report.contaminated_dropped,
                report.shards_written.len()
            ),
            true,
        );

        Ok(report)
    }

    fn flush_batch<K: ShardSink>(
        &mut self,
        batch: &mut Vec<V2Document>,
        sink: &mut K,
    ) -> Result<PathBuf, IngestError> {
        if debug_config().invariant_mode != InvariantMode::Off {
            check_invariant(
                "ingest.pipeline",
                !batch.is_empty(),
                "attempted to emit an empty shard batch",
            )
            .map_err(IngestError::Invariant)?;
        }

        check_failpoint("ingest.pipeline.emit_shard").map_err(IngestError::Failpoint)?;

        let shard_idx = self.next_shard_index;
        let doc_count = batch.len();
        let token_count: usize = batch.iter().map(|d| d.tokens.len()).sum();
        let path = sink.emit_shard(shard_idx, batch, &self.cfg)?;
        self.next_shard_index += 1;
        batch.clear();

        record_event(
            "ingest.pipeline",
            "emit_shard",
            format!(
                "shard_idx={} v2={} docs={} tokens={} path={}",
                shard_idx,
                self.cfg.output_v2,
                doc_count,
                token_count,
                path.display()
            ),
            true,
        );
        Ok(path)
    }
}
