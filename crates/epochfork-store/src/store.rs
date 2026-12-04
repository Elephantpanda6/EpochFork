//! Content-addressed dataset store, MVCC curriculum views, and SIMD dedup/contamination ingest.

use crate::format::{write_shard, DocMeta, ShardError, ShardReader, ShardWriteConfig};
use blake3::Hasher;
use epochfork_core::{minhash_tokens, ngram_hashes};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("shard error: {0}")]
    Shard(#[from] ShardError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CBOR serialization error: {0}")]
    Cbor(String),
    #[error("view '{0}' not found")]
    ViewNotFound(String),
    #[error("shard '{0}' not found")]
    ShardNotFound(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardRef {
    pub shard_id: String,
    pub merkle_root: [u8; 32],
    pub doc_count: u64,
    pub token_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewManifest {
    pub name: String,
    pub parent_hash: Option<[u8; 32]>,
    pub shards: Vec<ShardRef>,
    /// Serialized `RoaringTreemap` of global doc IDs excluded/quarantined from this view.
    pub excluded_bitmap_bytes: Vec<u8>,
    pub total_raw_docs: u64,
    pub active_doc_count: u64,
    pub min_quality: f32,
    pub domain_weights: HashMap<u16, f32>,
    pub view_hash: [u8; 32],
}

impl ViewManifest {
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.view.v1");
        if let Some(p) = self.parent_hash {
            h.update(&p);
        }
        for s in &self.shards {
            h.update(&s.merkle_root);
        }
        h.update(&self.excluded_bitmap_bytes);
        h.update(&self.min_quality.to_le_bytes());
        let mut keys: Vec<u16> = self.domain_weights.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            h.update(&k.to_le_bytes());
            h.update(&self.domain_weights[&k].to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    pub fn excluded_bitmap(&self) -> Result<RoaringTreemap, StoreError> {
        if self.excluded_bitmap_bytes.is_empty() {
            return Ok(RoaringTreemap::new());
        }
        RoaringTreemap::deserialize_from(&self.excluded_bitmap_bytes[..]).map_err(StoreError::Io)
    }
}

#[derive(Debug, Clone)]
pub struct IngestOptions {
    pub shard_max_docs: usize,
    pub dedup_minhash: bool,
    pub minhash_ngram_k: u32,
    pub contamination_13gram_hashes: HashSet<u64>,
    pub write_cfg: ShardWriteConfig,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            shard_max_docs: 100_000,
            dedup_minhash: true,
            minhash_ngram_k: 5,
            contamination_13gram_hashes: HashSet::new(),
            write_cfg: ShardWriteConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestReport {
    pub view_name: String,
    pub view_hash_hex: String,
    pub total_input_docs: u64,
    pub kept_docs: u64,
    pub exact_dups_dropped: u64,
    pub near_dups_dropped: u64,
    pub contaminated_dropped: u64,
    pub total_tokens: u64,
    pub shard_ids: Vec<String>,
}

/// Active, ready-to-read dataset view mapping dense indices `[0, active_doc_count)`
/// onto `(shard_idx, local_doc_id)` with O(1) lookup.
pub struct OpenedView {
    pub manifest: ViewManifest,
    readers: Vec<Arc<ShardReader>>,
    /// Global doc IDs (across `shards`) included in this view.
    active_global_ids: Vec<u64>,
    /// Prefix sum of raw doc counts across shards for locating `(shard_idx, local_doc_id)`.
    shard_doc_prefixes: Vec<u64>,
}

impl OpenedView {
    pub fn active_doc_count(&self) -> u64 {
        self.active_global_ids.len() as u64
    }

    pub fn view_hash(&self) -> [u8; 32] {
        self.manifest.view_hash
    }

    /// Resolves dense active index `dense_idx` in `[0, active_doc_count)` to
    /// `(global_doc_id, shard_idx, local_doc_id)`.
    pub fn resolve(&self, dense_idx: u64) -> (u64, usize, u64) {
        let global_id = self.active_global_ids[dense_idx as usize];
        let shard_idx = match self.shard_doc_prefixes.binary_search(&global_id) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        let local_id = global_id - self.shard_doc_prefixes[shard_idx];
        (global_id, shard_idx, local_id)
    }

    pub fn read_doc(&self, dense_idx: u64) -> Result<(u64, Vec<u32>, DocMeta), StoreError> {
        let (global_id, shard_idx, local_id) = self.resolve(dense_idx);
        let reader = &self.readers[shard_idx];
        let toks = reader.read_doc_tokens(local_id)?;
        let meta = reader.doc_meta(local_id)?;
        Ok((global_id, toks, meta))
    }

    pub fn doc_len(&self, dense_idx: u64) -> Result<u32, StoreError> {
        let (_, shard_idx, local_id) = self.resolve(dense_idx);
        Ok(self.readers[shard_idx].doc_len(local_id)?)
    }

    pub fn verify_all_shards(&self) -> Result<(), StoreError> {
        for r in &self.readers {
            r.verify_integrity()?;
        }
        Ok(())
    }
}

pub struct DatasetStore {
    root: PathBuf,
}

impl DatasetStore {
    pub fn open_or_create(root: impl AsRef<Path>) -> Result<Self, StoreError> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(root.join("shards"))?;
        fs::create_dir_all(root.join("views"))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn shard_path(&self, shard_id: &str) -> PathBuf {
        self.root.join("shards").join(format!("{shard_id}.epfk"))
    }

    fn view_path(&self, view_name: &str) -> PathBuf {
        let safe = view_name.replace(['/', '\\', ':'], "_");
        self.root.join("views").join(format!("{safe}.cbor"))
    }

    /// Ingests tokenized documents with optional exact + MinHash near-dedup and 13-gram
    /// eval-contamination stripping, committing content-addressed `.epfk` shards and an MVCC view.
    pub fn ingest_tokens(
        &self,
        view_name: &str,
        docs: &[(Vec<u32>, DocMeta)],
        opts: &IngestOptions,
    ) -> Result<IngestReport, StoreError> {
        let mut exact_seen: HashSet<[u8; 32]> = HashSet::with_capacity(docs.len());
        // LSH banding: 16 bands × 4 rows = 64 MinHash permutations (Jaccard ~0.75+ catch)
        let mut lsh_buckets: [HashSet<u64>; 16] = std::array::from_fn(|_| HashSet::new());

        let mut kept: Vec<(&[u32], DocMeta)> = Vec::new();
        let mut exact_dups = 0u64;
        let mut near_dups = 0u64;
        let mut contaminated = 0u64;
        let mut total_tokens = 0u64;

        for (toks, meta) in docs {
            if toks.is_empty() {
                continue;
            }
            // 1. Exact content hash dedup
            let mut h = Hasher::new();
            for &t in toks {
                h.update(&t.to_le_bytes());
            }
            let digest = *h.finalize().as_bytes();
            if !exact_seen.insert(digest) {
                exact_dups += 1;
                continue;
            }

            // 2. 13-gram benchmark contamination filter
            if !opts.contamination_13gram_hashes.is_empty() && toks.len() >= 13 {
                let ngrams = ngram_hashes(toks, 13);
                if ngrams
                    .iter()
                    .any(|g| opts.contamination_13gram_hashes.contains(g))
                {
                    contaminated += 1;
                    continue;
                }
            }

            // 3. MinHash LSH near-dedup via Zig kernel
            if opts.dedup_minhash && toks.len() >= opts.minhash_ngram_k as usize {
                let sig = minhash_tokens(toks, opts.minhash_ngram_k, 64);
                let mut band_hashes = [0u64; 16];
                let mut matched_bands = 0usize;
                for b in 0..16 {
                    let mut bh = Hasher::new();
                    bh.update(&[b as u8]);
                    for r in 0..4 {
                        bh.update(&sig[b * 4 + r].to_le_bytes());
                    }
                    let out = bh.finalize();
                    let val = u64::from_le_bytes(out.as_bytes()[0..8].try_into().unwrap());
                    band_hashes[b] = val;
                    if lsh_buckets[b].contains(&val) {
                        matched_bands += 1;
                    }
                }
                if matched_bands >= 2 {
                    near_dups += 1;
                    continue;
                }
                for b in 0..16 {
                    lsh_buckets[b].insert(band_hashes[b]);
                }
            }

            total_tokens += toks.len() as u64;
            kept.push((toks.as_slice(), meta.clone()));
        }

        let mut shard_refs = Vec::new();
        let mut shard_ids = Vec::new();
        let max_per_shard = opts.shard_max_docs.max(1);

        for (chunk_idx, chunk) in kept.chunks(max_per_shard).enumerate() {
            let tmp_path = self
                .root
                .join("shards")
                .join(format!("_ingest_{}_{chunk_idx}.tmp", std::process::id()));
            let merkle = write_shard(&tmp_path, chunk, &opts.write_cfg)?;
            let shard_id = hex::encode(&merkle[0..16]);
            let final_path = self.shard_path(&shard_id);
            if final_path.exists() {
                let _ = fs::remove_file(&tmp_path);
            } else {
                fs::rename(&tmp_path, &final_path)?;
            }
            let tok_sum: u64 = chunk.iter().map(|(t, _)| t.len() as u64).sum();
            shard_refs.push(ShardRef {
                shard_id: shard_id.clone(),
                merkle_root: merkle,
                doc_count: chunk.len() as u64,
                token_count: tok_sum,
            });
            shard_ids.push(shard_id);
        }

        let mut manifest = ViewManifest {
            name: view_name.to_string(),
            parent_hash: None,
            shards: shard_refs,
            excluded_bitmap_bytes: Vec::new(),
            total_raw_docs: kept.len() as u64,
            active_doc_count: kept.len() as u64,
            min_quality: 0.0,
            domain_weights: HashMap::new(),
            view_hash: [0u8; 32],
        };
        manifest.view_hash = manifest.compute_hash();
        self.save_view_manifest(&manifest)?;

        Ok(IngestReport {
            view_name: view_name.to_string(),
            view_hash_hex: hex::encode(manifest.view_hash),
            total_input_docs: docs.len() as u64,
            kept_docs: kept.len() as u64,
            exact_dups_dropped: exact_dups,
            near_dups_dropped: near_dups,
            contaminated_dropped: contaminated,
            total_tokens,
            shard_ids,
        })
    }

    fn save_view_manifest(&self, manifest: &ViewManifest) -> Result<(), StoreError> {
        let mut bytes = Vec::new();
        ciborium::into_writer(manifest, &mut bytes).map_err(|e| StoreError::Cbor(e.to_string()))?;
        let final_path = self.view_path(&manifest.name);
        let tmp_path = final_path.with_extension("cbor.tmp");
        fs::write(&tmp_path, &bytes)?;
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    pub fn load_view_manifest(&self, view_name: &str) -> Result<ViewManifest, StoreError> {
        let path = self.view_path(view_name);
        if !path.exists() {
            return Err(StoreError::ViewNotFound(view_name.to_string()));
        }
        let bytes = fs::read(&path)?;
        ciborium::from_reader(&bytes[..]).map_err(|e| StoreError::Cbor(e.to_string()))
    }

    /// Creates a zero-copy MVCC child view that quarantines specified global doc IDs
    /// and/or enforces a stricter `min_quality` threshold — zero `.epfk` bytes copied.
    pub fn create_derived_view(
        &self,
        parent_name: &str,
        new_name: &str,
        quarantine_doc_ids: &[u64],
        min_quality: Option<f32>,
    ) -> Result<ViewManifest, StoreError> {
        let parent = self.load_view_manifest(parent_name)?;
        let mut excluded = parent.excluded_bitmap()?;
        for &doc_id in quarantine_doc_ids {
            if doc_id < parent.total_raw_docs {
                excluded.insert(doc_id);
            }
        }

        let effective_min_q = min_quality.unwrap_or(parent.min_quality).max(parent.min_quality);
        if effective_min_q > parent.min_quality {
            let mut global_id = 0u64;
            for sref in &parent.shards {
                let reader = ShardReader::open(&self.shard_path(&sref.shard_id))?;
                for local in 0..reader.doc_count() {
                    if !excluded.contains(global_id)
                        && reader.doc_meta(local)?.quality_score < effective_min_q
                    {
                        excluded.insert(global_id);
                    }
                    global_id += 1;
                }
            }
        }

        let mut excluded_bytes = Vec::new();
        excluded.serialize_into(&mut excluded_bytes)?;
        let active_doc_count = parent.total_raw_docs.saturating_sub(excluded.len());

        let mut child = ViewManifest {
            name: new_name.to_string(),
            parent_hash: Some(parent.view_hash),
            shards: parent.shards,
            excluded_bitmap_bytes: excluded_bytes,
            total_raw_docs: parent.total_raw_docs,
            active_doc_count,
            min_quality: effective_min_q,
            domain_weights: parent.domain_weights,
            view_hash: [0u8; 32],
        };
        child.view_hash = child.compute_hash();
        self.save_view_manifest(&child)?;
        Ok(child)
    }

    pub fn open_view(&self, view_name: &str) -> Result<OpenedView, StoreError> {
        let manifest = self.load_view_manifest(view_name)?;
        let excluded = manifest.excluded_bitmap()?;
        let mut readers = Vec::with_capacity(manifest.shards.len());
        let mut shard_doc_prefixes = Vec::with_capacity(manifest.shards.len());
        let mut prefix = 0u64;
        for sref in &manifest.shards {
            let sp = self.shard_path(&sref.shard_id);
            if !sp.exists() {
                return Err(StoreError::ShardNotFound(sref.shard_id.clone()));
            }
            readers.push(Arc::new(ShardReader::open(&sp)?));
            shard_doc_prefixes.push(prefix);
            prefix += sref.doc_count;
        }

        let mut active_global_ids = Vec::with_capacity(manifest.active_doc_count as usize);
        for gid in 0..manifest.total_raw_docs {
            if !excluded.contains(gid) {
                active_global_ids.push(gid);
            }
        }

        Ok(OpenedView {
            manifest,
            readers,
            active_global_ids,
            shard_doc_prefixes,
        })
    }
}
