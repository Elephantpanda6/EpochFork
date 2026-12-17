//! Content-addressed dataset store, MVCC curriculum views, and SIMD dedup/contamination ingest.

use crate::format::{write_shard, DocMeta, ShardError, ShardReader, ShardWriteConfig};
use blake3::Hasher;
use epochfork_core::{
    atomic_replace, atomic_write_bytes, minhash_tokens, ngram_hashes, unique_temp_path,
    validate_shard_id, validate_view_name, PathSafetyError,
};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

const INITIAL_ACTIVE_IDS_CAP_LIMIT: usize = 1_048_576;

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
    #[error("integrity mismatch: {0}")]
    IntegrityMismatch(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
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

#[inline]
fn canonical_f32_le_bytes(v: f32) -> [u8; 4] {
    let canon = if v == 0.0 {
        0.0f32
    } else if v.is_nan() {
        f32::NAN
    } else {
        v
    };
    canon.to_le_bytes()
}

impl ViewManifest {
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.view.v2");

        // 1-byte presence tag prevents ambiguity between None and Some(...)
        match self.parent_hash {
            Some(p) => {
                h.update(&[1u8]);
                h.update(&p);
            }
            None => {
                h.update(&[0u8]);
            }
        }

        // Length-prefixed shards including merkle_root, doc_count, and token_count
        h.update(&(self.shards.len() as u64).to_le_bytes());
        for s in &self.shards {
            h.update(&(s.shard_id.len() as u64).to_le_bytes());
            h.update(s.shard_id.as_bytes());
            h.update(&s.merkle_root);
            h.update(&s.doc_count.to_le_bytes());
            h.update(&s.token_count.to_le_bytes());
        }

        // Length-prefixed excluded bitmap bytes
        h.update(&(self.excluded_bitmap_bytes.len() as u64).to_le_bytes());
        h.update(&self.excluded_bitmap_bytes);

        // Document counts and canonicalized quality threshold
        h.update(&self.total_raw_docs.to_le_bytes());
        h.update(&self.active_doc_count.to_le_bytes());
        h.update(&canonical_f32_le_bytes(self.min_quality));

        // Length-prefixed deterministically sorted domain_weights with canonicalized floats
        let mut keys: Vec<u16> = self.domain_weights.keys().copied().collect();
        keys.sort_unstable();
        h.update(&(keys.len() as u64).to_le_bytes());
        for k in keys {
            h.update(&k.to_le_bytes());
            h.update(&canonical_f32_le_bytes(self.domain_weights[&k]));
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
    #[serde(default)]
    pub empty_docs_dropped: u64,
    pub total_tokens: u64,
    pub shard_ids: Vec<String>,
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

/// Active, ready-to-read dataset view mapping dense indices `[0, active_doc_count)`
/// onto `(shard_idx, local_doc_id)` with O(log S) lookup.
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
    /// `(global_doc_id, shard_idx, local_doc_id)`, rejecting out-of-bounds indices
    /// and skipping any 0-document shards.
    pub fn resolve(&self, dense_idx: u64) -> Result<(u64, usize, u64), StoreError> {
        let idx = usize::try_from(dense_idx).map_err(|_| {
            StoreError::InvalidArgument(format!(
                "dense_idx {dense_idx} out of bounds (active_doc_count={})",
                self.active_global_ids.len()
            ))
        })?;
        let &global_id = self.active_global_ids.get(idx).ok_or_else(|| {
            StoreError::InvalidArgument(format!(
                "dense_idx {dense_idx} out of bounds (active_doc_count={})",
                self.active_global_ids.len()
            ))
        })?;
        if self.shard_doc_prefixes.is_empty() {
            return Err(StoreError::IntegrityMismatch(
                "opened view has no shards for resolving document".to_string(),
            ));
        }
        let shard_idx = self
            .shard_doc_prefixes
            .partition_point(|&p| p <= global_id)
            .saturating_sub(1);
        if shard_idx >= self.readers.len() {
            return Err(StoreError::IntegrityMismatch(format!(
                "resolved shard_idx {shard_idx} out of bounds (readers={})",
                self.readers.len()
            )));
        }
        let local_id = global_id
            .checked_sub(self.shard_doc_prefixes[shard_idx])
            .ok_or_else(|| {
                StoreError::IntegrityMismatch(format!(
                    "global_id {global_id} precedes shard {shard_idx} prefix {}",
                    self.shard_doc_prefixes[shard_idx]
                ))
            })?;
        Ok((global_id, shard_idx, local_id))
    }

    pub fn read_doc(&self, dense_idx: u64) -> Result<(u64, Vec<u32>, DocMeta), StoreError> {
        let (global_id, shard_idx, local_id) = self.resolve(dense_idx)?;
        let reader = &self.readers[shard_idx];
        let toks = reader.read_doc_tokens(local_id)?;
        let meta = reader.doc_meta(local_id)?;
        Ok((global_id, toks, meta))
    }

    pub fn doc_len(&self, dense_idx: u64) -> Result<u32, StoreError> {
        let (_, shard_idx, local_id) = self.resolve(dense_idx)?;
        Ok(self.readers[shard_idx].doc_len(local_id)?)
    }

    pub fn verify_all_shards(&self) -> Result<(), StoreError> {
        if self.manifest.compute_hash() != self.manifest.view_hash {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{}' manifest view_hash mismatch",
                self.manifest.name
            )));
        }
        if self.readers.len() != self.manifest.shards.len() {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{}' reader count ({}) != manifest shard count ({})",
                self.manifest.name,
                self.readers.len(),
                self.manifest.shards.len()
            )));
        }
        for (r, sref) in self.readers.iter().zip(&self.manifest.shards) {
            if r.merkle_root != sref.merkle_root {
                return Err(StoreError::IntegrityMismatch(format!(
                    "shard '{}' merkle root mismatch",
                    sref.shard_id
                )));
            }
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

    /// Opens an existing dataset store without creating any directories.
    pub fn open_existing(root: impl AsRef<Path>) -> Result<Self, StoreError> {
        let root = root.as_ref().to_path_buf();
        let shards_dir = root.join("shards");
        let views_dir = root.join("views");
        if !shards_dir.is_dir() || !views_dir.is_dir() {
            return Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "dataset store '{}' does not contain existing 'shards' and 'views' directories",
                    root.display()
                ),
            )));
        }
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn shard_path(&self, shard_id: &str) -> Result<PathBuf, StoreError> {
        let valid = validate_shard_id(shard_id)?;
        Ok(self.root.join("shards").join(format!("{valid}.epfk")))
    }

    fn view_path(&self, view_name: &str) -> Result<PathBuf, StoreError> {
        let valid = validate_view_name(view_name)?;
        Ok(self.root.join("views").join(format!("{valid}.cbor")))
    }

    fn open_verified_shard(&self, sref: &ShardRef) -> Result<ShardReader, StoreError> {
        let sp = self.shard_path(&sref.shard_id)?;
        if !sp.exists() {
            return Err(StoreError::ShardNotFound(sref.shard_id.clone()));
        }
        let reader = ShardReader::open(&sp)?;
        if reader.merkle_root != sref.merkle_root {
            return Err(StoreError::IntegrityMismatch(format!(
                "shard '{}' merkle_root does not match manifest",
                sref.shard_id
            )));
        }
        if reader.doc_count() != sref.doc_count {
            return Err(StoreError::IntegrityMismatch(format!(
                "shard '{}' doc_count ({}) != manifest ({})",
                sref.shard_id,
                reader.doc_count(),
                sref.doc_count
            )));
        }
        if reader.header.token_count != sref.token_count {
            return Err(StoreError::IntegrityMismatch(format!(
                "shard '{}' token_count ({}) != manifest ({})",
                sref.shard_id, reader.header.token_count, sref.token_count
            )));
        }
        Ok(reader)
    }

    /// Ingests tokenized documents with optional exact + MinHash near-dedup and 13-gram
    /// eval-contamination stripping, committing content-addressed `.epfk` shards and an MVCC view.
    pub fn ingest_tokens(
        &self,
        view_name: &str,
        docs: &[(Vec<u32>, DocMeta)],
        opts: &IngestOptions,
    ) -> Result<IngestReport, StoreError> {
        validate_view_name(view_name)?;
        if opts.dedup_minhash && opts.minhash_ngram_k == 0 {
            return Err(StoreError::InvalidArgument(
                "minhash_ngram_k must be > 0 when dedup_minhash is enabled".to_string(),
            ));
        }

        let mut exact_seen: HashSet<[u8; 32]> = HashSet::with_capacity(docs.len());
        // LSH banding: 16 bands × 4 rows = 64 MinHash permutations with per-candidate
        // exact MinHash Jaccard verification (>= 0.75) eliminating cross-doc Frankenstein FPs.
        let mut lsh_buckets: [HashMap<u64, Vec<usize>>; 16] = std::array::from_fn(|_| HashMap::new());
        let mut kept_sigs: Vec<[u64; 64]> = Vec::new();
        let mut candidate_hits: HashMap<usize, usize> = HashMap::new();

        let mut kept: Vec<(&[u32], DocMeta)> = Vec::new();
        let mut exact_dups = 0u64;
        let mut near_dups = 0u64;
        let mut contaminated = 0u64;
        let mut empty_docs = 0u64;
        let mut total_tokens = 0u64;

        for (toks, meta) in docs {
            if toks.is_empty() {
                empty_docs += 1;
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

            // 3. MinHash LSH near-dedup via Zig kernel + candidate Jaccard verification (BUG-16)
            if opts.dedup_minhash && toks.len() >= opts.minhash_ngram_k as usize {
                let sig_vec = minhash_tokens(toks, opts.minhash_ngram_k, 64);
                let mut sig = [0u64; 64];
                sig.copy_from_slice(&sig_vec[..64]);
                let mut band_hashes = [0u64; 16];
                candidate_hits.clear();
                for b in 0..16 {
                    let mut bh = Hasher::new();
                    bh.update(&[b as u8]);
                    for r in 0..4 {
                        bh.update(&sig[b * 4 + r].to_le_bytes());
                    }
                    let out = bh.finalize();
                    let val = u64::from_le_bytes(out.as_bytes()[0..8].try_into().unwrap());
                    band_hashes[b] = val;
                    if let Some(cands) = lsh_buckets[b].get(&val) {
                        for &cand_idx in cands {
                            *candidate_hits.entry(cand_idx).or_insert(0) += 1;
                        }
                    }
                }
                let is_near_dup = candidate_hits.iter().any(|(&cand_idx, &hits)| {
                    if hits < 2 {
                        return false;
                    }
                    let cand_sig = &kept_sigs[cand_idx];
                    let eq_count = sig
                        .iter()
                        .zip(cand_sig.iter())
                        .filter(|(a, b)| a == b)
                        .count();
                    // True MinHash Jaccard >= 0.75 (48 / 64 matching permutations)
                    eq_count >= 48
                });
                if is_near_dup {
                    near_dups += 1;
                    continue;
                }
                let new_sig_idx = kept_sigs.len();
                kept_sigs.push(sig);
                for b in 0..16 {
                    lsh_buckets[b]
                        .entry(band_hashes[b])
                        .or_default()
                        .push(new_sig_idx);
                }
            }

            total_tokens += toks.len() as u64;
            kept.push((toks.as_slice(), meta.clone()));
        }

        let mut shard_refs = Vec::new();
        let mut shard_ids = Vec::new();
        let max_per_shard = opts.shard_max_docs.max(1);
        let shard_sentinel = self.root.join("shards").join("ingest.epfk");

        for (chunk_idx, chunk) in kept.chunks(max_per_shard).enumerate() {
            let tmp_path = unique_temp_path(&shard_sentinel, &format!("chunk{chunk_idx}"));
            let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

            let merkle = write_shard(&tmp_path, chunk, &opts.write_cfg)?;
            let shard_id = hex::encode(&merkle[0..16]);
            let final_path = self.shard_path(&shard_id)?;

            if final_path.exists() {
                let existing_healthy = match ShardReader::open(&final_path) {
                    Ok(existing) => {
                        existing.merkle_root == merkle && existing.verify_integrity().is_ok()
                    }
                    Err(_) => false,
                };
                if !existing_healthy {
                    // Heal corrupted/stale existing shard with freshly verified `tmp_path` (BUG-15).
                    atomic_replace(&tmp_path, &final_path)?;
                    tmp_guard.disarm();
                }
                // Otherwise `tmp_guard` deletes `tmp_path` on scope exit.
            } else {
                match atomic_replace(&tmp_path, &final_path) {
                    Ok(()) => tmp_guard.disarm(),
                    Err(err) => {
                        if final_path.exists() {
                            let existing = ShardReader::open(&final_path)?;
                            if existing.merkle_root != merkle {
                                return Err(StoreError::IntegrityMismatch(format!(
                                    "concurrent shard '{shard_id}' collision with mismatched merkle_root"
                                )));
                            }
                            // Identical content-addressed shard committed concurrently; `tmp_guard` cleans up.
                        } else {
                            return Err(StoreError::Io(err));
                        }
                    }
                }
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
            min_quality: f32::NEG_INFINITY,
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
            empty_docs_dropped: empty_docs,
            total_tokens,
            shard_ids,
        })
    }

    fn save_view_manifest(&self, manifest: &ViewManifest) -> Result<(), StoreError> {
        let final_path = self.view_path(&manifest.name)?;
        let mut bytes = Vec::new();
        ciborium::into_writer(manifest, &mut bytes).map_err(|e| StoreError::Cbor(e.to_string()))?;
        atomic_write_bytes(&final_path, &bytes)?;
        Ok(())
    }

    pub fn load_view_manifest(&self, view_name: &str) -> Result<ViewManifest, StoreError> {
        let path = self.view_path(view_name)?;
        if !path.exists() {
            return Err(StoreError::ViewNotFound(view_name.to_string()));
        }
        let bytes = fs::read(&path)?;
        let mut cursor = Cursor::new(&bytes[..]);
        let manifest: ViewManifest =
            ciborium::from_reader(&mut cursor).map_err(|e| StoreError::Cbor(e.to_string()))?;
        if cursor.position() as usize != bytes.len() {
            return Err(StoreError::Cbor(format!(
                "trailing bytes after CBOR view manifest ({} of {} bytes consumed)",
                cursor.position(),
                bytes.len()
            )));
        }
        if manifest.name != view_name {
            return Err(StoreError::IntegrityMismatch(format!(
                "manifest name '{}' does not match requested view '{view_name}'",
                manifest.name
            )));
        }
        if manifest.min_quality.is_nan() {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{view_name}' manifest has NaN min_quality"
            )));
        }
        for (&dom, &w) in &manifest.domain_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(StoreError::IntegrityMismatch(format!(
                    "view '{view_name}' manifest has invalid domain_weight[{dom}] = {w}"
                )));
            }
        }
        let expected_hash = manifest.compute_hash();
        if expected_hash != manifest.view_hash {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{view_name}' manifest hash mismatch"
            )));
        }
        Ok(manifest)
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
        validate_view_name(new_name)?;
        if let Some(q) = min_quality {
            if q.is_nan() {
                return Err(StoreError::InvalidArgument(
                    "min_quality must not be NaN".to_string(),
                ));
            }
        }

        let parent = self.load_view_manifest(parent_name)?;
        let mut excluded: RoaringTreemap = parent
            .excluded_bitmap()?
            .into_iter()
            .filter(|&id| id < parent.total_raw_docs)
            .collect();
        for &doc_id in quarantine_doc_ids {
            if doc_id < parent.total_raw_docs {
                excluded.insert(doc_id);
            }
        }

        let effective_min_q = match min_quality {
            Some(q) => q.max(parent.min_quality),
            None => parent.min_quality,
        };
        let apply_quality_filter = min_quality.is_some() || effective_min_q > parent.min_quality;

        // Always verify every referenced shard's merkle_root, doc_count, token_count, and total_raw_docs.
        let mut global_id = 0u64;
        for sref in &parent.shards {
            let reader = self.open_verified_shard(sref)?;
            let next_global_id = global_id.checked_add(sref.doc_count).ok_or_else(|| {
                StoreError::IntegrityMismatch("parent shard doc_count prefix overflow".to_string())
            })?;
            if apply_quality_filter {
                for local in 0..reader.doc_count() {
                    let doc_gid = global_id + local;
                    if !excluded.contains(doc_gid) {
                        let q = reader.doc_meta(local)?.quality_score;
                        // Negated comparison ensures NaN quality scores are always filtered out.
                        if !(q >= effective_min_q) {
                            excluded.insert(doc_gid);
                        }
                    }
                }
            }
            global_id = next_global_id;
        }
        if global_id != parent.total_raw_docs {
            return Err(StoreError::IntegrityMismatch(format!(
                "sum of parent shard doc_counts ({global_id}) != total_raw_docs ({})",
                parent.total_raw_docs
            )));
        }

        // Defensively ensure all excluded IDs are strictly `< parent.total_raw_docs` before counting.
        let excluded: RoaringTreemap = excluded
            .into_iter()
            .filter(|&id| id < parent.total_raw_docs)
            .collect();
        let mut excluded_bytes = Vec::new();
        excluded.serialize_into(&mut excluded_bytes)?;
        let active_doc_count = parent.total_raw_docs - excluded.len();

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
        if manifest.active_doc_count > manifest.total_raw_docs {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{view_name}' active_doc_count ({}) exceeds total_raw_docs ({})",
                manifest.active_doc_count, manifest.total_raw_docs
            )));
        }
        let excluded = manifest.excluded_bitmap()?;

        let mut readers = Vec::with_capacity(manifest.shards.len());
        let mut shard_doc_prefixes = Vec::with_capacity(manifest.shards.len());
        let mut prefix = 0u64;
        let mut expected_tok_hash: Option<[u8; 16]> = None;
        for sref in &manifest.shards {
            let reader = self.open_verified_shard(sref)?;
            if reader.header.tokenizer_hash != [0u8; 16] {
                if let Some(prev) = expected_tok_hash {
                    if prev != reader.header.tokenizer_hash {
                        return Err(StoreError::IntegrityMismatch(format!(
                            "view '{view_name}' mixes shards with incompatible tokenizer_hash"
                        )));
                    }
                } else {
                    expected_tok_hash = Some(reader.header.tokenizer_hash);
                }
            }
            let next_prefix = prefix.checked_add(sref.doc_count).ok_or_else(|| {
                StoreError::IntegrityMismatch(format!(
                    "view '{view_name}' shard doc_count prefix sum overflow"
                ))
            })?;
            readers.push(Arc::new(reader));
            shard_doc_prefixes.push(prefix);
            prefix = next_prefix;
        }
        if prefix != manifest.total_raw_docs {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{view_name}' sum of shard doc_counts ({prefix}) != total_raw_docs ({})",
                manifest.total_raw_docs
            )));
        }

        let initial_cap = usize::try_from(manifest.active_doc_count)
            .unwrap_or(INITIAL_ACTIVE_IDS_CAP_LIMIT)
            .min(INITIAL_ACTIVE_IDS_CAP_LIMIT);
        let mut active_global_ids = Vec::with_capacity(initial_cap);
        for gid in 0..manifest.total_raw_docs {
            if !excluded.contains(gid) {
                active_global_ids.push(gid);
            }
        }
        if active_global_ids.len() as u64 != manifest.active_doc_count {
            return Err(StoreError::IntegrityMismatch(format!(
                "view '{view_name}' computed active_doc_count ({}) != manifest active_doc_count ({})",
                active_global_ids.len(),
                manifest.active_doc_count
            )));
        }

        Ok(OpenedView {
            manifest,
            readers,
            active_global_ids,
            shard_doc_prefixes,
        })
    }
}
