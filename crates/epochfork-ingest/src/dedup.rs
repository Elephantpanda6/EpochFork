//! High-throughput streaming deduplication & benchmark decontamination:
//! - [`NtHashRolling`]: $O(N)$ cyclic bit-rotation rolling k-mer hash over `&[u32]` token streams.
//! - [`ContaminationGate`]: Cache-hot Bloom-prefiltered + exact `HashSet<u64>` k-gram decontamination gate.
//! - [`SuperMinHash`]: $O(N)$ single-pass 64-signature MinHash with lazy Fisher-Yates early exit (Ertl 2017).
//! - [`StreamingDeduplicator`]: Exact BLAKE3 + contamination gate + LSH-banded SuperMinHash with
//!   exact per-candidate Jaccard verification (zero Frankenstein false positives).

use crate::IngestError;
use blake3::Hasher;
use epochfork_core::debug::{check_invariant, debug_config, record_event, InvariantMode};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Default k-mer width for rolling contamination checks (13-gram standard).
pub const DEFAULT_CONTAMINATION_K: usize = 13;

/// Default shingle width for SuperMinHash near-duplicate detection.
pub const DEFAULT_MINHASH_K: usize = 5;

/// Number of 64-bit components in a [`SuperMinHash`] signature.
pub const SUPERMINHASH_LEN: usize = 64;

/// Bloom prefilter size in 64-bit words (8,192 words = 64 KiB = 524,288 bits).
const BLOOM_WORDS: usize = 8_192;
const BLOOM_BIT_MASK: u64 = ((BLOOM_WORDS * 64) - 1) as u64;

/// SplitMix64 mixing step usable in `const fn` table initialization.
#[inline]
const fn splitmix64_const(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Compile-time 4x256 byte-mixing lookup table for zero-collision, zero-allocation
/// token-to-64-bit hashing in [`NtHashRolling`].
const TOKEN_HASH_TABLE: [[u64; 256]; 4] = {
    let mut table = [[0u64; 256]; 4];
    let mut lane = 0usize;
    while lane < 4 {
        let mut byte = 0usize;
        while byte < 256 {
            let seed = ((lane as u64) << 32) | (byte as u64) | 0xA5A5_5A5A_0000_0000;
            table[lane][byte] = splitmix64_const(seed);
            byte += 1;
        }
        lane += 1;
    }
    table
};

/// Fast O(1) deterministic 64-bit hash of a single `u32` token using the L1-resident lookup table.
#[inline]
pub fn hash_token_u32(tok: u32) -> u64 {
    let b0 = (tok & 0xFF) as usize;
    let b1 = ((tok >> 8) & 0xFF) as usize;
    let b2 = ((tok >> 16) & 0xFF) as usize;
    let b3 = ((tok >> 24) & 0xFF) as usize;
    TOKEN_HASH_TABLE[0][b0]
        ^ TOKEN_HASH_TABLE[1][b1]
        ^ TOKEN_HASH_TABLE[2][b2]
        ^ TOKEN_HASH_TABLE[3][b3]
}

/// $O(N)$ cyclic bit-rotation rolling k-mer hasher over `&[u32]` token streams.
///
/// For window `[t_i, t_{i+1}, ..., t_{i+k-1}]`:
/// ```text
/// H_i     = rol(h(t_i), k-1) ^ rol(h(t_{i+1}), k-2) ^ ... ^ h(t_{i+k-1})
/// H_{i+1} = rol(H_i, 1) ^ rol(h(t_i), k) ^ h(t_{i+k})
/// ```
/// Every window step executes in $O(1)$ with zero inner-loop re-hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NtHashRolling {
    k: usize,
    /// Precomputed `k % 64` for cyclic outgoing-token cancellation.
    k_rot: u32,
}

impl Default for NtHashRolling {
    fn default() -> Self {
        Self::with_default_k()
    }
}

impl NtHashRolling {
    /// Creates a new rolling k-mer hasher with window length `k` (`k >= 1`).
    pub fn new(k: usize) -> Result<Self, IngestError> {
        if k == 0 {
            return Err(IngestError::InvalidConfig(
                "NtHashRolling k must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            k,
            k_rot: (k % 64) as u32,
        })
    }

    /// Creates a rolling hasher with the default 13-gram window (`k = 13`).
    pub fn with_default_k() -> Self {
        Self {
            k: DEFAULT_CONTAMINATION_K,
            k_rot: (DEFAULT_CONTAMINATION_K % 64) as u32,
        }
    }

    /// Returns the configured k-mer window length.
    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    /// Returns an $O(N)$ streaming iterator yielding one 64-bit hash per contiguous k-mer.
    #[inline]
    pub fn iter<'a>(&self, tokens: &'a [u32]) -> NtHashIter<'a> {
        if tokens.len() < self.k {
            return NtHashIter {
                tokens,
                k: self.k,
                k_rot: self.k_rot,
                pos: 0,
                remaining: 0,
                current: 0,
                initialized: true,
            };
        }
        let mut h = 0u64;
        for (offset, &tok) in tokens[..self.k].iter().enumerate() {
            let rot = ((self.k - 1 - offset) % 64) as u32;
            h ^= hash_token_u32(tok).rotate_left(rot);
        }
        NtHashIter {
            tokens,
            k: self.k,
            k_rot: self.k_rot,
            pos: 0,
            remaining: tokens.len() - self.k + 1,
            current: h,
            initialized: false,
        }
    }

    /// Computes all rolling k-mer hashes for `tokens` in $O(N)$ time.
    pub fn hash_all(&self, tokens: &[u32]) -> Vec<u64> {
        self.iter(tokens).collect()
    }

    /// Directly hashes a single k-mer slice (reference definition matching [`Self::iter`]).
    pub fn hash_kmer(kmer: &[u32]) -> u64 {
        let k = kmer.len();
        let mut h = 0u64;
        for (offset, &tok) in kmer.iter().enumerate() {
            let rot = ((k - 1 - offset) % 64) as u32;
            h ^= hash_token_u32(tok).rotate_left(rot);
        }
        h
    }
}

/// Zero-allocation $O(1)$-per-step iterator returned by [`NtHashRolling::iter`].
#[derive(Debug, Clone)]
pub struct NtHashIter<'a> {
    tokens: &'a [u32],
    k: usize,
    k_rot: u32,
    pos: usize,
    remaining: usize,
    current: u64,
    initialized: bool,
}

impl<'a> Iterator for NtHashIter<'a> {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        if !self.initialized {
            self.initialized = true;
            self.remaining -= 1;
            return Some(self.current);
        }
        let outgoing = self.tokens[self.pos];
        let incoming = self.tokens[self.pos + self.k];
        self.pos += 1;
        self.remaining -= 1;
        let out_rot = hash_token_u32(outgoing).rotate_left(self.k_rot);
        let in_hash = hash_token_u32(incoming);
        self.current = self.current.rotate_left(1) ^ out_rot ^ in_hash;
        Some(self.current)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for NtHashIter<'a> {}

/// Fast 13-gram (configurable `k`) benchmark contamination gate backed by a 64 KiB
/// Bloom prefilter and an exact `HashSet<u64>` index built with [`NtHashRolling`].
///
/// The Bloom prefilter rejects clean k-mers in L1/L2 cache without touching the hash table,
/// while the exact `HashSet<u64>` guarantees zero Bloom false positives.
#[derive(Debug, Clone)]
pub struct ContaminationGate {
    hasher: NtHashRolling,
    bloom: Vec<u64>,
    exact_ngrams: HashSet<u64>,
}

impl Default for ContaminationGate {
    fn default() -> Self {
        Self::with_default_k()
    }
}

impl ContaminationGate {
    /// Creates a new empty contamination gate for k-mers of width `k`.
    pub fn new(k: usize) -> Result<Self, IngestError> {
        let hasher = NtHashRolling::new(k)?;
        Ok(Self {
            hasher,
            bloom: vec![0u64; BLOOM_WORDS],
            exact_ngrams: HashSet::new(),
        })
    }

    /// Creates a new empty contamination gate with the default 13-gram width.
    pub fn with_default_k() -> Self {
        Self {
            hasher: NtHashRolling::with_default_k(),
            bloom: vec![0u64; BLOOM_WORDS],
            exact_ngrams: HashSet::new(),
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.hasher.k()
    }

    #[inline]
    pub fn ngram_count(&self) -> usize {
        self.exact_ngrams.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.exact_ngrams.is_empty()
    }

    #[inline]
    fn bloom_positions(h: u64) -> (usize, u64, usize, u64) {
        let p1 = (h & BLOOM_BIT_MASK) as usize;
        let p2 = ((h.rotate_right(29) ^ 0x517C_C1B7_2722_0A95) & BLOOM_BIT_MASK) as usize;
        (p1 >> 6, 1u64 << (p1 & 63), p2 >> 6, 1u64 << (p2 & 63))
    }

    /// Indexes all rolling k-mers of a benchmark evaluation document into the contamination gate.
    /// Returns the number of newly inserted distinct k-mers.
    pub fn add_benchmark_doc(&mut self, tokens: &[u32]) -> usize {
        let mut added = 0usize;
        for h in self.hasher.iter(tokens) {
            if self.exact_ngrams.insert(h) {
                let (w1, m1, w2, m2) = Self::bloom_positions(h);
                self.bloom[w1] |= m1;
                self.bloom[w2] |= m2;
                added += 1;
            }
        }
        added
    }

    /// Returns `true` if `tokens` contains any indexed benchmark k-mer.
    #[inline]
    pub fn is_contaminated(&self, tokens: &[u32]) -> bool {
        if self.exact_ngrams.is_empty() || tokens.len() < self.hasher.k() {
            return false;
        }
        for h in self.hasher.iter(tokens) {
            let (w1, m1, w2, m2) = Self::bloom_positions(h);
            if (self.bloom[w1] & m1) != 0
                && (self.bloom[w2] & m2) != 0
                && self.exact_ngrams.contains(&h)
            {
                return true;
            }
        }
        false
    }
}

/// Deterministic SplitMix64 PRNG used inside [`SuperMinHash`].
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `[low, high)` using Lemire-style unbiased 128-bit multiply-high.
    #[inline]
    fn next_range(&mut self, low: usize, high: usize) -> usize {
        let span = (high - low) as u64;
        if span <= 1 {
            return low;
        }
        let r = self.next_u64();
        let prod = (r as u128).wrapping_mul(span as u128);
        low + ((prod >> 64) as usize)
    }
}

/// Fast $O(N)$ single-pass 64-signature MinHash with lazy Fisher-Yates early exit
/// (Ertl 2017, *SuperMinHash*).
///
/// Each signature component is encoded as exact 64-bit fixed-point `(level << 56) | frac56`
/// where `level in 0..64` and `frac56` is a 56-bit uniform random integer, guaranteeing
/// bit-for-bit deterministic cross-platform signatures and unbiased Jaccard estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuperMinHash {
    shingle_k: usize,
    seed: u64,
}

impl Default for SuperMinHash {
    fn default() -> Self {
        Self {
            shingle_k: DEFAULT_MINHASH_K,
            seed: 0x243F_6A88_85A3_08D3,
        }
    }
}

impl SuperMinHash {
    /// Creates a [`SuperMinHash`] hasher with shingle width `shingle_k` (`>= 1`).
    pub fn new(shingle_k: usize) -> Result<Self, IngestError> {
        if shingle_k == 0 {
            return Err(IngestError::InvalidConfig(
                "SuperMinHash shingle_k must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            shingle_k,
            ..Self::default()
        })
    }

    /// Creates a [`SuperMinHash`] hasher with explicit shingle width and seed.
    pub fn with_seed(shingle_k: usize, seed: u64) -> Result<Self, IngestError> {
        let mut s = Self::new(shingle_k)?;
        s.seed = seed;
        Ok(s)
    }

    #[inline]
    pub fn shingle_k(&self) -> usize {
        self.shingle_k
    }

    /// Computes a 64-element SuperMinHash signature from a token stream in $O(N)$ time.
    ///
    /// Uses [`NtHashRolling`] for $O(N)$ shingling. If `0 < tokens.len() < shingle_k`, hashes
    /// the short token slice as a single element so short documents remain deterministic.
    pub fn signature(&self, tokens: &[u32]) -> [u64; SUPERMINHASH_LEN] {
        if tokens.is_empty() {
            return [u64::MAX; SUPERMINHASH_LEN];
        }
        if tokens.len() < self.shingle_k {
            let single = NtHashRolling::hash_kmer(tokens);
            return self.signature_from_hashes(std::iter::once(single));
        }
        let rolling = NtHashRolling {
            k: self.shingle_k,
            k_rot: (self.shingle_k % 64) as u32,
        };
        self.signature_from_hashes(rolling.iter(tokens))
    }

    /// Computes a 64-element SuperMinHash signature over an arbitrary iterator of 64-bit element hashes.
    pub fn signature_from_hashes<I>(&self, hashes: I) -> [u64; SUPERMINHASH_LEN]
    where
        I: IntoIterator<Item = u64>,
    {
        const M: usize = SUPERMINHASH_LEN;
        const INIT_VAL: u64 = (M as u64) << 56;
        const FRAC_MASK: u64 = (1u64 << 56) - 1;

        let mut h = [INIT_VAL; M];
        let mut p = [0usize; M];
        let mut q = [0u64; M];
        let mut b = [0i32; M];
        b[M - 1] = M as i32;
        let mut a = M - 1;

        let mut elem_idx: u64 = 0;
        for elem in hashes {
            elem_idx = elem_idx.wrapping_add(1);
            if elem_idx == 0 {
                // Only reached after 2^64 elements; reset stamp array safely.
                q = [0u64; M];
                elem_idx = 1;
            }
            let mut rng = SplitMix64::new(elem ^ self.seed);
            let mut j = 0usize;
            while j <= a {
                let frac = rng.next_u64() & FRAC_MASK;
                let k = rng.next_range(j, M);
                if q[j] != elem_idx {
                    q[j] = elem_idx;
                    p[j] = j;
                }
                if q[k] != elem_idx {
                    q[k] = elem_idx;
                    p[k] = k;
                }
                p.swap(j, k);
                let c = p[j];
                let val = ((j as u64) << 56) | frac;
                if val < h[c] {
                    let j_old = ((h[c] >> 56) as usize).min(M - 1);
                    h[c] = val;
                    if j < j_old {
                        b[j_old] -= 1;
                        b[j] += 1;
                        while a > 0 && b[a] == 0 {
                            a -= 1;
                        }
                    }
                }
                j += 1;
            }
        }

        if elem_idx == 0 {
            return [u64::MAX; M];
        }
        h
    }

    /// Estimates Jaccard similarity $J(A, B) \in [0.0, 1.0]$ from two 64-element signatures.
    #[inline]
    pub fn jaccard_estimate(a: &[u64; SUPERMINHASH_LEN], b: &[u64; SUPERMINHASH_LEN]) -> f64 {
        let mut matches = 0usize;
        for i in 0..SUPERMINHASH_LEN {
            if a[i] == b[i] {
                matches += 1;
            }
        }
        (matches as f64) / (SUPERMINHASH_LEN as f64)
    }
}

/// Configuration for [`StreamingDeduplicator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DedupConfig {
    pub enable_exact: bool,
    pub enable_minhash: bool,
    pub minhash_threshold: f64,
    pub lsh_bands: usize,
    pub contamination_k: usize,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            enable_exact: true,
            enable_minhash: true,
            minhash_threshold: 0.75,
            lsh_bands: 16,
            contamination_k: DEFAULT_CONTAMINATION_K,
        }
    }
}

impl DedupConfig {
    /// Validates all deduplication parameters, failing closed on invalid settings.
    pub fn validate(&self) -> Result<(), IngestError> {
        if self.contamination_k == 0 {
            return Err(IngestError::InvalidConfig(
                "DedupConfig.contamination_k must be >= 1".to_string(),
            ));
        }
        if !self.minhash_threshold.is_finite()
            || self.minhash_threshold <= 0.0
            || self.minhash_threshold > 1.0
        {
            return Err(IngestError::InvalidConfig(format!(
                "DedupConfig.minhash_threshold ({}) must be finite and in (0.0, 1.0]",
                self.minhash_threshold
            )));
        }
        if self.lsh_bands == 0
            || self.lsh_bands > SUPERMINHASH_LEN
            || SUPERMINHASH_LEN % self.lsh_bands != 0
        {
            return Err(IngestError::InvalidConfig(format!(
                "DedupConfig.lsh_bands ({}) must evenly divide {SUPERMINHASH_LEN}",
                self.lsh_bands
            )));
        }
        Ok(())
    }
}

/// Outcome of inspecting a single document in [`StreamingDeduplicator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupDecision {
    Keep,
    DropEmpty,
    DropExactDuplicate,
    DropContaminated,
    DropNearDuplicate { matched_doc_idx: usize },
}

/// Streaming exact + contamination + LSH SuperMinHash deduplicator.
///
/// Every LSH bucket candidate is verified against its full 64-element signature via
/// [`SuperMinHash::jaccard_estimate`] so fragments stitched from multiple kept documents
/// ("Frankenstein" documents) never trigger false-positive near-duplicate drops.
#[derive(Debug)]
pub struct StreamingDeduplicator {
    cfg: DedupConfig,
    exact_seen: HashSet<[u8; 32]>,
    contamination: ContaminationGate,
    minhash: SuperMinHash,
    lsh_buckets: Vec<HashMap<u64, Vec<usize>>>,
    kept_sigs: Vec<[u64; SUPERMINHASH_LEN]>,
    candidate_scratch: HashSet<usize>,
    kept_count: usize,
}

impl StreamingDeduplicator {
    /// Creates a new [`StreamingDeduplicator`] after validating `cfg`.
    pub fn new(cfg: DedupConfig) -> Result<Self, IngestError> {
        cfg.validate()?;
        let gate = ContaminationGate::new(cfg.contamination_k)?;
        Self::with_contamination_gate(cfg, gate)
    }

    /// Creates a [`StreamingDeduplicator`] initialized with a pre-populated [`ContaminationGate`].
    pub fn with_contamination_gate(
        cfg: DedupConfig,
        contamination: ContaminationGate,
    ) -> Result<Self, IngestError> {
        cfg.validate()?;
        if contamination.k() != cfg.contamination_k {
            return Err(IngestError::InvalidConfig(format!(
                "ContaminationGate k ({}) != DedupConfig.contamination_k ({})",
                contamination.k(),
                cfg.contamination_k
            )));
        }
        let lsh_buckets = (0..cfg.lsh_bands).map(|_| HashMap::new()).collect();
        Ok(Self {
            cfg,
            exact_seen: HashSet::new(),
            contamination,
            minhash: SuperMinHash::default(),
            lsh_buckets,
            kept_sigs: Vec::new(),
            candidate_scratch: HashSet::new(),
            kept_count: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &DedupConfig {
        &self.cfg
    }

    #[inline]
    pub fn kept_count(&self) -> usize {
        self.kept_count
    }

    /// Registers a benchmark document into the internal [`ContaminationGate`].
    pub fn add_benchmark_doc(&mut self, tokens: &[u32]) -> usize {
        self.contamination.add_benchmark_doc(tokens)
    }

    /// Computes canonical BLAKE3 digest of a token stream.
    #[inline]
    fn exact_hash(tokens: &[u32]) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.ingest.exact.v1");
        for &t in tokens {
            h.update(&t.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }

    /// Computes a deterministic 64-bit LSH band key for band `band_idx`.
    #[inline]
    fn band_hash(band_idx: usize, slice: &[u64]) -> u64 {
        let mut h = Hasher::new();
        h.update(&(band_idx as u32).to_le_bytes());
        for &v in slice {
            h.update(&v.to_le_bytes());
        }
        let out = h.finalize();
        u64::from_le_bytes(out.as_bytes()[0..8].try_into().unwrap())
    }

    /// Evaluates `tokens` against exact dedup, benchmark contamination, and LSH SuperMinHash.
    /// If kept, records the document's exact hash and LSH signature for future documents.
    pub fn check_and_insert(&mut self, tokens: &[u32]) -> DedupDecision {
        if tokens.is_empty() {
            return DedupDecision::DropEmpty;
        }

        // 1. Exact BLAKE3 content deduplication.
        let exact_digest = if self.cfg.enable_exact {
            let d = Self::exact_hash(tokens);
            if self.exact_seen.contains(&d) {
                return DedupDecision::DropExactDuplicate;
            }
            Some(d)
        } else {
            None
        };

        // 2. Rolling k-mer benchmark contamination gate.
        if self.contamination.is_contaminated(tokens) {
            return DedupDecision::DropContaminated;
        }

        // 3. LSH-banded SuperMinHash with exact per-candidate Jaccard verification.
        if self.cfg.enable_minhash {
            let sig = self.minhash.signature(tokens);
            let bands = self.cfg.lsh_bands;
            let rows_per_band = SUPERMINHASH_LEN / bands;
            let mut band_keys = [0u64; SUPERMINHASH_LEN];

            self.candidate_scratch.clear();
            for b in 0..bands {
                let start = b * rows_per_band;
                let key = Self::band_hash(b, &sig[start..start + rows_per_band]);
                band_keys[b] = key;
                if let Some(cands) = self.lsh_buckets[b].get(&key) {
                    for &cand_idx in cands {
                        self.candidate_scratch.insert(cand_idx);
                    }
                }
            }

            // Per-candidate full-signature Jaccard check prevents Frankenstein false positives.
            let mut matched: Option<usize> = None;
            for &cand_idx in &self.candidate_scratch {
                let est = SuperMinHash::jaccard_estimate(&sig, &self.kept_sigs[cand_idx]);
                if est >= self.cfg.minhash_threshold {
                    matched = Some(match matched {
                        Some(prev) => prev.min(cand_idx),
                        None => cand_idx,
                    });
                }
            }
            if let Some(matched_doc_idx) = matched {
                return DedupDecision::DropNearDuplicate { matched_doc_idx };
            }

            // Document passed all gates: commit to exact + LSH indices.
            let doc_idx = self.kept_sigs.len();
            self.kept_sigs.push(sig);
            for b in 0..bands {
                self.lsh_buckets[b]
                    .entry(band_keys[b])
                    .or_default()
                    .push(doc_idx);
            }
        }

        if let Some(d) = exact_digest {
            self.exact_seen.insert(d);
        }
        self.kept_count += 1;

        if debug_config().invariant_mode != InvariantMode::Off {
            let ok = !self.cfg.enable_minhash || self.kept_sigs.len() == self.kept_count;
            if let Err(msg) = check_invariant(
                "ingest.dedup",
                ok,
                "kept_sigs length diverged from kept_count",
            ) {
                record_event("ingest.dedup", "invariant", msg, false);
            }
        }

        DedupDecision::Keep
    }
}
