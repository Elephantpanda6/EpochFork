//! Live zero-rewind multi-domain curriculum mixer with Roaring quarantine skip-sets,
//! step-based annealing schedules, CBOR resumable cursors, and pluggable test mocks.

use crate::quarantine::{
    QuarantineError, QuarantineSkipSet, DOMAIN_DOC_KEY_TAG,
};
use crate::schedule::{AnnealingSchedule, ScheduleError};
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use epochfork_core::{
    DomainCursorState, DomainStreamSpec, FastFeistelPermutation, HierarchicalWeightedPrp,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Exact Philox constants matching `epochfork_core::prp::HierarchicalWeightedPrp`.
const PHILOX_M0: u64 = 0xD251_1F53_9E37_79B9;
const PHILOX_M1: u64 = 0xCD9E_8D57_BF58_476D;
const DOMAIN_SEED_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

/// Default upper bound on consecutive quarantine skips in a single `next_doc()` call.
pub const DEFAULT_MAX_CONSECUTIVE_SKIPS: u64 = 1_000_000;

/// Failpoint name evaluated at the entry of `LiveCurriculumMixer::next_doc`.
pub const FAILPOINT_MIXER_NEXT: &str = "curriculum.mixer.next";

/// Failpoint name evaluated at the entry of `LiveCurriculumMixer::apply_weights`.
pub const FAILPOINT_MIXER_REWEIGHT: &str = "curriculum.mixer.reweight";

const WEIGHT_CHANGE_EPSILON: f64 = 1e-12;
const CURSOR_HASH_DOMAIN: &[u8] = b"epochfork.curriculum.cursor.v1";

/// Errors produced by [`CurriculumConfig`], [`CurriculumCursor`], and [`LiveCurriculumMixer`].
#[derive(Debug, Error)]
pub enum CurriculumError {
    #[error("invalid curriculum config: {0}")]
    InvalidConfig(String),

    #[error("invalid annealing schedule: {0}")]
    Schedule(#[from] ScheduleError),

    #[error("quarantine error: {0}")]
    Quarantine(#[from] QuarantineError),

    #[error("hierarchical PRP error: {0}")]
    Prp(String),

    #[error("unknown domain_id {0}")]
    UnknownDomain(u16),

    #[error("invalid weight {weight} for domain {domain_id}")]
    InvalidWeight { domain_id: u16, weight: f64 },

    #[error("sum of active domain weights must be finite and > 0")]
    NonPositiveWeightSum,

    #[error("all documents in positive-weight domains are quarantined (or skip limit reached)")]
    AllDocsQuarantined,

    #[error("cursor mismatch: {0}")]
    CursorMismatch(String),

    #[error("quarantine hash mismatch: cursor expects {expected}, got {actual}")]
    QuarantineHashMismatch { expected: String, actual: String },

    #[error("CBOR serialization error: {0}")]
    CborEncode(String),

    #[error("CBOR deserialization error: {0}")]
    CborDecode(String),

    #[error("injected failpoint error: {0}")]
    Failpoint(String),

    #[error("invariant violation: {0}")]
    InvariantViolation(String),
}

/// Configuration for a [`LiveCurriculumMixer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumConfig {
    /// Content-addressed BLAKE3 hash of the active dataset view.
    pub view_hash: [u8; 32],
    /// Deterministic global shuffle seed.
    pub seed: u64,
    /// Per-domain document counts and initial sampling weights.
    pub domains: Vec<DomainStreamSpec>,
    /// Optional step-indexed curriculum annealing schedule.
    #[serde(default)]
    pub schedule: Option<AnnealingSchedule>,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        Self {
            view_hash: [0u8; 32],
            seed: 0,
            domains: vec![DomainStreamSpec {
                domain_id: 0,
                doc_count: 1,
                weight: 1.0,
            }],
            schedule: None,
        }
    }
}

impl CurriculumConfig {
    /// Validates all domain specifications, weight sums, global ID capacity, and
    /// optional annealing schedule invariants.
    pub fn validate(&self) -> Result<(), CurriculumError> {
        if self.domains.is_empty() {
            return Err(CurriculumError::InvalidConfig(
                "domains must not be empty".into(),
            ));
        }

        let mut seen = BTreeSet::new();
        let mut active_weight_sum = 0.0f64;
        let mut active_count = 0usize;
        let mut total_docs: u64 = 0;

        for sp in &self.domains {
            if !seen.insert(sp.domain_id) {
                return Err(CurriculumError::InvalidConfig(format!(
                    "duplicate domain_id {}",
                    sp.domain_id
                )));
            }
            if !sp.weight.is_finite() || sp.weight < 0.0 {
                return Err(CurriculumError::InvalidWeight {
                    domain_id: sp.domain_id,
                    weight: sp.weight,
                });
            }
            total_docs = total_docs.checked_add(sp.doc_count).ok_or_else(|| {
                CurriculumError::InvalidConfig("total doc_count overflows u64".into())
            })?;
            if total_docs >= DOMAIN_DOC_KEY_TAG {
                return Err(CurriculumError::InvalidConfig(
                    "total doc_count exceeds 63-bit global document ID address space".into(),
                ));
            }
            if sp.doc_count > 0 {
                active_count += 1;
                active_weight_sum += sp.weight;
            }
        }

        if active_count == 0 {
            return Err(CurriculumError::InvalidConfig(
                "at least one domain must have doc_count > 0".into(),
            ));
        }
        if !active_weight_sum.is_finite() || active_weight_sum <= 0.0 {
            return Err(CurriculumError::NonPositiveWeightSum);
        }

        if let Some(sched) = &self.schedule {
            sched.validate()?;
            for dom_id in sched.referenced_domains() {
                if !seen.contains(&dom_id) {
                    return Err(CurriculumError::InvalidConfig(format!(
                        "schedule references unknown domain_id {dom_id}"
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Deterministic document draw returned by [`LiveCurriculumMixer::next_doc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurriculumDraw {
    /// Domain identifier selected for this draw.
    pub domain_id: u16,
    /// Domain-local physical document index in `[0, domain.doc_count)`.
    pub local_doc_id: u64,
    /// Flat global document ID (`domain_offset + local_doc_id`).
    pub global_doc_id: u64,
}

/// Canonical CBOR-serializable cursor capturing exact multi-domain curriculum state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurriculumCursor {
    pub view_hash: [u8; 32],
    pub seed: u64,
    pub mix_version: u32,
    pub step: u64,
    pub global_draws: u64,
    pub domain_cursors: Vec<DomainCursorState>,
    pub quarantine_hash: [u8; 32],
    /// Exact active `(domain_id, weight)` snapshot for bit-exact resume across manual
    /// `apply_weights` calls as well as scheduled annealing.
    #[serde(default)]
    pub active_weights: Vec<(u16, f64)>,
    /// Cumulative count of quarantined documents skipped prior to this cursor.
    #[serde(default)]
    pub skipped_quarantined_docs: u64,
}

impl CurriculumCursor {
    /// Serializes this cursor to canonical CBOR bytes.
    pub fn to_cbor(&self) -> Result<Vec<u8>, CurriculumError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf)
            .map_err(|e| CurriculumError::CborEncode(e.to_string()))?;
        Ok(buf)
    }

    /// Deserializes a cursor from CBOR bytes, rejecting any trailing bytes.
    pub fn from_cbor(bytes: &[u8]) -> Result<Self, CurriculumError> {
        let mut rdr = bytes;
        let cursor: Self = ciborium::from_reader(&mut rdr)
            .map_err(|e| CurriculumError::CborDecode(e.to_string()))?;
        if !rdr.is_empty() {
            return Err(CurriculumError::CborDecode(format!(
                "unexpected {} trailing bytes after CBOR cursor",
                rdr.len()
            )));
        }
        Ok(cursor)
    }

    /// Computes a domain-separated BLAKE3 digest of this cursor's CBOR representation.
    pub fn blake3_hash(&self) -> Result<[u8; 32], CurriculumError> {
        let bytes = self.to_cbor()?;
        let mut h = blake3::Hasher::new();
        h.update(CURSOR_HASH_DOMAIN);
        h.update(&bytes);
        Ok(*h.finalize().as_bytes())
    }

    /// Computes the lowercase hex BLAKE3 digest of this cursor.
    pub fn blake3_hex(&self) -> Result<String, CurriculumError> {
        Ok(hex::encode(self.blake3_hash()?))
    }
}

/// Pluggable curriculum document stream interface supporting both [`LiveCurriculumMixer`]
/// and deterministic in-memory [`MockCurriculumSource`] backends.
pub trait CurriculumSource {
    fn next_doc(&mut self) -> Result<CurriculumDraw, CurriculumError>;
    fn apply_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError>;
    fn apply_step_schedule(&mut self, step: u64) -> Result<u32, CurriculumError>;
    fn quarantine_docs(&mut self, doc_ids: &[u64]) -> usize;
    fn cursor(&self) -> CurriculumCursor;
}

/// Internal O(1)-resumable hierarchical PRP state bit-for-bit identical to
/// `epochfork_core::HierarchicalWeightedPrp`, used when restoring directly from a
/// [`CurriculumCursor`] without replaying `global_draws`.
#[derive(Debug, Clone)]
struct RestoredPrpEngine {
    view_hash: [u8; 32],
    seed: u64,
    mix_version: u32,
    domains: Vec<DomainStreamSpec>,
    cursors: Vec<DomainCursorState>,
    perms: Vec<FastFeistelPermutation>,
    cumulative_weights: Vec<f64>,
    global_draw: u64,
}

impl RestoredPrpEngine {
    fn from_state(
        view_hash: [u8; 32],
        seed: u64,
        mix_version: u32,
        global_draw: u64,
        domains: Vec<DomainStreamSpec>,
        cursors: Vec<DomainCursorState>,
    ) -> Result<Self, CurriculumError> {
        let cumulative_weights = build_cdf(&domains)?;
        let mut perms = Vec::with_capacity(domains.len());
        for (spec, cur) in domains.iter().zip(cursors.iter()) {
            let domain_seed = seed ^ ((spec.domain_id as u64).wrapping_mul(DOMAIN_SEED_MUL));
            perms.push(FastFeistelPermutation::new(
                spec.doc_count,
                &view_hash,
                cur.epoch,
                domain_seed,
            ));
        }
        Ok(Self {
            view_hash,
            seed,
            mix_version,
            domains,
            cursors,
            perms,
            cumulative_weights,
            global_draw,
        })
    }

    fn mix_version(&self) -> u32 {
        self.mix_version
    }

    fn cursor_states(&self) -> &[DomainCursorState] {
        &self.cursors
    }

    fn update_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError> {
        let mut updated = self.domains.clone();
        for &(dom_id, w) in new_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(CurriculumError::InvalidWeight {
                    domain_id: dom_id,
                    weight: w,
                });
            }
            if let Some(d) = updated.iter_mut().find(|d| d.domain_id == dom_id) {
                d.weight = w;
            }
        }
        let cdf = build_cdf(&updated)?;
        self.domains = updated;
        self.cumulative_weights = cdf;
        self.mix_version = self.mix_version.saturating_add(1);
        record_event(
            "prp",
            "update_weights",
            format!("mix_version={}", self.mix_version),
            true,
        );
        Ok(self.mix_version)
    }

    fn next_doc(&mut self) -> Result<(u16, u64), CurriculumError> {
        let draw_idx = self.global_draw;
        self.global_draw = self.global_draw.wrapping_add(1);

        let mut z = draw_idx
            .wrapping_add(self.seed)
            .wrapping_add((self.mix_version as u64).wrapping_mul(PHILOX_M1));
        z = (z ^ (z >> 30)).wrapping_mul(PHILOX_M0);
        z = (z ^ (z >> 27)).wrapping_mul(PHILOX_M1);
        z ^= z >> 31;
        let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));

        let slot = match self
            .cumulative_weights
            .binary_search_by(|w| w.partial_cmp(&u).unwrap_or(std::cmp::Ordering::Less))
        {
            Ok(i) | Err(i) => i.min(self.domains.len() - 1),
        };

        let cur = &mut self.cursors[slot];
        let spec = &self.domains[slot];
        if cur.position >= spec.doc_count {
            cur.epoch = cur.epoch.saturating_add(1);
            cur.position = 0;
            let domain_seed =
                self.seed ^ ((spec.domain_id as u64).wrapping_mul(DOMAIN_SEED_MUL));
            self.perms[slot] =
                FastFeistelPermutation::new(spec.doc_count, &self.view_hash, cur.epoch, domain_seed);
        }

        let phys = self.perms[slot].permute(cur.position);
        cur.position += 1;
        check_invariant(
            "prp",
            phys < spec.doc_count,
            "permuted domain physical index out of range",
        )
        .map_err(CurriculumError::InvariantViolation)?;
        Ok((spec.domain_id, phys))
    }
}

fn build_cdf(domains: &[DomainStreamSpec]) -> Result<Vec<f64>, CurriculumError> {
    let total: f64 = domains.iter().map(|d| d.weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(CurriculumError::NonPositiveWeightSum);
    }
    let mut cdf = Vec::with_capacity(domains.len());
    let mut acc = 0.0f64;
    for (i, d) in domains.iter().enumerate() {
        acc += d.weight / total;
        if i + 1 == domains.len() {
            cdf.push(1.0);
        } else {
            cdf.push(acc);
        }
    }
    Ok(cdf)
}

#[derive(Debug, Clone)]
enum MixerEngine {
    Live(HierarchicalWeightedPrp),
    Restored(RestoredPrpEngine),
}

impl MixerEngine {
    fn mix_version(&self) -> u32 {
        match self {
            Self::Live(prp) => prp.mix_version(),
            Self::Restored(r) => r.mix_version(),
        }
    }

    fn cursor_states(&self) -> &[DomainCursorState] {
        match self {
            Self::Live(prp) => prp.cursor_states(),
            Self::Restored(r) => r.cursor_states(),
        }
    }

    fn update_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError> {
        match self {
            Self::Live(prp) => prp
                .update_weights(new_weights)
                .map_err(CurriculumError::Prp),
            Self::Restored(r) => r.update_weights(new_weights),
        }
    }

    fn next_doc(&mut self) -> Result<(u16, u64), CurriculumError> {
        match self {
            Self::Live(prp) => prp.next_doc().map_err(CurriculumError::Prp),
            Self::Restored(r) => r.next_doc(),
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveDomainMeta {
    domain_id: u16,
    doc_count: u64,
    global_offset: u64,
}

/// Live zero-rewind multi-domain curriculum mixer combining:
/// - [`epochfork_core::HierarchicalWeightedPrp`] for independent per-domain bijective shuffling
/// - [`QuarantineSkipSet`] for O(1) zero-rewind document quarantine filtering
/// - Optional [`AnnealingSchedule`] for smooth step-indexed weight transitions
/// - Deterministic CBOR [`CurriculumCursor`] save/restore
#[derive(Debug, Clone)]
pub struct LiveCurriculumMixer {
    config: CurriculumConfig,
    engine: MixerEngine,
    quarantine: QuarantineSkipSet,
    schedule: Option<AnnealingSchedule>,
    known_domains: BTreeSet<u16>,
    active_meta: Vec<ActiveDomainMeta>,
    active_slot_by_id: BTreeMap<u16, usize>,
    active_weights: Vec<(u16, f64)>,
    total_active_docs: u64,
    step: u64,
    global_draws: u64,
    skipped_quarantined_docs: u64,
    max_consecutive_skips: u64,
}

impl LiveCurriculumMixer {
    /// Constructs a new mixer from `cfg` and an initial `quarantine` skip-set.
    pub fn new(
        cfg: CurriculumConfig,
        quarantine: QuarantineSkipSet,
    ) -> Result<Self, CurriculumError> {
        cfg.validate()?;
        let prp = HierarchicalWeightedPrp::new(cfg.view_hash, cfg.seed, cfg.domains.clone())
            .map_err(CurriculumError::Prp)?;

        let (known_domains, active_meta, active_slot_by_id, active_weights, total_active_docs) =
            build_domain_metadata(&cfg.domains);
        let schedule = cfg.schedule.clone();

        record_event(
            "curriculum",
            "new",
            format!(
                "domains={} total_docs={} quarantined={}",
                active_meta.len(),
                total_active_docs,
                quarantine.len()
            ),
            true,
        );

        Ok(Self {
            config: cfg,
            engine: MixerEngine::Live(prp),
            quarantine,
            schedule,
            known_domains,
            active_meta,
            active_slot_by_id,
            active_weights,
            total_active_docs,
            step: 0,
            global_draws: 0,
            skipped_quarantined_docs: 0,
            max_consecutive_skips: DEFAULT_MAX_CONSECUTIVE_SKIPS,
        })
    }

    /// Restores a mixer deterministically from `(cfg, cursor, quarantine)` in O(num_domains)
    /// time without replaying `global_draws`. Verifies `view_hash`, `seed`, domain cursor
    /// layout, and `quarantine_hash` strictly.
    pub fn from_cursor(
        cfg: CurriculumConfig,
        cursor: CurriculumCursor,
        quarantine: QuarantineSkipSet,
    ) -> Result<Self, CurriculumError> {
        Self::from_cursor_inner(cfg, cursor, quarantine, true)
    }

    /// Restores a mixer from `cursor` while explicitly allowing a modified `quarantine`
    /// skip-set (e.g., adding newly discovered poisoned documents on resume without
    /// rewinding any domain cursor).
    pub fn from_cursor_with_quarantine_override(
        cfg: CurriculumConfig,
        cursor: CurriculumCursor,
        quarantine: QuarantineSkipSet,
    ) -> Result<Self, CurriculumError> {
        Self::from_cursor_inner(cfg, cursor, quarantine, false)
    }

    fn from_cursor_inner(
        cfg: CurriculumConfig,
        cursor: CurriculumCursor,
        quarantine: QuarantineSkipSet,
        verify_quarantine_hash: bool,
    ) -> Result<Self, CurriculumError> {
        cfg.validate()?;

        if cursor.view_hash != cfg.view_hash {
            return Err(CurriculumError::CursorMismatch(
                "cursor view_hash does not match config view_hash".into(),
            ));
        }
        if cursor.seed != cfg.seed {
            return Err(CurriculumError::CursorMismatch(format!(
                "cursor seed {} does not match config seed {}",
                cursor.seed, cfg.seed
            )));
        }
        if verify_quarantine_hash {
            let actual_hash = quarantine.blake3_hash();
            if cursor.quarantine_hash != actual_hash {
                return Err(CurriculumError::QuarantineHashMismatch {
                    expected: hex::encode(cursor.quarantine_hash),
                    actual: hex::encode(actual_hash),
                });
            }
        }

        let (known_domains, active_meta, active_slot_by_id, mut active_weights, total_active_docs) =
            build_domain_metadata(&cfg.domains);

        // Determine weights to restore into the engine.
        let mut active_specs: Vec<DomainStreamSpec> = cfg
            .domains
            .iter()
            .filter(|d| d.doc_count > 0)
            .cloned()
            .collect();

        if !cursor.active_weights.is_empty() {
            apply_weight_overrides(&mut active_specs, &mut active_weights, &cursor.active_weights)?;
        } else if cursor.mix_version > 0 {
            if let Some(sched) = &cfg.schedule {
                let eval = sched.evaluate(cursor.step);
                apply_weight_overrides(&mut active_specs, &mut active_weights, &eval)?;
            }
        }

        if cursor.domain_cursors.len() != active_specs.len() {
            return Err(CurriculumError::CursorMismatch(format!(
                "cursor has {} domain cursors, expected {}",
                cursor.domain_cursors.len(),
                active_specs.len()
            )));
        }

        let mut cursor_map: BTreeMap<u16, DomainCursorState> = BTreeMap::new();
        for dc in &cursor.domain_cursors {
            if cursor_map.insert(dc.domain_id, dc.clone()).is_some() {
                return Err(CurriculumError::CursorMismatch(format!(
                    "duplicate domain_id {} in cursor",
                    dc.domain_id
                )));
            }
        }

        let mut aligned_cursors = Vec::with_capacity(active_specs.len());
        for spec in &active_specs {
            let dc = cursor_map.remove(&spec.domain_id).ok_or_else(|| {
                CurriculumError::CursorMismatch(format!(
                    "cursor missing domain_id {}",
                    spec.domain_id
                ))
            })?;
            if dc.position > spec.doc_count {
                return Err(CurriculumError::CursorMismatch(format!(
                    "domain {} cursor position {} exceeds doc_count {}",
                    spec.domain_id, dc.position, spec.doc_count
                )));
            }
            aligned_cursors.push(dc);
        }

        let engine = RestoredPrpEngine::from_state(
            cfg.view_hash,
            cfg.seed,
            cursor.mix_version,
            cursor.global_draws,
            active_specs,
            aligned_cursors,
        )?;
        let schedule = cfg.schedule.clone();

        record_event(
            "curriculum",
            "from_cursor",
            format!(
                "step={} mix_version={} global_draws={} quarantined={}",
                cursor.step,
                cursor.mix_version,
                cursor.global_draws,
                quarantine.len()
            ),
            true,
        );

        Ok(Self {
            config: cfg,
            engine: MixerEngine::Restored(engine),
            quarantine,
            schedule,
            known_domains,
            active_meta,
            active_slot_by_id,
            active_weights,
            total_active_docs,
            step: cursor.step,
            global_draws: cursor.global_draws,
            skipped_quarantined_docs: cursor.skipped_quarantined_docs,
            max_consecutive_skips: DEFAULT_MAX_CONSECUTIVE_SKIPS,
        })
    }

    /// Overrides the maximum number of consecutive quarantine skips permitted in a
    /// single [`Self::next_doc`] call before failing with [`CurriculumError::AllDocsQuarantined`].
    pub fn with_max_consecutive_skips(mut self, max_skips: u64) -> Self {
        self.max_consecutive_skips = max_skips.max(1);
        self
    }

    /// Draws the next non-quarantined document deterministically across domains.
    ///
    /// Quarantined documents (matched by either flat `global_doc_id` or domain-scoped
    /// `(domain_id, local_doc_id)`) are skipped in-place WITHOUT rewinding any domain
    /// cursor.
    pub fn next_doc(&mut self) -> Result<CurriculumDraw, CurriculumError> {
        check_failpoint(FAILPOINT_MIXER_NEXT).map_err(CurriculumError::Failpoint)?;

        let mut consecutive_skips: u64 = 0;

        loop {
            let (domain_id, local_doc_id) = self.engine.next_doc()?;
            self.global_draws = self.global_draws.wrapping_add(1);

            let slot = *self
                .active_slot_by_id
                .get(&domain_id)
                .ok_or(CurriculumError::UnknownDomain(domain_id))?;
            let (global_offset, doc_count) = {
                let meta = &self.active_meta[slot];
                (meta.global_offset, meta.doc_count)
            };
            let global_doc_id = global_offset + local_doc_id;

            if self.is_doc_quarantined(domain_id, local_doc_id, global_doc_id) {
                self.skipped_quarantined_docs = self.skipped_quarantined_docs.saturating_add(1);
                consecutive_skips = consecutive_skips.saturating_add(1);
                record_event(
                    "curriculum",
                    "skip_quarantined",
                    format!(
                        "domain={} local={} global={} skips={}",
                        domain_id, local_doc_id, global_doc_id, consecutive_skips
                    ),
                    true,
                );

                if (consecutive_skips == 64 || consecutive_skips % 1024 == 0)
                    && self.total_active_docs <= 65_536
                    && self.all_positive_weight_docs_quarantined()
                {
                    return Err(CurriculumError::AllDocsQuarantined);
                }
                if consecutive_skips >= self.max_consecutive_skips {
                    return Err(CurriculumError::AllDocsQuarantined);
                }
                continue;
            }

            check_invariant(
                "curriculum",
                local_doc_id < doc_count
                    && !self.is_doc_quarantined(domain_id, local_doc_id, global_doc_id),
                "emitted document violates domain bounds or quarantine exclusion",
            )
            .map_err(CurriculumError::InvariantViolation)?;

            if debug_config().traces_subsystem("curriculum") {
                record_event(
                    "curriculum",
                    "next_doc",
                    format!(
                        "domain={} local={} global={} draw={}",
                        domain_id, local_doc_id, global_doc_id, self.global_draws
                    ),
                    true,
                );
            }

            return Ok(CurriculumDraw {
                domain_id,
                local_doc_id,
                global_doc_id,
            });
        }
    }

    /// Updates domain sampling weights atomically and bumps `mix_version` WITHOUT
    /// rewinding any domain cursor.
    pub fn apply_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError> {
        check_failpoint(FAILPOINT_MIXER_REWEIGHT).map_err(CurriculumError::Failpoint)?;

        let mut seen = BTreeSet::new();
        let mut proposed = self.active_weights.clone();

        for &(dom_id, w) in new_weights {
            if !seen.insert(dom_id) {
                return Err(CurriculumError::InvalidConfig(format!(
                    "duplicate domain_id {dom_id} in apply_weights"
                )));
            }
            if !self.known_domains.contains(&dom_id) {
                return Err(CurriculumError::UnknownDomain(dom_id));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(CurriculumError::InvalidWeight {
                    domain_id: dom_id,
                    weight: w,
                });
            }
            if let Some(&slot) = self.active_slot_by_id.get(&dom_id) {
                proposed[slot].1 = w;
            }
        }

        let sum: f64 = proposed.iter().map(|(_, w)| *w).sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(CurriculumError::NonPositiveWeightSum);
        }

        let ver = self.engine.update_weights(new_weights)?;
        self.active_weights = proposed;
        record_event(
            "curriculum",
            "apply_weights",
            format!("mix_version={ver} updates={}", new_weights.len()),
            true,
        );
        Ok(ver)
    }

    /// Advances the tracked curriculum `step` and evaluates the configured
    /// [`AnnealingSchedule`] (if any), smoothly bumping `mix_version` whenever effective
    /// domain weights change while preserving every domain cursor without rewind.
    pub fn apply_step_schedule(&mut self, step: u64) -> Result<u32, CurriculumError> {
        self.step = step;
        let Some(sched) = self.schedule.as_ref() else {
            return Ok(self.engine.mix_version());
        };

        let target = sched.evaluate(step);
        let mut changed = false;
        for &(dom_id, new_w) in &target {
            if let Some(&slot) = self.active_slot_by_id.get(&dom_id) {
                if (self.active_weights[slot].1 - new_w).abs() > WEIGHT_CHANGE_EPSILON {
                    changed = true;
                    break;
                }
            }
        }

        if changed {
            let ver = self.apply_weights(&target)?;
            record_event(
                "curriculum",
                "apply_step_schedule",
                format!("step={step} mix_version={ver} changed=true"),
                true,
            );
            Ok(ver)
        } else {
            Ok(self.engine.mix_version())
        }
    }

    /// Quarantines a batch of global document IDs (or pre-encoded domain-scoped keys)
    /// without rewinding any domain cursor. Returns the number of newly quarantined entries.
    pub fn quarantine_docs(&mut self, doc_ids: &[u64]) -> usize {
        let added = self.quarantine.add_docs(doc_ids);
        record_event(
            "curriculum",
            "quarantine_docs",
            format!(
                "requested={} newly_added={} total={}",
                doc_ids.len(),
                added,
                self.quarantine.len()
            ),
            true,
        );
        added
    }

    /// Quarantines a single domain-scoped `(domain_id, local_doc_id)` without rewinding
    /// any domain cursor.
    pub fn quarantine_domain_doc(
        &mut self,
        domain_id: u16,
        local_doc_id: u64,
    ) -> Result<bool, CurriculumError> {
        let added = self.quarantine.add_domain_doc(domain_id, local_doc_id)?;
        record_event(
            "curriculum",
            "quarantine_domain_doc",
            format!("domain={domain_id} local={local_doc_id} newly_added={added}"),
            true,
        );
        Ok(added)
    }

    /// Snapshots the exact resumable [`CurriculumCursor`] for this mixer.
    pub fn cursor(&self) -> CurriculumCursor {
        CurriculumCursor {
            view_hash: self.config.view_hash,
            seed: self.config.seed,
            mix_version: self.engine.mix_version(),
            step: self.step,
            global_draws: self.global_draws,
            domain_cursors: self.engine.cursor_states().to_vec(),
            quarantine_hash: self.quarantine.blake3_hash(),
            active_weights: self.active_weights.clone(),
            skipped_quarantined_docs: self.skipped_quarantined_docs,
        }
    }

    /// Current monotonic mix version.
    pub fn mix_version(&self) -> u32 {
        self.engine.mix_version()
    }

    /// Most recently applied curriculum step.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Total raw draws performed against the underlying hierarchical PRP (including skipped
    /// quarantined documents).
    pub fn global_draws(&self) -> u64 {
        self.global_draws
    }

    /// Total quarantined documents skipped since initialization or cursor creation.
    pub fn skipped_quarantined_docs(&self) -> u64 {
        self.skipped_quarantined_docs
    }

    /// Current per-domain `(epoch, position)` cursors.
    pub fn domain_cursors(&self) -> &[DomainCursorState] {
        self.engine.cursor_states()
    }

    /// Current active `(domain_id, weight)` pairs.
    pub fn active_weights(&self) -> &[(u16, f64)] {
        &self.active_weights
    }

    /// Read-only access to the active [`QuarantineSkipSet`].
    pub fn quarantine(&self) -> &QuarantineSkipSet {
        &self.quarantine
    }

    /// Read-only access to the initial [`CurriculumConfig`].
    pub fn config(&self) -> &CurriculumConfig {
        &self.config
    }

    /// Maps `(domain_id, local_doc_id)` to its flat `global_doc_id` if valid.
    pub fn global_doc_id(&self, domain_id: u16, local_doc_id: u64) -> Option<u64> {
        let &slot = self.active_slot_by_id.get(&domain_id)?;
        let meta = &self.active_meta[slot];
        if local_doc_id < meta.doc_count {
            Some(meta.global_offset + local_doc_id)
        } else {
            None
        }
    }

    /// Resolves a flat `global_doc_id` back to `(domain_id, local_doc_id)` if in range.
    pub fn resolve_global_doc_id(&self, global_doc_id: u64) -> Option<(u16, u64)> {
        for meta in &self.active_meta {
            let end = meta.global_offset + meta.doc_count;
            if global_doc_id >= meta.global_offset && global_doc_id < end {
                return Some((meta.domain_id, global_doc_id - meta.global_offset));
            }
        }
        None
    }

    #[inline]
    fn is_doc_quarantined(&self, domain_id: u16, local_doc_id: u64, global_doc_id: u64) -> bool {
        if self.quarantine.is_empty() {
            return false;
        }
        self.quarantine.contains(global_doc_id)
            || self.quarantine.contains_domain_doc(domain_id, local_doc_id)
    }

    fn all_positive_weight_docs_quarantined(&self) -> bool {
        for (slot, meta) in self.active_meta.iter().enumerate() {
            if self.active_weights[slot].1 <= 0.0 {
                continue;
            }
            for local in 0..meta.doc_count {
                let global = meta.global_offset + local;
                if !self.is_doc_quarantined(meta.domain_id, local, global) {
                    return false;
                }
            }
        }
        true
    }
}

impl CurriculumSource for LiveCurriculumMixer {
    fn next_doc(&mut self) -> Result<CurriculumDraw, CurriculumError> {
        LiveCurriculumMixer::next_doc(self)
    }

    fn apply_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError> {
        LiveCurriculumMixer::apply_weights(self, new_weights)
    }

    fn apply_step_schedule(&mut self, step: u64) -> Result<u32, CurriculumError> {
        LiveCurriculumMixer::apply_step_schedule(self, step)
    }

    fn quarantine_docs(&mut self, doc_ids: &[u64]) -> usize {
        LiveCurriculumMixer::quarantine_docs(self, doc_ids)
    }

    fn cursor(&self) -> CurriculumCursor {
        LiveCurriculumMixer::cursor(self)
    }
}

/// Deterministic in-memory mock implementation of [`CurriculumSource`] for zero-GPU,
/// zero-I/O unit tests of downstream consumers.
#[derive(Debug, Clone)]
pub struct MockCurriculumSource {
    view_hash: [u8; 32],
    seed: u64,
    scripted_draws: Vec<CurriculumDraw>,
    pos: usize,
    quarantine: QuarantineSkipSet,
    mix_version: u32,
    step: u64,
    global_draws: u64,
    skipped_quarantined_docs: u64,
    active_weights: Vec<(u16, f64)>,
}

impl MockCurriculumSource {
    /// Creates a mock source that cycles through `scripted_draws`, skipping quarantined entries.
    pub fn new(view_hash: [u8; 32], seed: u64, scripted_draws: Vec<CurriculumDraw>) -> Self {
        Self {
            view_hash,
            seed,
            scripted_draws,
            pos: 0,
            quarantine: QuarantineSkipSet::new(),
            mix_version: 0,
            step: 0,
            global_draws: 0,
            skipped_quarantined_docs: 0,
            active_weights: Vec::new(),
        }
    }
}

impl CurriculumSource for MockCurriculumSource {
    fn next_doc(&mut self) -> Result<CurriculumDraw, CurriculumError> {
        check_failpoint(FAILPOINT_MIXER_NEXT).map_err(CurriculumError::Failpoint)?;
        if self.scripted_draws.is_empty() {
            return Err(CurriculumError::AllDocsQuarantined);
        }
        let n = self.scripted_draws.len();
        for _ in 0..n {
            let draw = self.scripted_draws[self.pos % n];
            self.pos = self.pos.wrapping_add(1);
            self.global_draws = self.global_draws.wrapping_add(1);
            if self.quarantine.contains(draw.global_doc_id)
                || self
                    .quarantine
                    .contains_domain_doc(draw.domain_id, draw.local_doc_id)
            {
                self.skipped_quarantined_docs = self.skipped_quarantined_docs.saturating_add(1);
                continue;
            }
            return Ok(draw);
        }
        Err(CurriculumError::AllDocsQuarantined)
    }

    fn apply_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, CurriculumError> {
        for &(dom_id, w) in new_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(CurriculumError::InvalidWeight {
                    domain_id: dom_id,
                    weight: w,
                });
            }
        }
        self.active_weights = new_weights.to_vec();
        self.mix_version = self.mix_version.saturating_add(1);
        Ok(self.mix_version)
    }

    fn apply_step_schedule(&mut self, step: u64) -> Result<u32, CurriculumError> {
        self.step = step;
        Ok(self.mix_version)
    }

    fn quarantine_docs(&mut self, doc_ids: &[u64]) -> usize {
        self.quarantine.add_docs(doc_ids)
    }

    fn cursor(&self) -> CurriculumCursor {
        CurriculumCursor {
            view_hash: self.view_hash,
            seed: self.seed,
            mix_version: self.mix_version,
            step: self.step,
            global_draws: self.global_draws,
            domain_cursors: Vec::new(),
            quarantine_hash: self.quarantine.blake3_hash(),
            active_weights: self.active_weights.clone(),
            skipped_quarantined_docs: self.skipped_quarantined_docs,
        }
    }
}

type DomainMetadataTuple = (
    BTreeSet<u16>,
    Vec<ActiveDomainMeta>,
    BTreeMap<u16, usize>,
    Vec<(u16, f64)>,
    u64,
);

fn build_domain_metadata(domains: &[DomainStreamSpec]) -> DomainMetadataTuple {
    let mut known_domains = BTreeSet::new();
    let mut active_meta = Vec::new();
    let mut active_slot_by_id = BTreeMap::new();
    let mut active_weights = Vec::new();
    let mut offset: u64 = 0;

    for sp in domains {
        known_domains.insert(sp.domain_id);
        if sp.doc_count == 0 {
            continue;
        }
        let slot = active_meta.len();
        active_slot_by_id.insert(sp.domain_id, slot);
        active_meta.push(ActiveDomainMeta {
            domain_id: sp.domain_id,
            doc_count: sp.doc_count,
            global_offset: offset,
        });
        active_weights.push((sp.domain_id, sp.weight));
        offset += sp.doc_count;
    }

    (
        known_domains,
        active_meta,
        active_slot_by_id,
        active_weights,
        offset,
    )
}

fn apply_weight_overrides(
    active_specs: &mut [DomainStreamSpec],
    active_weights: &mut [(u16, f64)],
    overrides: &[(u16, f64)],
) -> Result<(), CurriculumError> {
    for &(dom_id, w) in overrides {
        if !w.is_finite() || w < 0.0 {
            return Err(CurriculumError::InvalidWeight {
                domain_id: dom_id,
                weight: w,
            });
        }
        for (spec, aw) in active_specs.iter_mut().zip(active_weights.iter_mut()) {
            if spec.domain_id == dom_id {
                spec.weight = w;
                aw.1 = w;
            }
        }
    }
    let sum: f64 = active_specs.iter().map(|s| s.weight).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(CurriculumError::NonPositiveWeightSum);
    }
    Ok(())
}
