//! Lightweight LoRA delta branches backed by `CasBlobStore` with immutable base-checkpoint pinning.
//!
//! Instead of duplicating multi-gigabyte frozen base model weights per fine-tuning branch,
//! [`LoRaDeltaBranch`] persists **only** `lora_A` / `lora_B` adapter tensors in CAS while pinning
//! `(base_run_id, base_branch, base_step)` and optional `base_manifest_blake3` — achieving >100x
//! smaller branch forks with cryptographic tamper detection.

use crate::commit::{
    decode_cbor_exact, encode_cbor, read_bounded_file, DistCkptError, DEFAULT_MAX_METADATA_BYTES,
};
use crate::mesh::checked_shape_elements;
use crate::reshard::{BlobReader, BlobStore};
use epochfork_ckpt::{load_manifest as load_ckpt_manifest, CheckpointManifest};
use epochfork_codec::{CasBlobStore, Dtype};
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::{atomic_write_bytes, validate_path_component};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

/// Current serialized format version for [`LoRaDeltaBranch`].
pub const LORA_BRANCH_VERSION: u32 = 1;

/// Metadata describing a LoRA fine-tuning adapter and its pinned immutable base checkpoint step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoRaAdapterMeta {
    pub adapter_name: String,
    pub base_run_id: String,
    pub base_branch: String,
    pub base_step: u64,
    pub rank: usize,
    pub alpha: f32,
    pub target_modules: Vec<String>,
}

impl LoRaAdapterMeta {
    /// Validates path-safe identifiers, rank, alpha, and non-empty target module list.
    pub fn validate(&self) -> Result<(), DistCkptError> {
        validate_path_component("adapter_name", &self.adapter_name)?;
        validate_path_component("base_run_id", &self.base_run_id)?;
        validate_path_component("base_branch", &self.base_branch)?;
        if self.rank == 0 {
            return Err(DistCkptError::LoRaError {
                adapter: self.adapter_name.clone(),
                reason: "LoRA rank must be >= 1".into(),
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(DistCkptError::LoRaError {
                adapter: self.adapter_name.clone(),
                reason: format!("LoRA alpha must be finite and > 0.0, got {}", self.alpha),
            });
        }
        if self.target_modules.is_empty() {
            return Err(DistCkptError::LoRaError {
                adapter: self.adapter_name.clone(),
                reason: "target_modules must not be empty".into(),
            });
        }
        for module in &self.target_modules {
            if module.trim().is_empty() || module.contains('\0') {
                return Err(DistCkptError::LoRaError {
                    adapter: self.adapter_name.clone(),
                    reason: "target_modules contains empty or invalid module name".into(),
                });
            }
        }
        Ok(())
    }

    /// Returns standard LoRA scaling factor `alpha / rank`.
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Content-addressed manifest entry for a single persisted LoRA (`lora_A` / `lora_B`) tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoRaTensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub blob_hash: [u8; 32],
    pub raw_blake3: [u8; 32],
    pub raw_len: u64,
}

/// Owned in-memory LoRA tensor payload for saving and restoring [`LoRaDeltaBranch`]es.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoRaTensorData {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub bytes: Vec<u8>,
}

/// Returns `true` if `name` identifies a LoRA `lora_A` or `lora_B` adapter tensor.
pub fn is_lora_tensor_name(name: &str) -> bool {
    name.split(['.', '/']).any(|seg| {
        let lower = seg.to_ascii_lowercase();
        lower == "lora_a"
            || lower == "lora_b"
            || lower.starts_with("lora_a_")
            || lower.starts_with("lora_b_")
            || lower.ends_with("_lora_a")
            || lower.ends_with("_lora_b")
    })
}

/// Immutable lightweight branch manifest storing only LoRA `lora_A` / `lora_B` tensors in CAS
/// while pinning an immutable reference to the base checkpoint step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoRaDeltaBranch {
    pub version: u32,
    pub meta: LoRaAdapterMeta,
    #[serde(default)]
    pub base_manifest_blake3: Option<[u8; 32]>,
    pub tensors: Vec<LoRaTensorEntry>,
    pub total_raw_bytes: u64,
    pub manifest_blake3: [u8; 32],
}

impl LoRaDeltaBranch {
    /// Saves ONLY LoRA (`lora_A` / `lora_B`) tensors to a production [`CasBlobStore`].
    ///
    /// Fails closed if any tensor in `tensors` is not a LoRA tensor, if `tensors` is empty, or if
    /// duplicate tensor names or invalid byte lengths are provided.
    pub fn save(
        meta: LoRaAdapterMeta,
        base_manifest_blake3: Option<[u8; 32]>,
        tensors: &[LoRaTensorData],
        cas: &CasBlobStore,
    ) -> Result<Self, DistCkptError> {
        Self::save_with_store(meta, base_manifest_blake3, tensors, cas)
    }

    /// Saves ONLY LoRA (`lora_A` / `lora_B`) tensors to any pluggable [`BlobStore`].
    pub fn save_with_store<S: BlobStore + ?Sized>(
        meta: LoRaAdapterMeta,
        base_manifest_blake3: Option<[u8; 32]>,
        tensors: &[LoRaTensorData],
        store: &S,
    ) -> Result<Self, DistCkptError> {
        meta.validate()?;
        if tensors.is_empty() {
            return Err(DistCkptError::LoRaError {
                adapter: meta.adapter_name.clone(),
                reason: "at least one lora_A/lora_B tensor is required".into(),
            });
        }

        check_failpoint("dist_ckpt.lora.save").map_err(DistCkptError::Failpoint)?;

        let mut seen_names: HashSet<&str> = HashSet::with_capacity(tensors.len());
        let mut entries: Vec<LoRaTensorEntry> = Vec::with_capacity(tensors.len());
        let mut total_raw_bytes: u64 = 0;

        for t in tensors {
            if !is_lora_tensor_name(&t.name) {
                return Err(DistCkptError::LoRaError {
                    adapter: meta.adapter_name.clone(),
                    reason: format!(
                        "tensor '{}' is not a lora_A/lora_B adapter tensor; use save_filtered to strip frozen base weights",
                        t.name
                    ),
                });
            }
            if !seen_names.insert(t.name.as_str()) {
                return Err(DistCkptError::LoRaError {
                    adapter: meta.adapter_name.clone(),
                    reason: format!("duplicate LoRA tensor name '{}'", t.name),
                });
            }

            let expected_bytes = checked_shape_elements(&t.shape, &t.name)?
                .checked_mul(t.dtype.elem_bytes())
                .ok_or_else(|| DistCkptError::LoRaError {
                    adapter: meta.adapter_name.clone(),
                    reason: format!("byte length overflow for tensor '{}'", t.name),
                })?;
            if t.bytes.len() != expected_bytes {
                return Err(DistCkptError::LoRaError {
                    adapter: meta.adapter_name.clone(),
                    reason: format!(
                        "tensor '{}' byte length {} != expected {} for shape {:?} dtype {:?}",
                        t.name,
                        t.bytes.len(),
                        expected_bytes,
                        t.shape,
                        t.dtype
                    ),
                });
            }

            let raw_blake3 = *blake3::hash(&t.bytes).as_bytes();
            let blob_hash = store.put_blob(&t.bytes)?;
            let raw_len = t.bytes.len() as u64;
            total_raw_bytes = total_raw_bytes.checked_add(raw_len).ok_or_else(|| {
                DistCkptError::LoRaError {
                    adapter: meta.adapter_name.clone(),
                    reason: "total_raw_bytes overflow".into(),
                }
            })?;

            entries.push(LoRaTensorEntry {
                name: t.name.clone(),
                shape: t.shape.clone(),
                dtype: t.dtype,
                blob_hash,
                raw_blake3,
                raw_len,
            });
        }

        // Canonical deterministic ordering by tensor name.
        entries.sort_by(|a, b| a.name.cmp(&b.name));

        let mut branch = Self {
            version: LORA_BRANCH_VERSION,
            meta,
            base_manifest_blake3,
            tensors: entries,
            total_raw_bytes,
            manifest_blake3: [0u8; 32],
        };
        branch.manifest_blake3 = branch.compute_manifest_blake3()?;

        check_invariant(
            "dist_ckpt",
            branch.tensors.iter().all(|e| is_lora_tensor_name(&e.name)),
            "LoRaDeltaBranch must contain only lora_A/lora_B tensors",
        )
        .map_err(DistCkptError::InvariantViolation)?;

        record_event(
            "dist_ckpt",
            "lora_save",
            format!(
                "adapter={} base={}/{}:{} tensors={} raw_bytes={}",
                branch.meta.adapter_name,
                branch.meta.base_run_id,
                branch.meta.base_branch,
                branch.meta.base_step,
                branch.tensors.len(),
                branch.total_raw_bytes
            ),
            true,
        );
        Ok(branch)
    }

    /// Filters a full model tensor list down to ONLY `lora_A` / `lora_B` tensors and persists
    /// them to a production [`CasBlobStore`], leaving all frozen base weights untouched.
    pub fn save_filtered(
        meta: LoRaAdapterMeta,
        base_manifest_blake3: Option<[u8; 32]>,
        all_tensors: &[LoRaTensorData],
        cas: &CasBlobStore,
    ) -> Result<Self, DistCkptError> {
        Self::save_filtered_with_store(meta, base_manifest_blake3, all_tensors, cas)
    }

    /// Filters a full model tensor list down to ONLY `lora_A` / `lora_B` tensors and persists
    /// them to any pluggable [`BlobStore`].
    pub fn save_filtered_with_store<S: BlobStore + ?Sized>(
        meta: LoRaAdapterMeta,
        base_manifest_blake3: Option<[u8; 32]>,
        all_tensors: &[LoRaTensorData],
        store: &S,
    ) -> Result<Self, DistCkptError> {
        let lora_only: Vec<LoRaTensorData> = all_tensors
            .iter()
            .filter(|t| is_lora_tensor_name(&t.name))
            .cloned()
            .collect();
        Self::save_with_store(meta, base_manifest_blake3, &lora_only, store)
    }

    /// Verifies that the referenced base checkpoint exists under `ckpt_root`, pins its immutable
    /// `manifest_blake3`, and saves the filtered LoRA tensors to `cas`.
    pub fn save_pinned_to_ckpt(
        ckpt_root: &Path,
        meta: LoRaAdapterMeta,
        all_tensors: &[LoRaTensorData],
        cas: &CasBlobStore,
    ) -> Result<Self, DistCkptError> {
        meta.validate()?;
        let base_manifest = load_ckpt_manifest(
            ckpt_root,
            &meta.base_run_id,
            &meta.base_branch,
            meta.base_step,
        )?;
        let pinned_hash = match base_manifest.manifest_blake3 {
            Some(h) => h,
            None => base_manifest
                .compute_manifest_blake3()
                .map_err(DistCkptError::Cbor)?,
        };
        Self::save_filtered(meta, Some(pinned_hash), all_tensors, cas)
    }

    /// Restores and cryptographically verifies all LoRA tensors from a production [`CasBlobStore`].
    pub fn restore(&self, cas: &CasBlobStore) -> Result<Vec<LoRaTensorData>, DistCkptError> {
        self.restore_with_store(cas)
    }

    /// Restores and cryptographically verifies all LoRA tensors from any pluggable [`BlobReader`].
    pub fn restore_with_store<S: BlobReader + ?Sized>(
        &self,
        store: &S,
    ) -> Result<Vec<LoRaTensorData>, DistCkptError> {
        self.verify()?;
        check_failpoint("dist_ckpt.lora.restore").map_err(DistCkptError::Failpoint)?;

        let mut restored = Vec::with_capacity(self.tensors.len());
        for entry in &self.tensors {
            let bytes = store.get_blob(&entry.blob_hash)?;
            if bytes.len() as u64 != entry.raw_len {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "LoRA tensor '{}' blob length {} != manifest raw_len {}",
                    entry.name,
                    bytes.len(),
                    entry.raw_len
                )));
            }
            let actual_blake3 = *blake3::hash(&bytes).as_bytes();
            if actual_blake3 != entry.raw_blake3 {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "LoRA tensor '{}' BLAKE3 mismatch: expected {}, got {}",
                    entry.name,
                    hex::encode(entry.raw_blake3),
                    hex::encode(actual_blake3)
                )));
            }
            restored.push(LoRaTensorData {
                name: entry.name.clone(),
                shape: entry.shape.clone(),
                dtype: entry.dtype,
                bytes,
            });
        }

        record_event(
            "dist_ckpt",
            "lora_restore",
            format!(
                "adapter={} tensors={} raw_bytes={}",
                self.meta.adapter_name,
                restored.len(),
                self.total_raw_bytes
            ),
            true,
        );
        Ok(restored)
    }

    /// Atomically persists this branch manifest to `path` using `epochfork_core::atomic_write_bytes`.
    pub fn write_manifest(&self, path: &Path) -> Result<(), DistCkptError> {
        self.verify()?;
        check_failpoint("dist_ckpt.lora.save").map_err(DistCkptError::Failpoint)?;
        let encoded = encode_cbor(self)?;
        atomic_write_bytes(path, &encoded)?;
        Ok(())
    }

    /// Loads and cryptographically verifies a [`LoRaDeltaBranch`] manifest from `path`.
    pub fn load_manifest(path: &Path) -> Result<Self, DistCkptError> {
        let raw = read_bounded_file(path, DEFAULT_MAX_METADATA_BYTES)?;
        let branch: Self = decode_cbor_exact(&raw)?;
        branch.verify()?;
        Ok(branch)
    }

    /// Verifies version, metadata, tensor invariants, and `manifest_blake3`.
    pub fn verify(&self) -> Result<(), DistCkptError> {
        if self.version != LORA_BRANCH_VERSION {
            return Err(DistCkptError::LoRaError {
                adapter: self.meta.adapter_name.clone(),
                reason: format!(
                    "unsupported LoRA branch version {} (expected {})",
                    self.version, LORA_BRANCH_VERSION
                ),
            });
        }
        self.meta.validate()?;
        if self.tensors.is_empty() {
            return Err(DistCkptError::LoRaError {
                adapter: self.meta.adapter_name.clone(),
                reason: "LoRa branch manifest contains zero tensors".into(),
            });
        }

        let mut sum_bytes: u64 = 0;
        let mut seen: HashSet<&str> = HashSet::with_capacity(self.tensors.len());
        for entry in &self.tensors {
            if !is_lora_tensor_name(&entry.name) {
                return Err(DistCkptError::LoRaError {
                    adapter: self.meta.adapter_name.clone(),
                    reason: format!("manifest contains non-LoRA tensor '{}'", entry.name),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(DistCkptError::LoRaError {
                    adapter: self.meta.adapter_name.clone(),
                    reason: format!("manifest contains duplicate tensor '{}'", entry.name),
                });
            }
            let expected_len = checked_shape_elements(&entry.shape, &entry.name)?
                .checked_mul(entry.dtype.elem_bytes())
                .ok_or_else(|| DistCkptError::LoRaError {
                    adapter: self.meta.adapter_name.clone(),
                    reason: format!("byte length overflow for '{}'", entry.name),
                })? as u64;
            if entry.raw_len != expected_len {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "LoRA tensor '{}' raw_len {} != shape*elem_bytes {}",
                    entry.name, entry.raw_len, expected_len
                )));
            }
            sum_bytes = sum_bytes.checked_add(entry.raw_len).ok_or_else(|| {
                DistCkptError::IntegrityMismatch("total_raw_bytes overflow".into())
            })?;
        }
        if sum_bytes != self.total_raw_bytes {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "LoRA total_raw_bytes {} != sum of tensor raw_len {}",
                self.total_raw_bytes, sum_bytes
            )));
        }

        let expected = self.compute_manifest_blake3()?;
        if expected != self.manifest_blake3 {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "LoRA branch '{}' manifest_blake3 mismatch: expected {}, got {}",
                self.meta.adapter_name,
                hex::encode(expected),
                hex::encode(self.manifest_blake3)
            )));
        }
        Ok(())
    }

    /// Loads the referenced base checkpoint from `ckpt_root` and verifies that its immutable
    /// `manifest_blake3` matches `self.base_manifest_blake3` (when pinned).
    pub fn verify_base_pin(&self, ckpt_root: &Path) -> Result<CheckpointManifest, DistCkptError> {
        self.verify()?;
        let base_manifest = load_ckpt_manifest(
            ckpt_root,
            &self.meta.base_run_id,
            &self.meta.base_branch,
            self.meta.base_step,
        )?;
        if let Some(expected_hash) = self.base_manifest_blake3 {
            let actual_hash = match base_manifest.manifest_blake3 {
                Some(h) => h,
                None => base_manifest
                    .compute_manifest_blake3()
                    .map_err(DistCkptError::Cbor)?,
            };
            if actual_hash != expected_hash {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "LoRA branch '{}' pinned base_manifest_blake3 {} does not match base step {} ({})",
                    self.meta.adapter_name,
                    hex::encode(expected_hash),
                    self.meta.base_step,
                    hex::encode(actual_hash)
                )));
            }
        }
        Ok(base_manifest)
    }

    /// Computes canonical domain-separated BLAKE3 over this manifest (with `manifest_blake3` zeroed).
    pub fn compute_manifest_blake3(&self) -> Result<[u8; 32], DistCkptError> {
        let mut copy = self.clone();
        copy.manifest_blake3 = [0u8; 32];
        let encoded = encode_cbor(&copy)?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"epochfork.dist_ckpt.lora_branch.v1");
        hasher.update(&encoded);
        Ok(*hasher.finalize().as_bytes())
    }
}
