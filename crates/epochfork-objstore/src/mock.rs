//! Thread-safe deterministic in-memory [`ObjectStore`] implementation with call-count
//! telemetry, simulated latency, and `epochfork_core::debug` failpoint hooks.

use crate::http_range::{coalesce_ranges, scatter_coalesced_slices, ByteRange};
use crate::uri::validate_object_key;
use crate::{MultipartPart, ObjStoreError, ObjectMeta, ObjectStore};
use epochfork_core::{check_failpoint, check_invariant, debug_config, record_event};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// Configuration for [`MockObjectStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockObjectStoreConfig {
    /// Optional artificial latency per network-like operation in milliseconds.
    pub simulated_latency_ms: u64,
    /// Optional maximum total object bytes permitted in the mock bucket (`0` = unlimited).
    #[serde(default)]
    pub max_total_bytes: u64,
}

impl Default for MockObjectStoreConfig {
    fn default() -> Self {
        Self {
            simulated_latency_ms: 0,
            max_total_bytes: 0,
        }
    }
}

impl MockObjectStoreConfig {
    /// Validates mock store configuration fail-closed.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        if self.simulated_latency_ms > 60_000 {
            return Err(ObjStoreError::InvalidConfig(
                "simulated_latency_ms must be <= 60000".into(),
            ));
        }
        Ok(())
    }
}

/// Snapshot of call-count and byte-transfer telemetry recorded by [`MockObjectStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MockCallStats {
    pub get_range_calls: u64,
    pub get_ranges_coalesced_calls: u64,
    pub coalesced_network_gets: u64,
    pub put_object_calls: u64,
    pub put_multipart_calls: u64,
    pub head_object_calls: u64,
    pub delete_object_calls: u64,
    pub list_prefix_calls: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone)]
struct StoredObject {
    data: Vec<u8>,
    meta: ObjectMeta,
}

#[derive(Debug, Default)]
struct MockCounters {
    get_range_calls: AtomicU64,
    get_ranges_coalesced_calls: AtomicU64,
    coalesced_network_gets: AtomicU64,
    put_object_calls: AtomicU64,
    put_multipart_calls: AtomicU64,
    head_object_calls: AtomicU64,
    delete_object_calls: AtomicU64,
    list_prefix_calls: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
}

/// Thread-safe in-memory [`ObjectStore`] for zero-network deterministic testing and debugging.
///
/// Cloning `MockObjectStore` shares the same underlying state and telemetry counters,
/// making it easy to inspect call counts after wrapping inside [`crate::TieredObjectStore`]
/// or [`crate::AsyncObjectStoreAdapter`].
#[derive(Debug, Clone)]
pub struct MockObjectStore {
    config: MockObjectStoreConfig,
    objects: Arc<RwLock<BTreeMap<String, StoredObject>>>,
    counters: Arc<MockCounters>,
}

impl Default for MockObjectStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MockObjectStore {
    /// Creates an empty in-memory object store with default configuration.
    pub fn new() -> Self {
        Self {
            config: MockObjectStoreConfig::default(),
            objects: Arc::new(RwLock::new(BTreeMap::new())),
            counters: Arc::new(MockCounters::default()),
        }
    }

    /// Creates an in-memory object store with validated configuration.
    pub fn with_config(config: MockObjectStoreConfig) -> Result<Self, ObjStoreError> {
        config.validate()?;
        Ok(Self {
            config,
            objects: Arc::new(RwLock::new(BTreeMap::new())),
            counters: Arc::new(MockCounters::default()),
        })
    }

    pub fn config(&self) -> &MockObjectStoreConfig {
        &self.config
    }

    /// Returns a snapshot of call counts and bytes transferred.
    pub fn stats(&self) -> MockCallStats {
        MockCallStats {
            get_range_calls: self.counters.get_range_calls.load(Ordering::Relaxed),
            get_ranges_coalesced_calls: self
                .counters
                .get_ranges_coalesced_calls
                .load(Ordering::Relaxed),
            coalesced_network_gets: self.counters.coalesced_network_gets.load(Ordering::Relaxed),
            put_object_calls: self.counters.put_object_calls.load(Ordering::Relaxed),
            put_multipart_calls: self.counters.put_multipart_calls.load(Ordering::Relaxed),
            head_object_calls: self.counters.head_object_calls.load(Ordering::Relaxed),
            delete_object_calls: self.counters.delete_object_calls.load(Ordering::Relaxed),
            list_prefix_calls: self.counters.list_prefix_calls.load(Ordering::Relaxed),
            bytes_read: self.counters.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.counters.bytes_written.load(Ordering::Relaxed),
        }
    }

    /// Resets all telemetry counters back to zero without clearing stored objects.
    pub fn reset_stats(&self) {
        self.counters.get_range_calls.store(0, Ordering::Relaxed);
        self.counters
            .get_ranges_coalesced_calls
            .store(0, Ordering::Relaxed);
        self.counters
            .coalesced_network_gets
            .store(0, Ordering::Relaxed);
        self.counters.put_object_calls.store(0, Ordering::Relaxed);
        self.counters
            .put_multipart_calls
            .store(0, Ordering::Relaxed);
        self.counters.head_object_calls.store(0, Ordering::Relaxed);
        self.counters
            .delete_object_calls
            .store(0, Ordering::Relaxed);
        self.counters.list_prefix_calls.store(0, Ordering::Relaxed);
        self.counters.bytes_read.store(0, Ordering::Relaxed);
        self.counters.bytes_written.store(0, Ordering::Relaxed);
    }

    fn maybe_sleep(&self) {
        if self.config.simulated_latency_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.config.simulated_latency_ms));
        }
    }

    fn check_capacity_for(
        &self,
        map: &BTreeMap<String, StoredObject>,
        key: &str,
        new_len: u64,
    ) -> Result<(), ObjStoreError> {
        if self.config.max_total_bytes == 0 {
            return Ok(());
        }
        let existing_total: u64 = map
            .iter()
            .filter(|(k, _)| k.as_str() != key)
            .map(|(_, obj)| obj.meta.size_bytes)
            .fold(0u64, |acc, v| acc.saturating_add(v));
        if existing_total.saturating_add(new_len) > self.config.max_total_bytes {
            return Err(ObjStoreError::Protocol(format!(
                "mock object store capacity exceeded ({} + {} > {})",
                existing_total, new_len, self.config.max_total_bytes
            )));
        }
        Ok(())
    }
}

impl ObjectStore for MockObjectStore {
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Vec<u8>, ObjStoreError> {
        validate_object_key(key)?;
        range.validate()?;
        self.counters
            .get_range_calls
            .fetch_add(1, Ordering::Relaxed);

        check_failpoint("objstore.get_range.before_net").map_err(ObjStoreError::Failpoint)?;
        self.maybe_sleep();

        let guard = self.objects.read().unwrap_or_else(|e| e.into_inner());
        let obj = guard
            .get(key)
            .ok_or_else(|| ObjStoreError::NotFound(key.to_string()))?;

        let size_bytes = obj.data.len() as u64;
        if range.end_exclusive > size_bytes {
            return Err(ObjStoreError::OutOfRange {
                key: key.to_string(),
                start: range.start,
                end_exclusive: range.end_exclusive,
                size_bytes,
            });
        }

        let start = range.start as usize;
        let end = range.end_exclusive as usize;
        let slice = obj.data[start..end].to_vec();
        self.counters
            .bytes_read
            .fetch_add(slice.len() as u64, Ordering::Relaxed);

        check_invariant(
            "objstore",
            slice.len() as u64 == range.len(),
            "MockObjectStore::get_range returned unexpected byte count",
        )
        .map_err(ObjStoreError::Invariant)?;

        if debug_config().traces_subsystem("objstore") {
            record_event(
                "objstore",
                "mock_get_range",
                format!("key={key} range={}..{}", range.start, range.end_exclusive),
                true,
            );
        }
        Ok(slice)
    }

    fn get_ranges_coalesced(
        &self,
        key: &str,
        ranges: &[ByteRange],
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Vec<Vec<u8>>, ObjStoreError> {
        validate_object_key(key)?;
        for r in ranges {
            r.validate()?;
        }
        self.counters
            .get_ranges_coalesced_calls
            .fetch_add(1, Ordering::Relaxed);
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let coalesced = coalesce_ranges(ranges, max_gap_bytes, max_span_bytes);
        let mut fetched = Vec::with_capacity(coalesced.len());
        for group in &coalesced {
            let bytes = if group.span.is_empty() {
                Vec::new()
            } else {
                self.counters
                    .coalesced_network_gets
                    .fetch_add(1, Ordering::Relaxed);
                self.get_range(key, group.span)?
            };
            fetched.push((group, bytes));
        }

        record_event(
            "objstore",
            "mock_get_ranges_coalesced",
            format!(
                "key={key} requested={} coalesced_gets={}",
                ranges.len(),
                coalesced.len()
            ),
            true,
        );
        scatter_coalesced_slices(ranges.len(), &fetched)
    }

    fn put_object(&self, key: &str, data: &[u8]) -> Result<ObjectMeta, ObjStoreError> {
        validate_object_key(key)?;
        self.counters
            .put_object_calls
            .fetch_add(1, Ordering::Relaxed);
        self.maybe_sleep();

        let blake3_hex = hex::encode(blake3::hash(data).as_bytes());
        let meta = ObjectMeta {
            key: key.to_string(),
            size_bytes: data.len() as u64,
            etag: format!("\"{}\"", &blake3_hex[..32]),
            blake3_hex,
        };

        let mut guard = self.objects.write().unwrap_or_else(|e| e.into_inner());
        self.check_capacity_for(&guard, key, data.len() as u64)?;
        guard.insert(
            key.to_string(),
            StoredObject {
                data: data.to_vec(),
                meta: meta.clone(),
            },
        );
        self.counters
            .bytes_written
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        record_event(
            "objstore",
            "mock_put_object",
            format!("key={key} bytes={}", data.len()),
            true,
        );
        Ok(meta)
    }

    fn put_multipart(
        &self,
        key: &str,
        data: &[u8],
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError> {
        validate_object_key(key)?;
        if part_size_bytes == 0 {
            return Err(ObjStoreError::InvalidConfig(
                "multipart part_size_bytes must be > 0".into(),
            ));
        }
        self.counters
            .put_multipart_calls
            .fetch_add(1, Ordering::Relaxed);
        self.maybe_sleep();

        let mut parts = Vec::new();
        let mut assembled = Vec::with_capacity(data.len());
        if data.is_empty() {
            let empty_hex = hex::encode(blake3::hash(b"").as_bytes());
            parts.push(MultipartPart {
                part_number: 1,
                etag: format!("\"{}\"", &empty_hex[..32]),
                size_bytes: 0,
            });
        } else {
            for (idx, chunk) in data.chunks(part_size_bytes).enumerate() {
                let part_hex = hex::encode(blake3::hash(chunk).as_bytes());
                parts.push(MultipartPart {
                    part_number: (idx + 1) as u32,
                    etag: format!("\"{}\"", &part_hex[..32]),
                    size_bytes: chunk.len() as u64,
                });
                assembled.extend_from_slice(chunk);
            }
        }

        check_invariant(
            "objstore",
            assembled.len() == data.len(),
            "multipart assembled length mismatch",
        )
        .map_err(ObjStoreError::Invariant)?;

        // Failpoint fires BEFORE committing the completed multipart upload so aborted uploads
        // remain invisible to readers.
        check_failpoint("objstore.multipart.before_complete").map_err(ObjStoreError::Failpoint)?;

        let blake3_hex = hex::encode(blake3::hash(&assembled).as_bytes());
        let meta = ObjectMeta {
            key: key.to_string(),
            size_bytes: assembled.len() as u64,
            etag: format!("\"{}-{}\"", &blake3_hex[..32], parts.len()),
            blake3_hex,
        };

        let mut guard = self.objects.write().unwrap_or_else(|e| e.into_inner());
        self.check_capacity_for(&guard, key, assembled.len() as u64)?;
        guard.insert(
            key.to_string(),
            StoredObject {
                data: assembled,
                meta: meta.clone(),
            },
        );
        self.counters
            .bytes_written
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        record_event(
            "objstore",
            "mock_put_multipart",
            format!("key={key} bytes={} parts={}", data.len(), parts.len()),
            true,
        );
        Ok((meta, parts))
    }

    fn head_object(&self, key: &str) -> Result<ObjectMeta, ObjStoreError> {
        validate_object_key(key)?;
        self.counters
            .head_object_calls
            .fetch_add(1, Ordering::Relaxed);
        self.maybe_sleep();

        let guard = self.objects.read().unwrap_or_else(|e| e.into_inner());
        guard
            .get(key)
            .map(|o| o.meta.clone())
            .ok_or_else(|| ObjStoreError::NotFound(key.to_string()))
    }

    fn delete_object(&self, key: &str) -> Result<(), ObjStoreError> {
        validate_object_key(key)?;
        self.counters
            .delete_object_calls
            .fetch_add(1, Ordering::Relaxed);
        self.maybe_sleep();

        let mut guard = self.objects.write().unwrap_or_else(|e| e.into_inner());
        if guard.remove(key).is_some() {
            record_event("objstore", "mock_delete_object", format!("key={key}"), true);
            Ok(())
        } else {
            Err(ObjStoreError::NotFound(key.to_string()))
        }
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<ObjectMeta>, ObjStoreError> {
        if prefix.contains('\\') || prefix.contains('\0') {
            return Err(ObjStoreError::InvalidUri(format!(
                "invalid list prefix '{prefix}'"
            )));
        }
        self.counters
            .list_prefix_calls
            .fetch_add(1, Ordering::Relaxed);
        self.maybe_sleep();

        let guard = self.objects.read().unwrap_or_else(|e| e.into_inner());
        let out = guard
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(_, v)| v.meta.clone())
            .collect();
        Ok(out)
    }
}
