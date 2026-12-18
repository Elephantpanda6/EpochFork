//! Cloud & local object-store abstraction, pure-Rust AWS SigV4 signer, HTTP/1.1 + TLS
//! byte-range coalescing, and process-safe NVMe tiered LRU caching for EpochFork.

pub mod http_range;
pub mod mock;
pub mod nvme_cache;
pub mod sigv4;
pub mod uri;

pub use http_range::{
    build_put_part_request, build_range_get_request, build_tls_client_config_with_roots,
    coalesce_ranges, parse_http_status_and_body, scatter_coalesced_slices,
    send_http_request_plain, send_http_request_tls, ByteRange, CoalescedMember, CoalescedRange,
    HttpRangeClientConfig, HttpResponse, LocalFsObjectStore,
};
pub use mock::{MockCallStats, MockObjectStore, MockObjectStoreConfig};
pub use nvme_cache::{CacheStats, NvmeCacheConfig, NvmeTieredCache};
pub use sigv4::{
    aws_uri_encode, current_amz_date, format_amz_date, hmac_sha256, sha256, sha256_hex,
    sign_request, Sha256, SigV4Credentials,
};
pub use uri::{validate_bucket_name, validate_object_key, ObjectScheme, ObjectUri};

use epochfork_core::{record_event, PathSafetyError};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;

/// Unified error type for all `epochfork-objstore` operations.
#[derive(Debug, Error)]
pub enum ObjStoreError {
    #[error("invalid object URI: {0}")]
    InvalidUri(String),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("path safety violation: {0}")]
    PathSafety(#[from] PathSafetyError),
    #[error("object not found: '{0}'")]
    NotFound(String),
    #[error(
        "byte range [{start}, {end_exclusive}) out of bounds for '{key}' (size {size_bytes} bytes)"
    )]
    OutOfRange {
        key: String,
        start: u64,
        end_exclusive: u64,
        size_bytes: u64,
    },
    #[error("invalid byte range: {0}")]
    InvalidRange(String),
    #[error("HTTP error status {status}: {detail}")]
    HttpStatus { status: u16, detail: String },
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("TLS error: {0}")]
    Tls(String),
    #[error("authentication/signing error: {0}")]
    Auth(String),
    #[error("NVMe cache error: {0}")]
    Cache(String),
    #[error("CBOR serialization error: {0}")]
    Cbor(String),
    #[error("injected failpoint error: {0}")]
    Failpoint(String),
    #[error("runtime invariant violation: {0}")]
    Invariant(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Metadata describing a stored object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectMeta {
    pub key: String,
    pub size_bytes: u64,
    pub etag: String,
    pub blake3_hex: String,
}

/// Receipt for a single uploaded part of a multipart upload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultipartPart {
    pub part_number: u32,
    pub etag: String,
    pub size_bytes: u64,
}

/// Pluggable object-store trait supporting byte-range reads, coalesced multi-range reads,
/// atomic object puts, multipart uploads, metadata queries, deletions, and prefix listing.
///
/// For async runtimes, wrap any `S: ObjectStore + 'static` in [`AsyncObjectStoreAdapter`].
pub trait ObjectStore: Send + Sync {
    /// Reads the exact half-open byte range `[range.start, range.end_exclusive)` of `key`.
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Vec<u8>, ObjStoreError>;

    /// Reads multiple byte ranges from `key`, coalescing nearby ranges within
    /// `max_gap_bytes` up to `max_span_bytes` per underlying Range-GET.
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
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let coalesced = coalesce_ranges(ranges, max_gap_bytes, max_span_bytes);
        let mut fetched = Vec::with_capacity(coalesced.len());
        for group in &coalesced {
            let bytes = if group.span.is_empty() {
                Vec::new()
            } else {
                self.get_range(key, group.span)?
            };
            fetched.push((group, bytes));
        }
        scatter_coalesced_slices(ranges.len(), &fetched)
    }

    /// Atomically writes `data` to `key`.
    fn put_object(&self, key: &str, data: &[u8]) -> Result<ObjectMeta, ObjStoreError>;

    /// Uploads `data` in chunks of `part_size_bytes` and commits atomically on completion.
    fn put_multipart(
        &self,
        key: &str,
        data: &[u8],
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError>;

    /// Fetches metadata for `key` without reading its entire payload into the caller.
    fn head_object(&self, key: &str) -> Result<ObjectMeta, ObjStoreError>;

    /// Deletes `key`, returning [`ObjStoreError::NotFound`] if it does not exist.
    fn delete_object(&self, key: &str) -> Result<(), ObjStoreError>;

    /// Lists all objects whose key starts with `prefix`, sorted lexicographically by key.
    fn list_prefix(&self, prefix: &str) -> Result<Vec<ObjectMeta>, ObjStoreError>;
}

impl<S: ObjectStore + ?Sized> ObjectStore for Arc<S> {
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Vec<u8>, ObjStoreError> {
        (**self).get_range(key, range)
    }

    fn get_ranges_coalesced(
        &self,
        key: &str,
        ranges: &[ByteRange],
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Vec<Vec<u8>>, ObjStoreError> {
        (**self).get_ranges_coalesced(key, ranges, max_gap_bytes, max_span_bytes)
    }

    fn put_object(&self, key: &str, data: &[u8]) -> Result<ObjectMeta, ObjStoreError> {
        (**self).put_object(key, data)
    }

    fn put_multipart(
        &self,
        key: &str,
        data: &[u8],
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError> {
        (**self).put_multipart(key, data, part_size_bytes)
    }

    fn head_object(&self, key: &str) -> Result<ObjectMeta, ObjStoreError> {
        (**self).head_object(key)
    }

    fn delete_object(&self, key: &str) -> Result<(), ObjStoreError> {
        (**self).delete_object(key)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<ObjectMeta>, ObjStoreError> {
        (**self).list_prefix(prefix)
    }
}

/// Async Tokio adapter wrapping any blocking [`ObjectStore`] via `tokio::task::spawn_blocking`
/// (zero `async_trait` proc-macro dependency).
#[derive(Debug, Clone)]
pub struct AsyncObjectStoreAdapter<S: ObjectStore + 'static> {
    inner: Arc<S>,
}

impl<S: ObjectStore + 'static> AsyncObjectStoreAdapter<S> {
    pub fn new(store: S) -> Self {
        Self {
            inner: Arc::new(store),
        }
    }

    pub fn from_arc(inner: Arc<S>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &Arc<S> {
        &self.inner
    }

    pub async fn get_range(&self, key: String, range: ByteRange) -> Result<Vec<u8>, ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.get_range(&key, range))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn get_ranges_coalesced(
        &self,
        key: String,
        ranges: Vec<ByteRange>,
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Vec<Vec<u8>>, ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            store.get_ranges_coalesced(&key, &ranges, max_gap_bytes, max_span_bytes)
        })
        .await
        .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn put_object(
        &self,
        key: String,
        data: Vec<u8>,
    ) -> Result<ObjectMeta, ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.put_object(&key, &data))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn put_multipart(
        &self,
        key: String,
        data: Vec<u8>,
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.put_multipart(&key, &data, part_size_bytes))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn head_object(&self, key: String) -> Result<ObjectMeta, ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.head_object(&key))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn delete_object(&self, key: String) -> Result<(), ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.delete_object(&key))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }

    pub async fn list_prefix(&self, prefix: String) -> Result<Vec<ObjectMeta>, ObjStoreError> {
        let store = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || store.list_prefix(&prefix))
            .await
            .map_err(|e| ObjStoreError::Protocol(format!("spawn_blocking join error: {e}")))?
    }
}

/// Configuration for [`TieredObjectStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TieredStoreConfig {
    pub max_coalesce_gap_bytes: u64,
    pub max_coalesce_span_bytes: u64,
    #[serde(default)]
    pub cache_full_puts: bool,
}

impl Default for TieredStoreConfig {
    fn default() -> Self {
        Self {
            max_coalesce_gap_bytes: 64 * 1024,
            max_coalesce_span_bytes: 8 * 1024 * 1024,
            cache_full_puts: false,
        }
    }
}

impl TieredStoreConfig {
    /// Validates tiered store coalescing thresholds fail-closed.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        if self.max_coalesce_span_bytes > 0
            && self.max_coalesce_gap_bytes > self.max_coalesce_span_bytes
        {
            return Err(ObjStoreError::InvalidConfig(
                "TieredStoreConfig::max_coalesce_gap_bytes exceeds max_coalesce_span_bytes".into(),
            ));
        }
        Ok(())
    }
}

/// Combines any [`ObjectStore`] backend with a process-safe [`NvmeTieredCache`] and
/// miss-only byte-range coalescing.
#[derive(Debug)]
pub struct TieredObjectStore<S: ObjectStore> {
    backend: S,
    cache: NvmeTieredCache,
    config: TieredStoreConfig,
}

impl<S: ObjectStore> TieredObjectStore<S> {
    /// Creates a new tiered store with validated configuration.
    pub fn new(
        backend: S,
        cache: NvmeTieredCache,
        config: TieredStoreConfig,
    ) -> Result<Self, ObjStoreError> {
        config.validate()?;
        Ok(Self {
            backend,
            cache,
            config,
        })
    }

    pub fn backend(&self) -> &S {
        &self.backend
    }

    pub fn cache(&self) -> &NvmeTieredCache {
        &self.cache
    }

    pub fn config(&self) -> &TieredStoreConfig {
        &self.config
    }

    /// Convenience helper using the configured default coalescing thresholds.
    pub fn get_ranges_default(
        &self,
        key: &str,
        ranges: &[ByteRange],
    ) -> Result<Vec<Vec<u8>>, ObjStoreError> {
        self.get_ranges_coalesced(
            key,
            ranges,
            self.config.max_coalesce_gap_bytes,
            self.config.max_coalesce_span_bytes,
        )
    }
}

impl<S: ObjectStore> ObjectStore for TieredObjectStore<S> {
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Vec<u8>, ObjStoreError> {
        validate_object_key(key)?;
        range.validate()?;
        if range.is_empty() {
            return Ok(Vec::new());
        }

        let cache_key = NvmeTieredCache::range_cache_key(key, range);
        if let Some(hit) = self.cache.get(&cache_key)? {
            return Ok(hit);
        }

        let fetched = self.backend.get_range(key, range)?;
        let _ = self.cache.put(&cache_key, &fetched)?;
        Ok(fetched)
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
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<Vec<u8>>> = vec![None; ranges.len()];
        let mut missed_indices: Vec<usize> = Vec::new();
        let mut missed_ranges: Vec<ByteRange> = Vec::new();

        for (idx, &r) in ranges.iter().enumerate() {
            if r.is_empty() {
                results[idx] = Some(Vec::new());
                continue;
            }
            let cache_key = NvmeTieredCache::range_cache_key(key, r);
            if let Some(hit) = self.cache.get(&cache_key)? {
                results[idx] = Some(hit);
            } else {
                missed_indices.push(idx);
                missed_ranges.push(r);
            }
        }

        if !missed_ranges.is_empty() {
            let fetched_misses = self.backend.get_ranges_coalesced(
                key,
                &missed_ranges,
                max_gap_bytes,
                max_span_bytes,
            )?;
            for ((&orig_idx, &range), data) in missed_indices
                .iter()
                .zip(missed_ranges.iter())
                .zip(fetched_misses.into_iter())
            {
                let cache_key = NvmeTieredCache::range_cache_key(key, range);
                let _ = self.cache.put(&cache_key, &data)?;
                results[orig_idx] = Some(data);
            }
        }

        record_event(
            "objstore",
            "tiered_get_ranges",
            format!(
                "key={key} total={} cache_hits={} backend_misses={}",
                ranges.len(),
                ranges.len().saturating_sub(missed_ranges.len()),
                missed_ranges.len()
            ),
            true,
        );

        let mut out = Vec::with_capacity(ranges.len());
        for (idx, slot) in results.into_iter().enumerate() {
            let bytes = slot.ok_or_else(|| {
                ObjStoreError::Protocol(format!("missing tiered range result for index {idx}"))
            })?;
            out.push(bytes);
        }
        Ok(out)
    }

    fn put_object(&self, key: &str, data: &[u8]) -> Result<ObjectMeta, ObjStoreError> {
        validate_object_key(key)?;
        let meta = self.backend.put_object(key, data)?;
        let _ = self.cache.invalidate_prefix(&format!("{key}@"))?;
        if self.config.cache_full_puts && !data.is_empty() {
            let full = ByteRange {
                start: 0,
                end_exclusive: data.len() as u64,
            };
            let _ = self
                .cache
                .put(&NvmeTieredCache::range_cache_key(key, full), data)?;
        }
        Ok(meta)
    }

    fn put_multipart(
        &self,
        key: &str,
        data: &[u8],
        part_size_bytes: usize,
    ) -> Result<(ObjectMeta, Vec<MultipartPart>), ObjStoreError> {
        validate_object_key(key)?;
        let res = self.backend.put_multipart(key, data, part_size_bytes)?;
        let _ = self.cache.invalidate_prefix(&format!("{key}@"))?;
        if self.config.cache_full_puts && !data.is_empty() {
            let full = ByteRange {
                start: 0,
                end_exclusive: data.len() as u64,
            };
            let _ = self
                .cache
                .put(&NvmeTieredCache::range_cache_key(key, full), data)?;
        }
        Ok(res)
    }

    fn head_object(&self, key: &str) -> Result<ObjectMeta, ObjStoreError> {
        self.backend.head_object(key)
    }

    fn delete_object(&self, key: &str) -> Result<(), ObjStoreError> {
        validate_object_key(key)?;
        self.backend.delete_object(key)?;
        let _ = self.cache.invalidate_prefix(&format!("{key}@"))?;
        Ok(())
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<ObjectMeta>, ObjStoreError> {
        self.backend.list_prefix(prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, MutexGuard};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);
    static FAILPOINT_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "epfk_objstore_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct FailpointTestGuard {
        _lock: MutexGuard<'static, ()>,
    }

    impl FailpointTestGuard {
        fn acquire() -> Self {
            let lock = FAILPOINT_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            Self::clear_known();
            Self { _lock: lock }
        }

        fn clear_known() {
            clear_failpoint("objstore.get_range.before_net");
            clear_failpoint("objstore.multipart.before_complete");
            clear_failpoint("objstore.cache.write");
        }
    }

    impl Drop for FailpointTestGuard {
        fn drop(&mut self) {
            Self::clear_known();
        }
    }

    #[test]
    fn uri_parsing_all_schemes_and_strict_path_safety() {
        let cases = [
            ("s3://train-bucket/shards/0001.epfk", ObjectScheme::S3, "train-bucket", "shards/0001.epfk"),
            ("gs://gcs-bucket/v2/index.cbor", ObjectScheme::Gcs, "gcs-bucket", "v2/index.cbor"),
            ("r2://r2-bucket/ckpts/step_10.epckpt", ObjectScheme::R2, "r2-bucket", "ckpts/step_10.epckpt"),
            ("az://container0/data/a.bin", ObjectScheme::Azure, "container0", "data/a.bin"),
            ("hf://org-name/repo/shard_0.epfk", ObjectScheme::HfHub, "org-name", "repo/shard_0.epfk"),
            ("file://local-root/sub/shard.epfk", ObjectScheme::LocalFile, "local-root", "sub/shard.epfk"),
            ("file:///sub/shard.epfk", ObjectScheme::LocalFile, "", "sub/shard.epfk"),
            ("mem://unit-bucket/k1/v1.bin", ObjectScheme::Memory, "unit-bucket", "k1/v1.bin"),
        ];

        for (raw, scheme, bucket, key) in cases {
            let parsed = ObjectUri::parse(raw).unwrap_or_else(|e| panic!("failed on {raw}: {e}"));
            assert_eq!(parsed.scheme, scheme);
            assert_eq!(parsed.bucket, bucket);
            assert_eq!(parsed.key, key);
            assert_eq!(parsed.endpoint_override, None);
            assert!(parsed.validate().is_ok());
        }

        let with_ep = ObjectUri::parse(
            "s3://minio-bucket/dir/blob.bin?endpoint=http://127.0.0.1:9000",
        )
        .unwrap();
        assert_eq!(
            with_ep.endpoint_override.as_deref(),
            Some("http://127.0.0.1:9000")
        );
        assert_eq!(
            with_ep.canonical_string(),
            "s3://minio-bucket/dir/blob.bin?endpoint=http://127.0.0.1:9000"
        );

        let prefix = ObjectUri::parse_prefix("s3://train-bucket/").unwrap();
        assert_eq!(prefix.bucket, "train-bucket");
        assert_eq!(prefix.key, "");

        for bad in [
            "",
            "http://example.com/a",
            "s3://",
            "s3://bucket",
            "s3://bucket/",
            "s3://../escape/file.bin",
            "s3://bucket/../../etc/passwd",
            "s3://bucket/a//b",
            "s3://bucket/a\\b",
            "s3://bucket/CON/file.bin",
            "s3://bucket/dir/nul.txt",
            "s3://bucket/file\0.bin",
            "s3://bucket/file.bin?endpoint=ftp://bad",
            "s3://bucket/file.bin?unknown=1",
            "file:////double/slash.bin",
        ] {
            assert!(
                ObjectUri::parse(bad).is_err(),
                "expected URI rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn sigv4_canonical_vector_and_session_token() {
        let creds = SigV4Credentials {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
            region: "us-east-1".into(),
            service: "s3".into(),
        };
        let headers = sign_request(
            &creds,
            "GET",
            "examplebucket.s3.amazonaws.com",
            "/test.txt",
            &[],
            &[("range", "bytes=0-9")],
            b"",
            "20130524T000000Z",
        )
        .unwrap();
        let auth = headers
            .iter()
            .find(|(k, _)| k == "authorization")
            .unwrap()
            .1
            .as_str();
        assert!(
            auth.contains(
                "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
            ),
            "unexpected auth header: {auth}"
        );

        let mut sts_creds = creds;
        sts_creds.session_token = Some("IQoJb3JpZ2luX2VjECoaCXVzLWVhc3QtMQ==".into());
        let sts_headers = sign_request(
            &sts_creds,
            "PUT",
            "examplebucket.s3.amazonaws.com",
            "/part 1.bin",
            &[("uploadId", "u/1"), ("partNumber", "2")],
            &[],
            b"payload-bytes",
            "20130524T000000Z",
        )
        .unwrap();
        assert!(sts_headers
            .iter()
            .any(|(k, _)| k == "x-amz-security-token"));
        assert!(sts_headers
            .iter()
            .find(|(k, _)| k == "authorization")
            .unwrap()
            .1
            .contains("x-amz-security-token"));
    }

    #[test]
    fn range_coalescing_merges_adjacent_and_respects_max_span() {
        // Out-of-order ranges: [200..250], [0..40], [50..90], [80..120], [500..520]
        let reqs = vec![
            ByteRange::new(200, 250).unwrap(),
            ByteRange::new(0, 40).unwrap(),
            ByteRange::new(50, 90).unwrap(),
            ByteRange::new(80, 120).unwrap(),
            ByteRange::new(500, 520).unwrap(),
        ];

        // With max_gap = 16, max_span = 128:
        // [0..40], [50..90], [80..120] coalesce into [0..120] (gap 10 <= 16, overlap, span 120 <= 128).
        // [200..250] is separated by gap 80 > 16 -> separate span.
        // [500..520] is separated by gap 250 > 16 -> separate span.
        let groups = coalesce_ranges(&reqs, 16, 128);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].span, ByteRange::new(0, 120).unwrap());
        assert_eq!(groups[0].members.len(), 3);
        assert_eq!(groups[1].span, ByteRange::new(200, 250).unwrap());
        assert_eq!(groups[2].span, ByteRange::new(500, 520).unwrap());

        // Verify scatter restores exact caller order.
        let backing: Vec<u8> = (0u8..=255).cycle().take(600).collect();
        let fetched: Vec<(&CoalescedRange, Vec<u8>)> = groups
            .iter()
            .map(|g| {
                (
                    g,
                    backing[g.span.start as usize..g.span.end_exclusive as usize].to_vec(),
                )
            })
            .collect();
        let scattered = scatter_coalesced_slices(reqs.len(), &fetched).unwrap();
        assert_eq!(scattered.len(), reqs.len());
        for (i, r) in reqs.iter().enumerate() {
            assert_eq!(
                scattered[i],
                backing[r.start as usize..r.end_exclusive as usize]
            );
        }
    }

    #[test]
    fn http_wire_formatting_and_chunked_parsing() {
        let get_req = build_range_get_request(
            "s3.local:9000",
            "/bucket/shard.epfk",
            Some(ByteRange::new(10, 20).unwrap()),
            &[("x-amz-date".into(), "20130524T000000Z".into())],
        )
        .unwrap();
        let get_str = std::str::from_utf8(&get_req).unwrap();
        assert!(get_str.starts_with("GET /bucket/shard.epfk HTTP/1.1\r\n"));
        assert!(get_str.contains("Host: s3.local:9000\r\n"));
        assert!(get_str.contains("Range: bytes=10-19\r\n"));

        // CR/LF header injection must be rejected.
        assert!(build_range_get_request(
            "s3.local\r\nEvil: 1",
            "/bucket/key",
            None,
            &[],
        )
        .is_err());

        let put_req = build_put_part_request(
            "s3.local",
            "/bucket/key?partNumber=1&uploadId=abc",
            b"part-body",
            &[],
        )
        .unwrap();
        let put_str = std::str::from_utf8(&put_req).unwrap();
        assert!(put_str.starts_with("PUT /bucket/key?partNumber=1&uploadId=abc HTTP/1.1\r\n"));
        assert!(put_str.contains("Content-Length: 9\r\n"));
        assert!(put_str.ends_with("\r\n\r\npart-body"));

        let raw_chunked = b"HTTP/1.1 206 Partial Content\r\nTransfer-Encoding: chunked\r\nETag: \"abc\"\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let resp = parse_http_status_and_body(raw_chunked).unwrap();
        assert_eq!(resp.status, 206);
        assert_eq!(resp.header("etag"), Some("\"abc\""));
        assert_eq!(resp.body, b"hello world");
    }

    #[tokio::test]
    async fn loopback_plain_http_range_get_roundtrip() {
        let _fp_guard = FailpointTestGuard::acquire();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 1024];
            let n = sock.read(&mut buf).await.unwrap();
            let req_text = String::from_utf8_lossy(&buf[..n]);
            assert!(req_text.contains("Range: bytes=4-7"));
            let resp = b"HTTP/1.1 206 Partial Content\r\nContent-Length: 4\r\n\r\nEFGH";
            sock.write_all(resp).await.unwrap();
            sock.shutdown().await.unwrap();
        });

        let req = build_range_get_request(
            &addr,
            "/bucket/obj.bin",
            Some(ByteRange::new(4, 8).unwrap()),
            &[],
        )
        .unwrap();
        let cfg = HttpRangeClientConfig::default();
        let resp = send_http_request_plain(&addr, &req, &cfg).await.unwrap();
        assert_eq!(resp.status, 206);
        assert_eq!(resp.body, b"EFGH");
        server.await.unwrap();
    }

    #[test]
    fn local_fs_object_store_range_multipart_list_and_delete() {
        let _fp_guard = FailpointTestGuard::acquire();
        let tmp = TempTestDir::new("local_fs");
        let store = LocalFsObjectStore::open_or_create(tmp.path()).unwrap();

        let payload: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let meta = store.put_object("shards/s0.epfk", &payload).unwrap();
        assert_eq!(meta.size_bytes, 1024);
        assert_eq!(store.head_object("shards/s0.epfk").unwrap(), meta);

        let slice = store
            .get_range("shards/s0.epfk", ByteRange::new(100, 164).unwrap())
            .unwrap();
        assert_eq!(slice, &payload[100..164]);

        // Out-of-range read must fail closed.
        assert!(matches!(
            store.get_range("shards/s0.epfk", ByteRange::new(1000, 1050).unwrap()),
            Err(ObjStoreError::OutOfRange { .. })
        ));

        // Path traversal must fail closed.
        assert!(store.put_object("../escape.bin", b"nope").is_err());

        // Multipart upload.
        let (mp_meta, parts) = store
            .put_multipart("ckpts/step_1.epckpt", &payload, 300)
            .unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(mp_meta.size_bytes, 1024);
        assert_eq!(parts[0].part_number, 1);
        assert_eq!(parts[3].size_bytes, 124);

        let listed = store.list_prefix("shards/").unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].key, "shards/s0.epfk");

        store.delete_object("shards/s0.epfk").unwrap();
        assert!(matches!(
            store.head_object("shards/s0.epfk"),
            Err(ObjStoreError::NotFound(_))
        ));
    }

    #[test]
    fn mock_object_store_multipart_and_failpoints() {
        let _fp_guard = FailpointTestGuard::acquire();
        let mock = MockObjectStore::new();
        let data: Vec<u8> = (0..500).map(|i| (i * 7 % 256) as u8).collect();

        // Armed multipart failpoint must abort BEFORE object becomes visible.
        register_failpoint(
            "objstore.multipart.before_complete",
            FailpointAction::Error("simulated_s3_complete_failure".into()),
        );
        let err = mock
            .put_multipart("ckpts/aborted.bin", &data, 128)
            .unwrap_err();
        assert!(matches!(err, ObjStoreError::Failpoint(_)));
        assert!(matches!(
            mock.head_object("ckpts/aborted.bin"),
            Err(ObjStoreError::NotFound(_))
        ));
        clear_failpoint("objstore.multipart.before_complete");

        // After clearing failpoint, multipart succeeds.
        let (meta, parts) = mock.put_multipart("ckpts/ok.bin", &data, 128).unwrap();
        assert_eq!(meta.size_bytes, 500);
        assert_eq!(parts.len(), 4);

        // Armed get_range failpoint must fire before returning bytes.
        register_failpoint(
            "objstore.get_range.before_net",
            FailpointAction::Error("injected_net_drop".into()),
        );
        let err = mock
            .get_range("ckpts/ok.bin", ByteRange::new(0, 16).unwrap())
            .unwrap_err();
        assert!(matches!(err, ObjStoreError::Failpoint(_)));
        clear_failpoint("objstore.get_range.before_net");

        // Coalesced read collapses 3 nearby ranges into 1 underlying network GET.
        mock.reset_stats();
        let slices = mock
            .get_ranges_coalesced(
                "ckpts/ok.bin",
                &[
                    ByteRange::new(0, 32).unwrap(),
                    ByteRange::new(40, 80).unwrap(),
                    ByteRange::new(90, 120).unwrap(),
                ],
                16,
                256,
            )
            .unwrap();
        assert_eq!(slices[0], &data[0..32]);
        assert_eq!(slices[1], &data[40..80]);
        assert_eq!(slices[2], &data[90..120]);
        let stats = mock.stats();
        assert_eq!(stats.coalesced_network_gets, 1);
        assert_eq!(stats.get_range_calls, 1);
    }

    #[tokio::test]
    async fn async_object_store_adapter_roundtrip() {
        let _fp_guard = FailpointTestGuard::acquire();
        let adapter = AsyncObjectStoreAdapter::new(MockObjectStore::new());
        let meta = adapter
            .put_object("async/doc.bin".into(), b"hello-async-world".to_vec())
            .await
            .unwrap();
        assert_eq!(meta.size_bytes, 17);
        let part = adapter
            .get_range("async/doc.bin".into(), ByteRange::new(6, 11).unwrap())
            .await
            .unwrap();
        assert_eq!(part, b"async");
        let list = adapter.list_prefix("async/".into()).await.unwrap();
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn nvme_cache_hits_lru_eviction_and_failpoint() {
        let _fp_guard = FailpointTestGuard::acquire();
        let tmp = TempTestDir::new("nvme_cache");
        // Capacity = 100 bytes: fits two 45-byte entries (90B), evicts LRU on third.
        let cfg = NvmeCacheConfig::new(tmp.path(), 100);
        let cache = NvmeTieredCache::open(cfg).unwrap();

        let a = vec![1u8; 45];
        let b = vec![2u8; 45];
        let c = vec![3u8; 45];

        assert!(cache.put("k_a", &a).unwrap());
        assert!(cache.put("k_b", &b).unwrap());

        // Touch k_a so k_b becomes the least-recently-used entry.
        assert_eq!(cache.get("k_a").unwrap(), Some(a.clone()));

        // Inserting k_c (45B) requires evicting k_b (leaving k_a + k_c = 90B <= 100B).
        assert!(cache.put("k_c", &c).unwrap());
        assert_eq!(cache.get("k_b").unwrap(), None);
        assert_eq!(cache.get("k_a").unwrap(), Some(a));
        assert_eq!(cache.get("k_c").unwrap(), Some(c));

        let stats = cache.stats().unwrap();
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.current_bytes, 90);
        assert_eq!(stats.entry_count, 2);
        assert!(stats.hits >= 3);
        assert!(stats.misses >= 1);

        // Oversized item (> max_bytes) is safely skipped without wiping existing entries.
        assert!(!cache.put("k_huge", &vec![9u8; 200]).unwrap());
        assert_eq!(cache.stats().unwrap().entry_count, 2);

        // Failpoint on cache write must fire cleanly.
        register_failpoint(
            "objstore.cache.write",
            FailpointAction::Error("nvme_full".into()),
        );
        assert!(matches!(
            cache.put("k_d", b"small"),
            Err(ObjStoreError::Failpoint(_))
        ));
        clear_failpoint("objstore.cache.write");
    }

    #[test]
    fn tiered_object_store_caches_hits_coalesces_misses_and_invalidates_on_put() {
        let _fp_guard = FailpointTestGuard::acquire();
        let tmp = TempTestDir::new("tiered_store");
        let mock = MockObjectStore::new();
        let payload: Vec<u8> = (0..256).map(|i| i as u8).collect();
        mock.put_object("shards/a.epfk", &payload).unwrap();
        mock.reset_stats();

        let cache = NvmeTieredCache::open(NvmeCacheConfig::new(tmp.path(), 4096)).unwrap();
        let tiered =
            TieredObjectStore::new(mock.clone(), cache, TieredStoreConfig::default()).unwrap();

        let r1 = ByteRange::new(0, 32).unwrap();
        let r2 = ByteRange::new(40, 72).unwrap();

        // First read of r1 misses cache and hits backend once.
        assert_eq!(tiered.get_range("shards/a.epfk", r1).unwrap(), &payload[0..32]);
        assert_eq!(mock.stats().get_range_calls, 1);

        // Second read of r1 hits NVMe cache -> zero additional backend calls!
        assert_eq!(tiered.get_range("shards/a.epfk", r1).unwrap(), &payload[0..32]);
        assert_eq!(mock.stats().get_range_calls, 1);

        // Coalesced read of [r1 (cached), r2 (miss)] fetches ONLY r2 from backend!
        let both = tiered
            .get_ranges_default("shards/a.epfk", &[r1, r2])
            .unwrap();
        assert_eq!(both[0], &payload[0..32]);
        assert_eq!(both[1], &payload[40..72]);
        assert_eq!(mock.stats().get_range_calls, 2);

        // Overwriting object invalidates cached ranges so readers never observe stale bytes.
        let updated: Vec<u8> = vec![0xAA; 256];
        tiered.put_object("shards/a.epfk", &updated).unwrap();
        assert_eq!(tiered.get_range("shards/a.epfk", r1).unwrap(), &updated[0..32]);
        assert_eq!(mock.stats().get_range_calls, 3);
    }

    #[test]
    fn config_validations_fail_closed() {
        assert!(HttpRangeClientConfig::default().validate().is_ok());
        assert!(HttpRangeClientConfig {
            connect_timeout_ms: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(HttpRangeClientConfig {
            max_parallel_parts: 0,
            ..Default::default()
        }
        .validate()
        .is_err());

        assert!(NvmeCacheConfig::default().validate().is_ok());
        assert!(NvmeCacheConfig::new("", 1024).validate().is_err());
        assert!(NvmeCacheConfig::new("cache", 0).validate().is_err());

        assert!(MockObjectStoreConfig::default().validate().is_ok());
        assert!(MockObjectStoreConfig {
            simulated_latency_ms: 100_000,
            ..Default::default()
        }
        .validate()
        .is_err());

        assert!(TieredStoreConfig::default().validate().is_ok());
        assert!(TieredStoreConfig {
            max_coalesce_gap_bytes: 1024,
            max_coalesce_span_bytes: 512,
            cache_full_puts: false,
        }
        .validate()
        .is_err());
    }

    #[tokio::test]
    async fn loopback_s3_http_sigv4_range_coalescing_multipart_and_nvme_cache_e2e() {
        use std::collections::{BTreeMap, HashMap};
        use tokio::net::TcpStream;
        use tokio::sync::oneshot;

        struct LoopbackS3State {
            objects: HashMap<String, Vec<u8>>,
            uploads: HashMap<String, (String, BTreeMap<u32, (String, Vec<u8>)>)>,
            next_upload_seq: u64,
            get_range_requests: usize,
            verified_sigv4_requests: usize,
            rejected_sigv4_requests: usize,
        }

        fn parse_query_pairs(query: &str) -> Vec<(&str, &str)> {
            if query.is_empty() {
                return Vec::new();
            }
            query
                .split('&')
                .filter(|p| !p.is_empty())
                .map(|pair| match pair.split_once('=') {
                    Some((k, v)) => (k, v),
                    None => (pair, ""),
                })
                .collect()
        }

        fn verify_sigv4_request(
            creds: &SigV4Credentials,
            method: &str,
            path: &str,
            query_pairs: &[(&str, &str)],
            headers: &HashMap<String, String>,
            body: &[u8],
        ) -> bool {
            let Some(auth) = headers.get("authorization") else {
                return false;
            };
            if !auth.starts_with("AWS4-HMAC-SHA256 ") {
                return false;
            }
            let Some(host) = headers.get("host") else {
                return false;
            };
            let Some(amz_date) = headers.get("x-amz-date") else {
                return false;
            };
            let Some(content_sha) = headers.get("x-amz-content-sha256") else {
                return false;
            };
            if content_sha != &sha256_hex(body) {
                return false;
            }
            if let Some(ref expected_tok) = creds.session_token {
                if headers.get("x-amz-security-token") != Some(expected_tok) {
                    return false;
                }
            }

            let Some(signed_part) = auth
                .split("SignedHeaders=")
                .nth(1)
                .and_then(|s| s.split(',').next())
            else {
                return false;
            };

            let mut extra_headers: Vec<(&str, &str)> = Vec::new();
            for hdr_name in signed_part.split(';') {
                let Some(val) = headers.get(hdr_name) else {
                    return false;
                };
                if !matches!(
                    hdr_name,
                    "host" | "x-amz-date" | "x-amz-content-sha256" | "x-amz-security-token"
                ) {
                    extra_headers.push((hdr_name, val.as_str()));
                }
            }

            let Ok(expected_headers) = sign_request(
                creds,
                method,
                host,
                path,
                query_pairs,
                &extra_headers,
                body,
                amz_date,
            ) else {
                return false;
            };

            expected_headers
                .iter()
                .find(|(k, _)| k == "authorization")
                .map(|(_, v)| v == auth)
                .unwrap_or(false)
        }

        async fn read_http_request(
            sock: &mut TcpStream,
        ) -> Result<(String, String, HashMap<String, String>, Vec<u8>), String> {
            let mut buf = Vec::with_capacity(4096);
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos;
                }
                let n = sock
                    .read(&mut chunk)
                    .await
                    .map_err(|e| format!("read header error: {e}"))?;
                if n == 0 {
                    return Err("EOF before HTTP header terminator".into());
                }
                buf.extend_from_slice(&chunk[..n]);
            };

            let header_str = std::str::from_utf8(&buf[..header_end])
                .map_err(|e| format!("non-UTF-8 request headers: {e}"))?;
            let mut lines = header_str.split("\r\n");
            let req_line = lines.next().ok_or_else(|| "empty request line".to_string())?;
            let mut parts = req_line.split_whitespace();
            let method = parts
                .next()
                .ok_or_else(|| "missing HTTP method".to_string())?
                .to_string();
            let target = parts
                .next()
                .ok_or_else(|| "missing HTTP target".to_string())?
                .to_string();

            let mut headers = HashMap::new();
            for line in lines {
                if line.is_empty() {
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                }
            }

            let content_length = headers
                .get("content-length")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let total_needed = header_end + 4 + content_length;
            while buf.len() < total_needed {
                let n = sock
                    .read(&mut chunk)
                    .await
                    .map_err(|e| format!("read body error: {e}"))?;
                if n == 0 {
                    return Err("EOF before full HTTP body".into());
                }
                buf.extend_from_slice(&chunk[..n]);
            }

            let body = buf[header_end + 4..total_needed].to_vec();
            Ok((method, target, headers, body))
        }

        fn build_signed_wire_request(
            method: &str,
            host: &str,
            path_and_query: &str,
            headers: &[(String, String)],
            body: &[u8],
        ) -> Vec<u8> {
            let mut has_host = false;
            let mut has_content_length = false;
            let mut has_connection = false;
            for (k, _) in headers {
                let lower = k.to_ascii_lowercase();
                if lower == "host" {
                    has_host = true;
                } else if lower == "content-length" {
                    has_content_length = true;
                } else if lower == "connection" {
                    has_connection = true;
                }
            }
            let mut req = Vec::with_capacity(256 + body.len());
            req.extend_from_slice(format!("{method} {path_and_query} HTTP/1.1\r\n").as_bytes());
            if !has_host {
                req.extend_from_slice(format!("Host: {host}\r\n").as_bytes());
            }
            if !has_content_length && (!body.is_empty() || method == "POST" || method == "PUT") {
                req.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
            }
            for (k, v) in headers {
                req.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
            }
            if !has_connection {
                req.extend_from_slice(b"Connection: close\r\n");
            }
            req.extend_from_slice(b"\r\n");
            req.extend_from_slice(body);
            req
        }

        let _fp_guard = FailpointTestGuard::acquire();
        let tmp = TempTestDir::new("loopback_s3_e2e");

        let creds = SigV4Credentials {
            access_key_id: "AKIAEPOCHFORKLOOPBACK".into(),
            secret_access_key: "epochfork-loopback-secret-key-0123456789".into(),
            session_token: Some("loopback-sts-token".into()),
            region: "us-east-1".into(),
            service: "s3".into(),
        };

        let state = Arc::new(Mutex::new(LoopbackS3State {
            objects: HashMap::new(),
            uploads: HashMap::new(),
            next_upload_seq: 1,
            get_range_requests: 0,
            verified_sigv4_requests: 0,
            rejected_sigv4_requests: 0,
        }));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let server_state = Arc::clone(&state);
        let server_creds = creds.clone();
        let server = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => {
                        break;
                    }
                    accepted = listener.accept() => {
                        let Ok((mut sock, _)) = accepted else {
                            break;
                        };
                        let Ok((method, target, headers, body)) = read_http_request(&mut sock).await else {
                            continue;
                        };
                        let (path, query_str) = match target.split_once('?') {
                            Some((p, q)) => (p, q),
                            None => (target.as_str(), ""),
                        };
                        let query_pairs = parse_query_pairs(query_str);
                        let sig_ok = verify_sigv4_request(
                            &server_creds,
                            &method,
                            path,
                            &query_pairs,
                            &headers,
                            &body,
                        );

                        let response: Vec<u8> = if !sig_ok {
                            let mut st = server_state.lock().unwrap_or_else(|e| e.into_inner());
                            st.rejected_sigv4_requests += 1;
                            b"HTTP/1.1 403 Forbidden\r\nContent-Length: 13\r\nConnection: close\r\n\r\nAccessDenied\n".to_vec()
                        } else {
                            let mut st = server_state.lock().unwrap_or_else(|e| e.into_inner());
                            st.verified_sigv4_requests += 1;
                            let find_q = |name: &str| -> Option<&str> {
                                query_pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
                            };

                            match method.as_str() {
                                "PUT" => {
                                    if let (Some(part_str), Some(upload_id)) =
                                        (find_q("partNumber"), find_q("uploadId"))
                                    {
                                        if let (Ok(part_num), Some((up_path, parts))) =
                                            (part_str.parse::<u32>(), st.uploads.get_mut(upload_id))
                                        {
                                            if up_path == path {
                                                let etag =
                                                    format!("\"{}\"", &sha256_hex(&body)[..32]);
                                                parts.insert(part_num, (etag.clone(), body));
                                                format!(
                                                    "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                                )
                                                .into_bytes()
                                            } else {
                                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                            }
                                        } else {
                                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                        }
                                    } else {
                                        let etag = format!("\"{}\"", &sha256_hex(&body)[..32]);
                                        st.objects.insert(path.to_string(), body);
                                        format!(
                                            "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                        )
                                        .into_bytes()
                                    }
                                }
                                "HEAD" => {
                                    if let Some(obj) = st.objects.get(path) {
                                        let etag = format!("\"{}\"", &sha256_hex(obj)[..32]);
                                        format!(
                                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {etag}\r\nConnection: close\r\n\r\n",
                                            obj.len()
                                        )
                                        .into_bytes()
                                    } else {
                                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                    }
                                }
                                "GET" => {
                                    if let Some(obj) = st.objects.get(path).cloned() {
                                        let etag = format!("\"{}\"", &sha256_hex(&obj)[..32]);
                                        if let Some(range_hdr) = headers.get("range") {
                                            let parsed = range_hdr
                                                .strip_prefix("bytes=")
                                                .and_then(|s| s.split_once('-'))
                                                .and_then(|(a, b)| {
                                                    Some((
                                                        a.parse::<usize>().ok()?,
                                                        b.parse::<usize>().ok()?,
                                                    ))
                                                });
                                            match parsed {
                                                Some((start, end_inc))
                                                    if start <= end_inc && end_inc < obj.len() =>
                                                {
                                                    st.get_range_requests += 1;
                                                    let slice = &obj[start..=end_inc];
                                                    let mut resp = format!(
                                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end_inc}/{}\r\nContent-Length: {}\r\nETag: {etag}\r\nConnection: close\r\n\r\n",
                                                        obj.len(),
                                                        slice.len()
                                                    )
                                                    .into_bytes();
                                                    resp.extend_from_slice(slice);
                                                    resp
                                                }
                                                _ => b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
                                            }
                                        } else {
                                            let mut resp = format!(
                                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: {etag}\r\nConnection: close\r\n\r\n",
                                                obj.len()
                                            )
                                            .into_bytes();
                                            resp.extend_from_slice(&obj);
                                            resp
                                        }
                                    } else {
                                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                    }
                                }
                                "POST" => {
                                    if find_q("uploads").is_some() {
                                        let upload_id = format!("up-{}", st.next_upload_seq);
                                        st.next_upload_seq += 1;
                                        st.uploads.insert(
                                            upload_id.clone(),
                                            (path.to_string(), BTreeMap::new()),
                                        );
                                        let xml = format!(
                                            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><InitiateMultipartUploadResult><UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                                        );
                                        format!(
                                            "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
                                            xml.len()
                                        )
                                        .into_bytes()
                                    } else if let Some(upload_id) = find_q("uploadId") {
                                        if let Some((up_path, parts)) = st.uploads.remove(upload_id)
                                        {
                                            if up_path == path {
                                                let part_count = parts.len();
                                                let mut combined = Vec::new();
                                                for (_, (_, part_bytes)) in parts {
                                                    combined.extend_from_slice(&part_bytes);
                                                }
                                                let final_etag = format!(
                                                    "\"{}-{part_count}\"",
                                                    &sha256_hex(&combined)[..32]
                                                );
                                                st.objects.insert(path.to_string(), combined);
                                                let xml = format!(
                                                    "<CompleteMultipartUploadResult><ETag>{final_etag}</ETag></CompleteMultipartUploadResult>"
                                                );
                                                format!(
                                                    "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{xml}",
                                                    xml.len()
                                                )
                                                .into_bytes()
                                            } else {
                                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                            }
                                        } else {
                                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                        }
                                    } else {
                                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
                                    }
                                }
                                _ => b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
                            }
                        };

                        let _ = sock.write_all(&response).await;
                        let _ = sock.shutdown().await;
                    }
                }
            }
        });

        let http_cfg = HttpRangeClientConfig::default();
        let amz_date = current_amz_date();

        // 1. Signed PUT /test-bucket/shards/s0.epfk over real loopback TCP HTTP/1.1.
        let payload: Vec<u8> = (0..2048).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        let put_path = "/test-bucket/shards/s0.epfk";
        let put_headers = sign_request(
            &creds,
            "PUT",
            &addr,
            put_path,
            &[],
            &[],
            &payload,
            &amz_date,
        )
        .unwrap();
        let put_req = build_put_part_request(&addr, put_path, &payload, &put_headers).unwrap();
        let put_resp = send_http_request_plain(&addr, &put_req, &http_cfg)
            .await
            .unwrap();
        assert_eq!(put_resp.status, 200);
        assert!(put_resp.header("etag").is_some());

        // 2. Signed HEAD /test-bucket/shards/s0.epfk verifying Content-Length without body.
        let head_headers =
            sign_request(&creds, "HEAD", &addr, put_path, &[], &[], b"", &amz_date).unwrap();
        let head_req = build_signed_wire_request("HEAD", &addr, put_path, &head_headers, b"");
        let mut head_sock = TcpStream::connect(&addr).await.unwrap();
        head_sock.write_all(&head_req).await.unwrap();
        head_sock.flush().await.unwrap();
        let mut head_raw = Vec::new();
        head_sock.read_to_end(&mut head_raw).await.unwrap();
        let head_text = std::str::from_utf8(&head_raw).unwrap();
        assert!(
            head_text.starts_with("HTTP/1.1 200 OK\r\n"),
            "unexpected HEAD response: {head_text}"
        );
        assert!(head_text.contains(&format!("Content-Length: {}\r\n", payload.len())));
        assert!(head_text.ends_with("\r\n\r\n"));

        // 3. Coalesced Range-GET + NVMe tiered cache cold miss -> populate -> warm hit pass.
        let cache = NvmeTieredCache::open(NvmeCacheConfig::new(tmp.path(), 64 * 1024)).unwrap();
        let ranges = [
            ByteRange::new(0, 64).unwrap(),
            ByteRange::new(72, 140).unwrap(),
            ByteRange::new(150, 220).unwrap(),
            ByteRange::new(1000, 1128).unwrap(),
        ];

        // Cold pass: all 4 ranges miss NVMe cache.
        let mut missed = Vec::new();
        for &r in &ranges {
            let ck = NvmeTieredCache::range_cache_key("shards/s0.epfk", r);
            assert_eq!(cache.get(&ck).unwrap(), None);
            missed.push(r);
        }

        // Coalesce 4 missed ranges (max_gap=32, max_span=512) -> 2 HTTP Range-GET spans:
        // [0..220] and [1000..1128].
        let groups = coalesce_ranges(&missed, 32, 512);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].span, ByteRange::new(0, 220).unwrap());
        assert_eq!(groups[1].span, ByteRange::new(1000, 1128).unwrap());

        let mut fetched_groups: Vec<(&CoalescedRange, Vec<u8>)> = Vec::with_capacity(groups.len());
        for group in &groups {
            let range_hdr = group.span.to_http_range_header().unwrap();
            let get_headers = sign_request(
                &creds,
                "GET",
                &addr,
                put_path,
                &[],
                &[("range", range_hdr.as_str())],
                b"",
                &amz_date,
            )
            .unwrap();
            let get_req =
                build_range_get_request(&addr, put_path, Some(group.span), &get_headers).unwrap();
            let get_resp = send_http_request_plain(&addr, &get_req, &http_cfg)
                .await
                .unwrap();
            assert_eq!(get_resp.status, 206);
            assert_eq!(get_resp.body.len(), group.span.len() as usize);
            fetched_groups.push((group, get_resp.body));
        }

        let slices = scatter_coalesced_slices(ranges.len(), &fetched_groups).unwrap();
        for (&r, slice) in ranges.iter().zip(slices.iter()) {
            assert_eq!(
                slice.as_slice(),
                &payload[r.start as usize..r.end_exclusive as usize]
            );
            let ck = NvmeTieredCache::range_cache_key("shards/s0.epfk", r);
            assert!(cache.put(&ck, slice).unwrap());
        }
        assert_eq!(
            state.lock().unwrap_or_else(|e| e.into_inner()).get_range_requests,
            2
        );

        // Warm pass: all 4 ranges hit NVMe cache with zero additional TCP Range-GETs!
        for &r in &ranges {
            let ck = NvmeTieredCache::range_cache_key("shards/s0.epfk", r);
            let cached = cache.get(&ck).unwrap().expect("expected NVMe cache hit");
            assert_eq!(
                cached.as_slice(),
                &payload[r.start as usize..r.end_exclusive as usize]
            );
        }
        assert_eq!(
            state.lock().unwrap_or_else(|e| e.into_inner()).get_range_requests,
            2
        );
        let cache_stats = cache.stats().unwrap();
        assert_eq!(cache_stats.misses, 4);
        assert_eq!(cache_stats.hits, 4);
        assert_eq!(cache_stats.writes, 4);
        assert_eq!(cache_stats.entry_count, 4);

        // 4. Full S3 Multipart Upload flow over loopback HTTP/1.1 with SigV4.
        let mp_path = "/test-bucket/ckpts/step_10.epckpt";
        let mp_payload: Vec<u8> = (0..1500).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();

        // 4a. POST /bucket/key?uploads -> <UploadId>up-1</UploadId>
        let init_headers = sign_request(
            &creds,
            "POST",
            &addr,
            mp_path,
            &[("uploads", "")],
            &[],
            b"",
            &amz_date,
        )
        .unwrap();
        let init_req = build_signed_wire_request(
            "POST",
            &addr,
            &format!("{mp_path}?uploads"),
            &init_headers,
            b"",
        );
        let init_resp = send_http_request_plain(&addr, &init_req, &http_cfg)
            .await
            .unwrap();
        assert_eq!(init_resp.status, 200);
        let init_xml = std::str::from_utf8(&init_resp.body).unwrap();
        let upload_id = init_xml
            .split("<UploadId>")
            .nth(1)
            .and_then(|s| s.split("</UploadId>").next())
            .expect("UploadId XML element")
            .to_string();
        assert_eq!(upload_id, "up-1");

        // 4b. PUT /bucket/key?partNumber=N&uploadId=up-1 (3 parts: 512 + 512 + 476 bytes)
        let mut complete_parts_xml = String::from("<CompleteMultipartUpload>");
        for (idx, chunk) in mp_payload.chunks(512).enumerate() {
            let part_num = (idx + 1).to_string();
            let part_headers = sign_request(
                &creds,
                "PUT",
                &addr,
                mp_path,
                &[
                    ("partNumber", part_num.as_str()),
                    ("uploadId", upload_id.as_str()),
                ],
                &[],
                chunk,
                &amz_date,
            )
            .unwrap();
            let part_target = format!("{mp_path}?partNumber={part_num}&uploadId={upload_id}");
            let part_req =
                build_put_part_request(&addr, &part_target, chunk, &part_headers).unwrap();
            let part_resp = send_http_request_plain(&addr, &part_req, &http_cfg)
                .await
                .unwrap();
            assert_eq!(part_resp.status, 200);
            let etag = part_resp.header("etag").expect("part ETag header");
            complete_parts_xml.push_str(&format!(
                "<Part><PartNumber>{part_num}</PartNumber><ETag>{etag}</ETag></Part>"
            ));
        }
        complete_parts_xml.push_str("</CompleteMultipartUpload>");

        // 4c. POST /bucket/key?uploadId=up-1 -> concatenates parts and stores final object
        let complete_headers = sign_request(
            &creds,
            "POST",
            &addr,
            mp_path,
            &[("uploadId", upload_id.as_str())],
            &[],
            complete_parts_xml.as_bytes(),
            &amz_date,
        )
        .unwrap();
        let complete_req = build_signed_wire_request(
            "POST",
            &addr,
            &format!("{mp_path}?uploadId={upload_id}"),
            &complete_headers,
            complete_parts_xml.as_bytes(),
        );
        let complete_resp = send_http_request_plain(&addr, &complete_req, &http_cfg)
            .await
            .unwrap();
        assert_eq!(complete_resp.status, 200);
        let complete_xml = std::str::from_utf8(&complete_resp.body).unwrap();
        assert!(complete_xml.contains("<CompleteMultipartUploadResult>"));

        // 4d. Signed Range-GET spanning all 3 uploaded parts [480..1060]
        let cross_range = ByteRange::new(480, 1060).unwrap();
        let cross_hdr = cross_range.to_http_range_header().unwrap();
        let verify_headers = sign_request(
            &creds,
            "GET",
            &addr,
            mp_path,
            &[],
            &[("range", cross_hdr.as_str())],
            b"",
            &amz_date,
        )
        .unwrap();
        let verify_req =
            build_range_get_request(&addr, mp_path, Some(cross_range), &verify_headers).unwrap();
        let verify_resp = send_http_request_plain(&addr, &verify_req, &http_cfg)
            .await
            .unwrap();
        assert_eq!(verify_resp.status, 206);
        assert_eq!(verify_resp.body, &mp_payload[480..1060]);

        // 5. Negative test: tampered SigV4 Authorization header must be rejected with 403.
        let mut tampered_headers = sign_request(
            &creds,
            "GET",
            &addr,
            put_path,
            &[],
            &[("range", "bytes=0-15")],
            b"",
            &amz_date,
        )
        .unwrap();
        if let Some((_, auth_val)) = tampered_headers
            .iter_mut()
            .find(|(k, _)| k == "authorization")
        {
            *auth_val = auth_val.replace("Signature=", "Signature=deadbeef");
        }
        let tampered_req = build_range_get_request(
            &addr,
            put_path,
            Some(ByteRange::new(0, 16).unwrap()),
            &tampered_headers,
        )
        .unwrap();
        let tampered_resp = send_http_request_plain(&addr, &tampered_req, &http_cfg)
            .await
            .unwrap();
        assert_eq!(tampered_resp.status, 403);

        // Shut down loopback S3 server cleanly and assert verified request totals.
        let _ = shutdown_tx.send(());
        server.await.unwrap();

        let final_state = state.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(final_state.verified_sigv4_requests, 10);
        assert_eq!(final_state.rejected_sigv4_requests, 1);
        assert_eq!(final_state.get_range_requests, 3);
    }
}
