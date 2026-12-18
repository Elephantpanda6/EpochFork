//! Cloud & local object-store URI parsing with fail-closed path-safety validation.

use crate::ObjStoreError;
use epochfork_core::{record_event, validate_path_component, validate_rel_path};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// Supported object-store URI schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ObjectScheme {
    S3,
    Gcs,
    R2,
    Azure,
    HfHub,
    LocalFile,
    Memory,
}

impl ObjectScheme {
    /// Canonical lowercase scheme identifier used when formatting URIs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::S3 => "s3",
            Self::Gcs => "gs",
            Self::R2 => "r2",
            Self::Azure => "az",
            Self::HfHub => "hf",
            Self::LocalFile => "file",
            Self::Memory => "mem",
        }
    }

    /// Parses a scheme token (case-insensitive) including standard aliases.
    pub fn parse(raw: &str) -> Result<Self, ObjStoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "s3" | "s3a" => Ok(Self::S3),
            "gs" | "gcs" => Ok(Self::Gcs),
            "r2" => Ok(Self::R2),
            "az" | "azure" | "abfs" | "abfss" => Ok(Self::Azure),
            "hf" | "hfhub" => Ok(Self::HfHub),
            "file" => Ok(Self::LocalFile),
            "mem" | "memory" => Ok(Self::Memory),
            other => Err(ObjStoreError::InvalidUri(format!(
                "unsupported object store scheme '{other}'"
            ))),
        }
    }
}

impl fmt::Display for ObjectScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validated object-store URI pointing to a specific bucket/container and relative object key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObjectUri {
    pub scheme: ObjectScheme,
    pub bucket: String,
    pub key: String,
    #[serde(default)]
    pub endpoint_override: Option<String>,
}

impl ObjectUri {
    /// Parses and validates an object URI of the form:
    /// `<scheme>://<bucket>/<key>[?endpoint=https://...]`
    ///
    /// For `file://` URIs, both `file://<bucket>/<key>` and `file:///<key>` (empty bucket)
    /// are accepted. All bucket and key segments are strictly validated against path traversal,
    /// backslashes, NUL bytes, control characters, and Windows reserved device names.
    pub fn parse(raw: &str) -> Result<Self, ObjStoreError> {
        let parsed = Self::parse_inner(raw, false);
        if let Err(ref e) = parsed {
            record_event("objstore", "uri_parse", format!("rejected: {e}"), false);
        }
        parsed
    }

    /// Like [`ObjectUri::parse`], but allows an empty `key` (useful for bucket/prefix roots).
    pub fn parse_prefix(raw: &str) -> Result<Self, ObjStoreError> {
        Self::parse_inner(raw, true)
    }

    fn parse_inner(raw: &str, allow_empty_key: bool) -> Result<Self, ObjStoreError> {
        if raw.is_empty() {
            return Err(ObjStoreError::InvalidUri("URI must not be empty".into()));
        }
        if raw.bytes().any(|b| b < 0x20 || b == 0x7F) {
            return Err(ObjStoreError::InvalidUri(
                "URI must not contain control characters or NUL".into(),
            ));
        }
        if raw.contains('#') {
            return Err(ObjStoreError::InvalidUri(
                "URI fragments ('#') are not permitted".into(),
            ));
        }

        let (without_query, endpoint_override) = match raw.split_once('?') {
            Some((base, query)) => {
                let endpoint = parse_query_endpoint(query)?;
                (base, endpoint)
            }
            None => (raw, None),
        };

        let (scheme_str, rest) = without_query.split_once("://").ok_or_else(|| {
            ObjStoreError::InvalidUri(format!("missing '://' scheme delimiter in '{raw}'"))
        })?;
        let scheme = ObjectScheme::parse(scheme_str)?;

        if rest.is_empty() {
            return Err(ObjStoreError::InvalidUri(format!(
                "missing authority/path in '{raw}'"
            )));
        }
        if rest.contains('\\') {
            return Err(ObjStoreError::InvalidUri(
                "URI path must not contain backslashes".into(),
            ));
        }

        let (bucket, key) = if scheme == ObjectScheme::LocalFile && rest.starts_with('/') {
            let trimmed = rest.trim_start_matches('/');
            // Reject multiple leading slashes beyond `file:///` (e.g. `file:////etc/passwd`).
            if rest.starts_with("//") {
                return Err(ObjStoreError::InvalidUri(
                    "file:// URI must not have empty leading segments".into(),
                ));
            }
            let key_clean = if allow_empty_key {
                trimmed.trim_end_matches('/')
            } else {
                trimmed
            };
            (String::new(), key_clean.to_string())
        } else {
            match rest.split_once('/') {
                Some((b, k)) => {
                    let key_clean = if allow_empty_key {
                        k.trim_end_matches('/')
                    } else {
                        k
                    };
                    (b.to_string(), key_clean.to_string())
                }
                None => (rest.to_string(), String::new()),
            }
        };

        let uri = Self {
            scheme,
            bucket,
            key,
            endpoint_override,
        };
        uri.validate_inner(allow_empty_key)?;
        Ok(uri)
    }

    /// Attaches a validated HTTP/HTTPS endpoint override (e.g. MinIO / R2 / custom S3 endpoint).
    pub fn with_endpoint_override(
        mut self,
        endpoint: impl Into<String>,
    ) -> Result<Self, ObjStoreError> {
        let ep = endpoint.into();
        validate_endpoint_override(&ep)?;
        self.endpoint_override = Some(ep);
        Ok(self)
    }

    /// Validates all URI fields fail-closed.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        self.validate_inner(false)
    }

    fn validate_inner(&self, allow_empty_key: bool) -> Result<(), ObjStoreError> {
        if self.scheme == ObjectScheme::LocalFile {
            if !self.bucket.is_empty() {
                validate_path_component("bucket", &self.bucket)?;
            }
        } else {
            validate_bucket_name(&self.bucket)?;
        }

        if self.key.is_empty() {
            if !allow_empty_key {
                return Err(ObjStoreError::InvalidUri(
                    "object key must not be empty".into(),
                ));
            }
        } else {
            validate_object_key(&self.key)?;
        }

        if let Some(ref ep) = self.endpoint_override {
            validate_endpoint_override(ep)?;
        }
        Ok(())
    }

    /// Returns the canonical URI string (including `?endpoint=...` when set).
    pub fn canonical_string(&self) -> String {
        let base = if self.scheme == ObjectScheme::LocalFile && self.bucket.is_empty() {
            format!("file:///{}", self.key)
        } else if self.key.is_empty() {
            format!("{}://{}", self.scheme.as_str(), self.bucket)
        } else {
            format!("{}://{}/{}", self.scheme.as_str(), self.bucket, self.key)
        };
        match &self.endpoint_override {
            Some(ep) => format!("{base}?endpoint={ep}"),
            None => base,
        }
    }
}

impl fmt::Display for ObjectUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_string())
    }
}

/// Validates a bucket/container name using strict cross-platform rules.
pub fn validate_bucket_name(bucket: &str) -> Result<&str, ObjStoreError> {
    if bucket.is_empty() {
        return Err(ObjStoreError::InvalidUri(
            "bucket name must not be empty".into(),
        ));
    }
    if bucket.len() > 255 {
        return Err(ObjStoreError::InvalidUri(
            "bucket name exceeds 255 bytes".into(),
        ));
    }
    validate_path_component("bucket", bucket)?;
    Ok(bucket)
}

/// Validates an object key as a strict relative POSIX path with zero traversal,
/// zero backslashes, zero colons/NULs, and zero Windows reserved device names.
pub fn validate_object_key(key: &str) -> Result<PathBuf, ObjStoreError> {
    if key.len() > 1024 {
        return Err(ObjStoreError::InvalidUri(
            "object key exceeds 1024 bytes".into(),
        ));
    }
    Ok(validate_rel_path("object_key", key)?)
}

fn parse_query_endpoint(query: &str) -> Result<Option<String>, ObjStoreError> {
    if query.is_empty() {
        return Err(ObjStoreError::InvalidUri(
            "empty query string is not permitted".into(),
        ));
    }
    let mut endpoint: Option<String> = None;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').ok_or_else(|| {
            ObjStoreError::InvalidUri(format!("malformed query parameter '{pair}'"))
        })?;
        match k {
            "endpoint" => {
                if endpoint.is_some() {
                    return Err(ObjStoreError::InvalidUri(
                        "duplicate 'endpoint' query parameter".into(),
                    ));
                }
                validate_endpoint_override(v)?;
                endpoint = Some(v.to_string());
            }
            other => {
                return Err(ObjStoreError::InvalidUri(format!(
                    "unsupported query parameter '{other}'"
                )));
            }
        }
    }
    Ok(endpoint)
}

fn validate_endpoint_override(ep: &str) -> Result<(), ObjStoreError> {
    if ep.is_empty() {
        return Err(ObjStoreError::InvalidUri(
            "endpoint_override must not be empty".into(),
        ));
    }
    if ep.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err(ObjStoreError::InvalidUri(
            "endpoint_override must not contain whitespace or control chars".into(),
        ));
    }
    let rest = ep
        .strip_prefix("https://")
        .or_else(|| ep.strip_prefix("http://"))
        .ok_or_else(|| {
            ObjStoreError::InvalidUri(format!(
                "endpoint_override '{ep}' must start with http:// or https://"
            ))
        })?;
    let host_port = rest.split('/').next().unwrap_or("");
    if host_port.is_empty() {
        return Err(ObjStoreError::InvalidUri(format!(
            "endpoint_override '{ep}' has empty host"
        )));
    }
    Ok(())
}
