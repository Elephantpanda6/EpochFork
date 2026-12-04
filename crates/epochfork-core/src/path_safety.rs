//! Centralized, fail-closed cross-platform (Windows + POSIX) path-segment validation.
//! Shared across `epochfork-store`, `epochfork-ckpt`, `epochfork-lineage`, `epochfork-net`,
//! `epochfork-cli`, and `epochfork-py` so path containment rules are identical everywhere.

use std::path::{Component, Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PathSafetyError {
    #[error("invalid {label} '{value}': {reason}")]
    Invalid {
        label: &'static str,
        value: String,
        reason: &'static str,
    },
}

/// Returns `true` if `name` (or its stem before the first `.`) is a Windows reserved device name
/// (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`, case-insensitive).
pub fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Validates a single safe filename / directory component (`run_id`, `branch`, `data_file`, etc.).
/// Allows ASCII `[A-Za-z0-9._@-]` (max 255 bytes), rejecting empty, `.`, `..`, trailing `.`,
/// path separators (`/`, `\`), Windows drive/ADS prefixes (`:`), NUL bytes, non-normal path
/// components, and Windows reserved device names.
pub fn validate_path_component<'a>(
    label: &'static str,
    value: &'a str,
) -> Result<&'a str, PathSafetyError> {
    let err = |reason: &'static str| PathSafetyError::Invalid {
        label,
        value: value.to_string(),
        reason,
    };

    if value.is_empty() {
        return Err(err("must not be empty"));
    }
    if value.len() > 255 {
        return Err(err("exceeds 255 bytes"));
    }
    if value == "." || value == ".." {
        return Err(err("must not be '.' or '..'"));
    }
    if value.ends_with('.') || value.ends_with(' ') {
        return Err(err("must not end with '.' or space"));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'@'))
    {
        return Err(err("contains disallowed characters (allowed: [A-Za-z0-9._@-])"));
    }
    if is_windows_reserved_name(value) {
        return Err(err("is a Windows reserved device name"));
    }

    let mut comps = Path::new(value).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(value),
        _ => Err(err("must be a single normal path component")),
    }
}

/// Validates a content-addressed `.epfk` shard identifier: exact 32 lowercase ASCII hex chars.
pub fn validate_shard_id(shard_id: &str) -> Result<&str, PathSafetyError> {
    if shard_id.len() == 32
        && shard_id
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        Ok(shard_id)
    } else {
        Err(PathSafetyError::Invalid {
            label: "shard_id",
            value: shard_id.to_string(),
            reason: "must be exactly 32 lowercase hex characters",
        })
    }
}

/// Validates a dataset view name (strict single path segment with no lossy sanitization aliasing).
pub fn validate_view_name(view_name: &str) -> Result<&str, PathSafetyError> {
    validate_path_component("view_name", view_name)
}

/// Validates a relative POSIX-style path (e.g. `steps/step_00000000.epckpt` or `HEAD.cbor`)
/// containing 1 or more `/`-separated validated path components, with no leading/trailing `/`,
/// no `\\`, no `:`, no `..`, no `.`, and no Windows reserved device names.
pub fn validate_rel_path(label: &'static str, rel: &str) -> Result<PathBuf, PathSafetyError> {
    let err = |reason: &'static str| PathSafetyError::Invalid {
        label,
        value: rel.to_string(),
        reason,
    };

    if rel.is_empty() {
        return Err(err("must not be empty"));
    }
    if rel.starts_with('/') || rel.ends_with('/') {
        return Err(err("must not start or end with '/'"));
    }
    if rel.contains('\\') || rel.contains(':') || rel.contains('\0') {
        return Err(err("must not contain '\\\\', ':', or NUL"));
    }

    let mut out = PathBuf::new();
    for seg in rel.split('/') {
        validate_path_component(label, seg).map_err(|e| match e {
            PathSafetyError::Invalid { reason, .. } => err(reason),
        })?;
        out.push(seg);
    }
    if out.as_os_str().is_empty() {
        return Err(err("resolved path is empty"));
    }
    Ok(out)
}
