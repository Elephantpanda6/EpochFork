//! Crash-safe, cross-platform atomic file write and replace helpers.
//!
//! Guarantees:
//! - Short CSPRNG-suffixed temp filenames (<= 64 bytes) preventing Docker/K8s PID-1
//!   crash-restart `AlreadyExists` collisions and `NAME_MAX` (255B) overflows.
//! - Bounded retry on `AlreadyExists` when creating temp files.
//! - Full data flush (`File::sync_all`) and explicit handle close before rename.
//! - NEVER calls `fs::remove_file(dest)` prior to rename (eliminating crash-loss windows
//!   and Windows NTFS `DELETE_PENDING` failures under concurrent readers).
//! - On Windows, uses `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`
//!   with `\\?\` extended-length normalization and bounded retry on transient
//!   `ERROR_SHARING_VIOLATION` / `ERROR_ACCESS_DENIED` / `ERROR_USER_MAPPED_FILE`.
//! - On Unix, performs atomic `fs::rename` followed by parent-directory `fsync`
//!   (including `.` for bare relative filenames) propagating metadata sync errors.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn random_nonce_u64() -> u64 {
    let mut buf = [0u8; 8];
    if getrandom::getrandom(&mut buf).is_ok() {
        u64::from_le_bytes(buf)
    } else {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id() as u64;
        (pid << 32) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// Converts a Windows path to a NUL-terminated UTF-16 buffer, prepending `\\?\`
/// for absolute paths that could approach `MAX_PATH` (260 UTF-16 code units).
#[cfg(windows)]
pub fn to_windows_wide_path(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    let raw: Vec<u16> = path.as_os_str().encode_wide().collect();
    let already_extended = raw.len() >= 4
        && raw[0] == b'\\' as u16
        && raw[1] == b'\\' as u16
        && (raw[2] == b'?' as u16 || raw[2] == b'.' as u16)
        && raw[3] == b'\\' as u16;
    if !already_extended && raw.len() >= 240 && path.is_absolute() {
        let mut norm: Vec<u16> = raw
            .into_iter()
            .map(|c| if c == b'/' as u16 { b'\\' as u16 } else { c })
            .collect();
        let mut out = Vec::with_capacity(norm.len() + 9);
        if norm.len() >= 2 && norm[0] == b'\\' as u16 && norm[1] == b'\\' as u16 {
            // UNC path: \\server\share -> \\?\UNC\server\share
            out.extend("\\\\?\\UNC\\".encode_utf16());
            out.extend_from_slice(&norm[2..]);
        } else {
            out.extend("\\\\?\\".encode_utf16());
            out.append(&mut norm);
        }
        out.push(0);
        return out;
    }
    let mut out = raw;
    out.push(0);
    out
}

/// Generates a unique, `NAME_MAX`-safe temporary file path in the same directory as `dest`.
/// Total temp filename length is guaranteed `<= 64` bytes even when `dest`'s filename is 255 bytes.
pub fn unique_temp_path(dest: &Path, tag: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nonce = random_nonce_u64();
    let raw_fname = dest
        .file_name()
        .map(|s| s.to_string_lossy())
        .unwrap_or_else(|| "file".into());
    // Truncate stem & tag strictly to ASCII-safe short prefixes so filename <= 64 bytes.
    let short_stem: String = raw_fname
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(12)
        .collect();
    let short_tag: String = tag
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(8)
        .collect();
    let stem = if short_stem.is_empty() {
        "f"
    } else {
        short_stem.as_str()
    };
    let t = if short_tag.is_empty() {
        "t"
    } else {
        short_tag.as_str()
    };
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    // Max length: 1 + 12 + 1 + 8 + 1 + 10(pid) + 1 + 4(seq_mod) + 1 + 16(nonce_hex) + 4(.tmp) = 59 bytes <= 64
    let fname = format!(".{stem}.{t}.{pid}.{:04x}.{nonce:016x}.tmp", seq & 0xFFFF);
    parent.join(fname)
}

struct TempCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl TempCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Atomically replaces `dest` with `tmp` without ever unlinking `dest` first.
pub fn atomic_replace(tmp: &Path, dest: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::time::Duration;
        use windows_sys::Win32::Foundation::{
            ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_USER_MAPPED_FILE,
        };
        use windows_sys::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };

        let src_w = to_windows_wide_path(tmp);
        let dst_w = to_windows_wide_path(dest);

        let flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;
        let max_attempts = 8usize;
        for attempt in 0..max_attempts {
            // SAFETY: Both paths are NUL-terminated UTF-16 buffers valid for the duration of the call.
            let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), flags) };
            if ok != 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            let raw = err.raw_os_error().unwrap_or(0) as u32;
            let transient = raw == ERROR_SHARING_VIOLATION
                || raw == ERROR_ACCESS_DENIED
                || raw == ERROR_USER_MAPPED_FILE;
            if transient && attempt + 1 < max_attempts {
                std::thread::sleep(Duration::from_millis(2u64 << attempt.min(5)));
                continue;
            }
            return Err(err);
        }
        unreachable!()
    }

    #[cfg(not(windows))]
    {
        fs::rename(tmp, dest)?;
        let parent = match dest.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let dir = std::fs::File::open(parent)?;
        dir.sync_all()?;
        Ok(())
    }
}

/// Atomically writes `bytes` to `dest` via unique temp file -> `write_all` -> `sync_all` ->
/// handle close -> `atomic_replace`, cleaning up the temp file on any error.
pub fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    const MAX_CREATE_RETRIES: usize = 16;
    let mut tmp = unique_temp_path(dest, "atomic");
    let mut file = None;
    for attempt in 0..MAX_CREATE_RETRIES {
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => {
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempt + 1 < MAX_CREATE_RETRIES => {
                tmp = unique_temp_path(dest, "atomic");
            }
            Err(e) => return Err(e),
        }
    }
    let mut f = file.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to allocate unique temp file after retries",
        )
    })?;
    let mut guard = TempCleanupGuard::new(tmp.clone());
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    atomic_replace(&tmp, dest)?;
    guard.disarm();
    Ok(())
}
