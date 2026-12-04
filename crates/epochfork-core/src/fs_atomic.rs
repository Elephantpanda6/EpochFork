//! Crash-safe, cross-platform atomic file write and replace helpers.
//!
//! Guarantees:
//! - Unique per-call temp files in the destination directory (`PID + monotonic counter`).
//! - Full data flush (`File::sync_all`) and explicit handle close before rename.
//! - NEVER calls `fs::remove_file(dest)` prior to rename (eliminating crash-loss windows
//!   and Windows NTFS `DELETE_PENDING` failures under concurrent readers).
//! - On Windows, uses `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`
//!   with bounded retry on transient `ERROR_SHARING_VIOLATION` / `ERROR_ACCESS_DENIED`.
//! - On Unix, performs atomic `fs::rename` followed by parent-directory `fsync`.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Generates a unique temporary file path in the same directory as `dest`.
pub fn unique_temp_path(dest: &Path, tag: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dest
        .file_name()
        .map(|s| s.to_string_lossy())
        .unwrap_or_else(|| "file".into());
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!(".{fname}.{tag}.{pid}.{seq}.tmp"))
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
        use std::os::windows::ffi::OsStrExt;
        use std::time::Duration;
        use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION};
        use windows_sys::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };

        let mut src_w: Vec<u16> = tmp.as_os_str().encode_wide().collect();
        src_w.push(0);
        let mut dst_w: Vec<u16> = dest.as_os_str().encode_wide().collect();
        dst_w.push(0);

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
            let transient = raw == ERROR_SHARING_VIOLATION || raw == ERROR_ACCESS_DENIED;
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
        if let Some(parent) = dest.parent() {
            if !parent.as_os_str().is_empty() {
                if let Ok(dir) = std::fs::File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
        }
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
    let tmp = unique_temp_path(dest, "atomic");
    let mut guard = TempCleanupGuard::new(tmp.clone());
    {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    atomic_replace(&tmp, dest)?;
    guard.disarm();
    Ok(())
}
