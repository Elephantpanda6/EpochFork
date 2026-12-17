//! Cross-platform RAII exclusive file lock (`LockFileEx` on Windows, `flock` on Unix).
//!
//! Used to prevent multi-process concurrent writers from clobbering checkpoint blobs,
//! `HEAD.cbor`, or `run.epwal` BLAKE3 hash chains.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

/// An exclusively locked filesystem sentinel file. Lock is released automatically on `Drop`.
pub struct FileLock {
    file: File,
    path: PathBuf,
}

impl FileLock {
    /// Opens or creates `lock_path` and blocks until an exclusive lock is acquired.
    pub fn acquire_exclusive(lock_path: &Path) -> io::Result<Self> {
        let file = open_lock_file(lock_path)?;
        lock_file(&file, true)?;
        Ok(Self {
            file,
            path: lock_path.to_path_buf(),
        })
    }

    /// Opens or creates `lock_path` and attempts to acquire an exclusive lock without blocking.
    /// Returns `Ok(None)` if another process/handle already holds the lock.
    pub fn try_acquire_exclusive(lock_path: &Path) -> io::Result<Option<Self>> {
        let file = open_lock_file(lock_path)?;
        if lock_file(&file, false)? {
            Ok(Some(Self {
                file,
                path: lock_path.to_path_buf(),
            }))
        } else {
            Ok(None)
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = unlock_file(&self.file);
    }
}

fn open_lock_file(lock_path: &Path) -> io::Result<File> {
    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
}

#[cfg(windows)]
fn lock_file(file: &File, blocking: bool) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, ERROR_LOCK_VIOLATION};
    use windows_sys::Win32::Storage::FileSystem::{
        LockFileEx, LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let mut flags = LOCKFILE_EXCLUSIVE_LOCK;
    if !blocking {
        flags |= LOCKFILE_FAIL_IMMEDIATELY;
    }
    // Lock 1 byte at offset 0.
    // SAFETY: `file.as_raw_handle()` is a valid open file handle and `overlapped` is zero-initialized.
    let ok = unsafe { LockFileEx(file.as_raw_handle() as _, flags, 0, 1, 0, &mut overlapped) };
    if ok != 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    let raw = err.raw_os_error().unwrap_or(0) as u32;
    if !blocking && (raw == ERROR_LOCK_VIOLATION || raw == ERROR_IO_PENDING) {
        return Ok(false);
    }
    Err(err)
}

#[cfg(windows)]
fn unlock_file(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    // SAFETY: `file.as_raw_handle()` is valid and matches the 1-byte lock at offset 0.
    let ok = unsafe { UnlockFileEx(file.as_raw_handle() as _, 0, 1, 0, &mut overlapped) };
    if ok != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn lock_file(file: &File, blocking: bool) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    let mut op = libc::LOCK_EX;
    if !blocking {
        op |= libc::LOCK_NB;
    }
    loop {
        // SAFETY: `file.as_raw_fd()` is an open file descriptor owned by `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if !blocking && err.kind() == io::ErrorKind::WouldBlock {
            return Ok(false);
        }
        return Err(err);
    }
}

#[cfg(unix)]
fn unlock_file(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `file.as_raw_fd()` is an open file descriptor owned by `file`.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
