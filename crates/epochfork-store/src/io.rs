//! Cross-platform async-capable random-access shard I/O:
//! - Windows x86_64: Native `FILE_FLAG_OVERLAPPED` with per-request manual-reset Win32 events
//!   (`WaitForMultipleObjects` in chunks of `<= 64`, unbound to any IOCP so concurrent
//!   multi-threaded reads on one shared handle are completely thread-safe and cancel-drained).
//! - Linux/Colab x86_64: Zero-root `pread` (`FileExt::read_exact_at`)

use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Os(#[from] std::io::Error),
    #[error("unexpected EOF reading offset {offset} len {len} (file_len={file_len})")]
    UnexpectedEof {
        offset: u64,
        len: usize,
        file_len: u64,
    },
}

pub trait ShardIo: Send + Sync {
    fn file_len(&self) -> u64;
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError>;
    fn read_batch_at(&self, reqs: &mut [(u64, Vec<u8>)]) -> Result<(), IoError> {
        for (off, buf) in reqs.iter_mut() {
            self.read_exact_at(*off, buf)?;
        }
        Ok(())
    }
}

#[cfg(windows)]
mod win_iocp {
    use super::{IoError, ShardIo};
    use std::ffi::OsStr;
    use std::marker::PhantomData;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_HANDLE_EOF, ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, HANDLE,
        INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, GetFileSizeEx, ReadFile, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OVERLAPPED,
        FILE_FLAG_RANDOM_ACCESS, FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, ResetEvent, WaitForMultipleObjects, INFINITE,
    };

    /// Win32 `MAXIMUM_WAIT_OBJECTS` limit for `WaitForMultipleObjects`.
    const MAX_WAIT_OBJECTS: usize = 64;

    /// RAII wrapper around a Win32 manual-reset event `HANDLE`.
    struct EventHandle(HANDLE);

    impl EventHandle {
        fn create_manual_reset() -> Result<Self, IoError> {
            // SAFETY: Valid parameters for an unnamed manual-reset initially non-signaled event.
            let h = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
            if h.is_null() {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            Ok(Self(h))
        }

        fn raw(&self) -> HANDLE {
            self.0
        }

        fn reset(&self) -> Result<(), IoError> {
            // SAFETY: `self.0` is a valid event handle owned by `self`.
            let ok = unsafe { ResetEvent(self.0) };
            if ok == 0 {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            Ok(())
        }
    }

    impl Drop for EventHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Exclusively owned Win32 event handle.
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    struct BatchSlot {
        base_offset: u64,
        done: usize,
        total_len: usize,
        in_flight: bool,
        event: EventHandle,
        ov: Box<OVERLAPPED>,
    }

    /// Owns all per-slot events and heap-pinned `OVERLAPPED` structures for a chunk of `<= 64`
    /// async reads. Guarantees via `Drop` that every in-flight IRP in this chunk is individually
    /// cancelled (`CancelIoEx(handle, ov_ptr)`, NEVER NULL) and drained via
    /// `GetOverlappedResult(..., TRUE)` before any `OVERLAPPED`, `EventHandle`, or caller buffer
    /// is dropped.
    struct ChunkIoState<'a> {
        handle: HANDLE,
        slots: Vec<BatchSlot>,
        _bufs: PhantomData<&'a mut [(u64, Vec<u8>)]>,
    }

    impl ChunkIoState<'_> {
        fn cancel_and_drain(&mut self) {
            // 1. Cancel ONLY this chunk's in-flight IRPs (per-OVERLAPPED, never NULL).
            for slot in &mut self.slots {
                if slot.in_flight {
                    let ov_ptr: *mut OVERLAPPED = slot.ov.as_mut();
                    // SAFETY: `self.handle` is valid and `ov_ptr` is this slot's live OVERLAPPED.
                    unsafe {
                        CancelIoEx(self.handle, ov_ptr);
                    }
                }
            }
            // 2. Synchronously drain every in-flight IRP so the kernel finishes touching buffers
            //    and OVERLAPPED structs before Drop releases memory or closes event handles.
            for slot in &mut self.slots {
                if slot.in_flight {
                    let ov_ptr: *mut OVERLAPPED = slot.ov.as_mut();
                    let mut dummy: u32 = 0;
                    // SAFETY: `bWait = 1` blocks until the IRP finishes or completes cancellation.
                    unsafe {
                        let _ = GetOverlappedResult(self.handle, ov_ptr, &mut dummy, 1);
                    }
                    slot.in_flight = false;
                }
            }
        }
    }

    impl Drop for ChunkIoState<'_> {
        fn drop(&mut self) {
            self.cancel_and_drain();
        }
    }

    /// RAII guard for a single overlapped read in `read_exact_at`.
    struct SingleReadState<'a> {
        handle: HANDLE,
        in_flight: bool,
        event: EventHandle,
        ov: Box<OVERLAPPED>,
        _buf: PhantomData<&'a mut [u8]>,
    }

    impl SingleReadState<'_> {
        fn cancel_and_drain(&mut self) {
            if self.in_flight {
                let ov_ptr: *mut OVERLAPPED = self.ov.as_mut();
                // SAFETY: Cancel only this single OVERLAPPED and wait until kernel completes it.
                unsafe {
                    CancelIoEx(self.handle, ov_ptr);
                    let mut dummy: u32 = 0;
                    let _ = GetOverlappedResult(self.handle, ov_ptr, &mut dummy, 1);
                }
                self.in_flight = false;
            }
        }
    }

    impl Drop for SingleReadState<'_> {
        fn drop(&mut self) {
            self.cancel_and_drain();
        }
    }

    fn map_win32_read_err(err: u32, offset: u64, len: usize, file_len: u64) -> IoError {
        if err == ERROR_HANDLE_EOF {
            IoError::UnexpectedEof {
                offset,
                len,
                file_len,
            }
        } else {
            IoError::Os(std::io::Error::from_raw_os_error(err as i32))
        }
    }

    /// Issues `ReadFile` on `slot` until either the entire buffer has been read (`done == total_len`),
    /// an async IRP is pending (`slot.in_flight == true`), or an error occurs.
    fn submit_slot_until_pending_or_done(
        handle: HANDLE,
        file_len: u64,
        slot: &mut BatchSlot,
        buf: &mut [u8],
    ) -> Result<(), IoError> {
        while slot.done < slot.total_len {
            slot.event.reset()?;
            let cur_off = slot.base_offset + slot.done as u64;
            let rem_usize = slot.total_len - slot.done;
            let rem = rem_usize.min(u32::MAX as usize) as u32;

            // SAFETY: `OVERLAPPED` is a plain C struct; zero-init all fields before setting offset & event.
            *slot.ov = unsafe { std::mem::zeroed() };
            slot.ov.Anonymous.Anonymous.Offset = cur_off as u32;
            slot.ov.Anonymous.Anonymous.OffsetHigh = (cur_off >> 32) as u32;
            slot.ov.hEvent = slot.event.raw();

            let ov_ptr: *mut OVERLAPPED = slot.ov.as_mut();
            // SAFETY: `handle` is valid, `buf[slot.done..]` has at least `rem` writable bytes,
            // and `ov_ptr` is heap-pinned and drained by `ChunkIoState::drop` on any error.
            let res = unsafe {
                ReadFile(
                    handle,
                    buf.as_mut_ptr().add(slot.done),
                    rem,
                    ptr::null_mut(),
                    ov_ptr,
                )
            };
            if res == 0 {
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    slot.in_flight = true;
                    return Ok(());
                }
                return Err(map_win32_read_err(err, cur_off, rem_usize, file_len));
            }

            // Completed synchronously: retrieve exact transferred byte count via GetOverlappedResult(..., FALSE).
            let mut transferred: u32 = 0;
            // SAFETY: `ReadFile` returned non-zero (synchronously completed IRP).
            let ok = unsafe { GetOverlappedResult(handle, ov_ptr, &mut transferred, 0) };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                return Err(map_win32_read_err(err, cur_off, rem_usize, file_len));
            }
            if transferred == 0 {
                return Err(IoError::UnexpectedEof {
                    offset: cur_off,
                    len: rem_usize,
                    file_len,
                });
            }
            slot.done += transferred as usize;
        }
        Ok(())
    }

    pub struct WindowsIocpFile {
        handle: HANDLE,
        file_len: u64,
    }

    // SAFETY: `HANDLE` opened with `FILE_FLAG_OVERLAPPED` (and NEVER bound to an IOCP port)
    // supports concurrent positioned reads from multiple threads when each read supplies its
    // own `OVERLAPPED` struct and manual-reset Win32 event handle.
    unsafe impl Send for WindowsIocpFile {}
    unsafe impl Sync for WindowsIocpFile {}

    impl Drop for WindowsIocpFile {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: Valid file handle owned exclusively by this struct.
                unsafe {
                    CloseHandle(self.handle);
                }
            }
        }
    }

    impl WindowsIocpFile {
        pub fn open(path: &Path) -> Result<Self, IoError> {
            let wide: Vec<u16> = OsStr::new(path)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: Null-terminated UTF-16 path passed to `CreateFileW`.
            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    FILE_GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    ptr::null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                    ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE || handle.is_null() {
                return Err(IoError::Os(std::io::Error::last_os_error()));
            }
            let mut size: i64 = 0;
            // SAFETY: Valid file handle.
            let ok = unsafe { GetFileSizeEx(handle, &mut size) };
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(IoError::Os(err));
            }
            Ok(Self {
                handle,
                file_len: size as u64,
            })
        }
    }

    impl ShardIo for WindowsIocpFile {
        fn file_len(&self) -> u64 {
            self.file_len
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            if buf.is_empty() {
                return Ok(());
            }
            if offset
                .checked_add(buf.len() as u64)
                .map_or(true, |end| end > self.file_len)
            {
                return Err(IoError::UnexpectedEof {
                    offset,
                    len: buf.len(),
                    file_len: self.file_len,
                });
            }

            let mut state = SingleReadState {
                handle: self.handle,
                in_flight: false,
                event: EventHandle::create_manual_reset()?,
                ov: Box::new(unsafe { std::mem::zeroed() }),
                _buf: PhantomData::<&mut [u8]>,
            };

            let mut total_read = 0usize;
            while total_read < buf.len() {
                state.event.reset()?;
                let cur_off = offset + total_read as u64;
                let rem_usize = buf.len() - total_read;
                let rem = rem_usize.min(u32::MAX as usize) as u32;

                *state.ov = unsafe { std::mem::zeroed() };
                state.ov.Anonymous.Anonymous.Offset = cur_off as u32;
                state.ov.Anonymous.Anonymous.OffsetHigh = (cur_off >> 32) as u32;
                state.ov.hEvent = state.event.raw();

                let ov_ptr: *mut OVERLAPPED = state.ov.as_mut();
                // SAFETY: Valid handle, buffer slice, and heap-pinned OVERLAPPED struct.
                let res = unsafe {
                    ReadFile(
                        self.handle,
                        buf.as_mut_ptr().add(total_read),
                        rem,
                        ptr::null_mut(),
                        ov_ptr,
                    )
                };

                let mut bytes_read: u32 = 0;
                if res == 0 {
                    let err = unsafe { GetLastError() };
                    if err != ERROR_IO_PENDING {
                        return Err(map_win32_read_err(err, cur_off, rem_usize, self.file_len));
                    }
                    state.in_flight = true;
                    // SAFETY: `bWait = 1` blocks until this specific overlapped IRP completes.
                    let wait_ok =
                        unsafe { GetOverlappedResult(self.handle, ov_ptr, &mut bytes_read, 1) };
                    if wait_ok == 0 {
                        let werr = unsafe { GetLastError() };
                        if werr != ERROR_IO_INCOMPLETE {
                            state.in_flight = false;
                        } else {
                            state.cancel_and_drain();
                        }
                        return Err(map_win32_read_err(werr, cur_off, rem_usize, self.file_len));
                    }
                    state.in_flight = false;
                } else {
                    // Synchronous completion: fetch byte count via GetOverlappedResult(..., FALSE).
                    let ok =
                        unsafe { GetOverlappedResult(self.handle, ov_ptr, &mut bytes_read, 0) };
                    if ok == 0 {
                        let err = unsafe { GetLastError() };
                        return Err(map_win32_read_err(err, cur_off, rem_usize, self.file_len));
                    }
                }

                if bytes_read == 0 {
                    return Err(IoError::UnexpectedEof {
                        offset: cur_off,
                        len: rem_usize,
                        file_len: self.file_len,
                    });
                }
                total_read += bytes_read as usize;
            }

            Ok(())
        }

        /// Batched asynchronous Windows overlapped scatter read using per-request manual-reset
        /// Win32 events in chunks of `<= 64` (`MAXIMUM_WAIT_OBJECTS`). Keeps `self.handle`
        /// unbound to any IOCP so concurrent multi-threaded reads never collide, handles partial
        /// reads in a loop, and cancels + drains only this chunk's in-flight IRPs on any error.
        fn read_batch_at(&self, reqs: &mut [(u64, Vec<u8>)]) -> Result<(), IoError> {
            if reqs.is_empty() {
                return Ok(());
            }
            if reqs.len() == 1 {
                let (off, buf) = &mut reqs[0];
                return self.read_exact_at(*off, buf);
            }

            // Bounds-check all requests up front before issuing any I/O.
            for (off, buf) in reqs.iter() {
                if off
                    .checked_add(buf.len() as u64)
                    .map_or(true, |end| end > self.file_len)
                {
                    return Err(IoError::UnexpectedEof {
                        offset: *off,
                        len: buf.len(),
                        file_len: self.file_len,
                    });
                }
            }

            for chunk in reqs.chunks_mut(MAX_WAIT_OBJECTS) {
                let mut slots = Vec::with_capacity(chunk.len());
                for (off, buf) in chunk.iter() {
                    slots.push(BatchSlot {
                        base_offset: *off,
                        done: 0,
                        total_len: buf.len(),
                        in_flight: false,
                        event: EventHandle::create_manual_reset()?,
                        ov: Box::new(unsafe { std::mem::zeroed() }),
                    });
                }

                let mut state = ChunkIoState {
                    handle: self.handle,
                    slots,
                    _bufs: PhantomData::<&mut [(u64, Vec<u8>)]>,
                };

                // Issue async ReadFile for all non-empty slots in the chunk.
                for (i, (_, buf)) in chunk.iter_mut().enumerate() {
                    if let Err(e) = submit_slot_until_pending_or_done(
                        self.handle,
                        self.file_len,
                        &mut state.slots[i],
                        buf,
                    ) {
                        state.cancel_and_drain();
                        return Err(e);
                    }
                }

                // Wait on active events until every slot in this chunk completes.
                let mut wait_handles: Vec<HANDLE> = Vec::with_capacity(chunk.len());
                let mut wait_indices: Vec<usize> = Vec::with_capacity(chunk.len());
                loop {
                    wait_handles.clear();
                    wait_indices.clear();
                    for (idx, slot) in state.slots.iter().enumerate() {
                        if slot.in_flight {
                            wait_handles.push(slot.event.raw());
                            wait_indices.push(idx);
                        }
                    }
                    if wait_handles.is_empty() {
                        break;
                    }

                    // SAFETY: `wait_handles.len() <= MAX_WAIT_OBJECTS (64)` and every handle is valid.
                    let wait_rc = unsafe {
                        WaitForMultipleObjects(
                            wait_handles.len() as u32,
                            wait_handles.as_ptr(),
                            0,
                            INFINITE,
                        )
                    };
                    let ready_offset = wait_rc.wrapping_sub(WAIT_OBJECT_0);
                    if wait_rc < WAIT_OBJECT_0 || (ready_offset as usize) >= wait_handles.len() {
                        let err = std::io::Error::last_os_error();
                        state.cancel_and_drain();
                        return Err(IoError::Os(err));
                    }

                    let slot_idx = wait_indices[ready_offset as usize];
                    let cur_off =
                        state.slots[slot_idx].base_offset + state.slots[slot_idx].done as u64;
                    let rem_usize = state.slots[slot_idx].total_len - state.slots[slot_idx].done;
                    let ov_ptr: *mut OVERLAPPED = state.slots[slot_idx].ov.as_mut();

                    let mut transferred: u32 = 0;
                    // SAFETY: The slot's event was just signaled by `WaitForMultipleObjects`.
                    let ok =
                        unsafe { GetOverlappedResult(self.handle, ov_ptr, &mut transferred, 0) };
                    if ok == 0 {
                        let err = unsafe { GetLastError() };
                        if err != ERROR_IO_INCOMPLETE {
                            state.slots[slot_idx].in_flight = false;
                        }
                        state.cancel_and_drain();
                        return Err(map_win32_read_err(err, cur_off, rem_usize, self.file_len));
                    }
                    state.slots[slot_idx].in_flight = false;

                    if transferred == 0 {
                        state.cancel_and_drain();
                        return Err(IoError::UnexpectedEof {
                            offset: cur_off,
                            len: rem_usize,
                            file_len: self.file_len,
                        });
                    }

                    state.slots[slot_idx].done += transferred as usize;
                    if state.slots[slot_idx].done < state.slots[slot_idx].total_len {
                        // Partial read: advance offset/remaining and re-issue for this slot.
                        if let Err(e) = submit_slot_until_pending_or_done(
                            self.handle,
                            self.file_len,
                            &mut state.slots[slot_idx],
                            &mut chunk[slot_idx].1,
                        ) {
                            state.cancel_and_drain();
                            return Err(e);
                        }
                    }
                }
            }

            Ok(())
        }
    }

    pub fn open_shard_io(path: &Path) -> Result<Box<dyn ShardIo>, IoError> {
        Ok(Box::new(WindowsIocpFile::open(path)?))
    }
}

#[cfg(not(windows))]
mod posix_io {
    use super::{IoError, ShardIo};
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;

    pub struct PosixPreadFile {
        file: File,
        file_len: u64,
    }

    impl ShardIo for PosixPreadFile {
        fn file_len(&self) -> u64 {
            self.file_len
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            if buf.is_empty() {
                return Ok(());
            }
            if offset
                .checked_add(buf.len() as u64)
                .map_or(true, |end| end > self.file_len)
            {
                return Err(IoError::UnexpectedEof {
                    offset,
                    len: buf.len(),
                    file_len: self.file_len,
                });
            }
            self.file.read_exact_at(buf, offset).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    IoError::UnexpectedEof {
                        offset,
                        len: buf.len(),
                        file_len: self.file_len,
                    }
                } else {
                    IoError::Os(e)
                }
            })?;
            Ok(())
        }
    }

    pub fn open_shard_io(path: &Path) -> Result<Box<dyn ShardIo>, IoError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        Ok(Box::new(PosixPreadFile { file, file_len }))
    }
}

pub fn open_shard_io(path: &Path) -> Result<Box<dyn ShardIo>, IoError> {
    #[cfg(windows)]
    {
        win_iocp::open_shard_io(path)
    }
    #[cfg(not(windows))]
    {
        posix_io::open_shard_io(path)
    }
}
