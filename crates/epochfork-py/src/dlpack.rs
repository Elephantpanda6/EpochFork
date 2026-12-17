//! Zero-copy DLPack (C ABI v0.8) bridge handing EpochFork CPU & CUDA buffers
//! directly to PyTorch via `torch.from_dlpack(...)` with safe reference-counted lifetimes.

use epochfork_cuda::DeviceBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::{c_void, CStr};
use std::sync::{mpsc, Arc, OnceLock};

/// Dedicated background worker for freeing `Arc<DeviceBuffer>` asynchronously outside
/// the Python GIL so `dlpack_deleter` never triggers synchronous `cuMemFree_v2` stalls
/// under the GIL or during CUDA Graph capture.
fn cuda_async_free_tx() -> &'static mpsc::Sender<Arc<DeviceBuffer>> {
    static TX: OnceLock<mpsc::Sender<Arc<DeviceBuffer>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Arc<DeviceBuffer>>();
        let _ = std::thread::Builder::new()
            .name("epochfork-cuda-free".into())
            .spawn(move || {
                while let Ok(buf) = rx.recv() {
                    drop(buf);
                }
            });
        tx
    })
}

pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;

pub const K_DL_INT: u8 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

pub struct OwnedCpuBuffer<T> {
    raw: *mut [T],
}

// SAFETY: `OwnedCpuBuffer<T>` exclusively owns its heap slice allocation (freed only on final `Arc` drop).
// Cross-thread synchronization of reads/writes through DLPack pointers is coordinated by the DLPack consumer.
unsafe impl<T: Send> Send for OwnedCpuBuffer<T> {}
unsafe impl<T: Sync> Sync for OwnedCpuBuffer<T> {}

impl<T> OwnedCpuBuffer<T> {
    pub fn from_vec(data: Vec<T>) -> Self {
        let raw = Box::into_raw(data.into_boxed_slice());
        Self { raw }
    }

    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.raw as *mut T as *mut c_void
    }
}

impl<T> Drop for OwnedCpuBuffer<T> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was allocated via `Box::into_raw` and is uniquely owned by this buffer.
        unsafe {
            drop(Box::from_raw(self.raw));
        }
    }
}

pub enum BackingBuffer {
    CpuI64(Arc<OwnedCpuBuffer<i64>>),
    CpuI32(Arc<OwnedCpuBuffer<i32>>),
    Cuda(Arc<DeviceBuffer>),
}

impl BackingBuffer {
    fn as_mut_data_ptr(&self) -> *mut c_void {
        match self {
            BackingBuffer::CpuI64(buf) => buf.as_mut_ptr(),
            BackingBuffer::CpuI32(buf) => buf.as_mut_ptr(),
            BackingBuffer::Cuda(buf) => buf.device_ptr() as *mut c_void,
        }
    }
}

struct ManagedContext {
    backing: Option<BackingBuffer>,
    shape: *mut [i64],
    strides: *mut [i64],
}

impl Drop for ManagedContext {
    fn drop(&mut self) {
        if let Some(BackingBuffer::Cuda(dev)) = self.backing.take() {
            // Offload final GPU buffer drop off the GIL-holding deleter thread.
            if Arc::strong_count(&dev) == 1 {
                let _ = cuda_async_free_tx().send(dev);
            } else {
                drop(dev);
            }
        }
        // SAFETY: `shape` and `strides` were allocated via `Box::into_raw` in `__dlpack__`
        // and are exclusively owned by `ManagedContext` until `dlpack_deleter` frees it.
        unsafe {
            if !self.shape.is_null() {
                drop(Box::from_raw(self.shape));
            }
            if !self.strides.is_null() {
                drop(Box::from_raw(self.strides));
            }
        }
    }
}

unsafe extern "C" fn dlpack_deleter(managed: *mut DLManagedTensor) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if managed.is_null() {
            return;
        }
        let boxed = Box::from_raw(managed);
        if !boxed.manager_ctx.is_null() {
            let _ = Box::from_raw(boxed.manager_ctx as *mut ManagedContext);
        }
    }));
}

unsafe extern "C" fn capsule_destructor(capsule: *mut ffi::PyObject) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Only invoke deleter if PyTorch did NOT consume the capsule (PyTorch renames it to "used_dltensor").
        let name_ptr = ffi::PyCapsule_GetName(capsule);
        if !name_ptr.is_null() {
            let name = CStr::from_ptr(name_ptr);
            if name.to_bytes() == b"dltensor" {
                let ptr = ffi::PyCapsule_GetPointer(capsule, c"dltensor".as_ptr());
                if !ptr.is_null() {
                    let managed = ptr as *mut DLManagedTensor;
                    if let Some(del) = (*managed).deleter {
                        del(managed);
                    }
                }
            }
        }
    }));
}

#[pyclass(name = "DlpackBuffer")]
pub struct PyDlpackBuffer {
    backing: BackingBuffer,
    device: DLDevice,
    dtype: DLDataType,
    shape: Vec<i64>,
    strides: Vec<i64>,
    data_ptr: usize,
}

impl PyDlpackBuffer {
    pub fn from_cpu_i64(data: Vec<i64>, shape: Vec<i64>) -> Self {
        let strides = contiguous_strides(&shape);
        let arc = Arc::new(OwnedCpuBuffer::from_vec(data));
        let data_ptr = arc.as_mut_ptr() as usize;
        Self {
            backing: BackingBuffer::CpuI64(arc),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            dtype: DLDataType {
                code: K_DL_INT,
                bits: 64,
                lanes: 1,
            },
            shape,
            strides,
            data_ptr,
        }
    }

    pub fn from_cpu_i32(data: Vec<i32>, shape: Vec<i64>) -> Self {
        let strides = contiguous_strides(&shape);
        let arc = Arc::new(OwnedCpuBuffer::from_vec(data));
        let data_ptr = arc.as_mut_ptr() as usize;
        Self {
            backing: BackingBuffer::CpuI32(arc),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            dtype: DLDataType {
                code: K_DL_INT,
                bits: 32,
                lanes: 1,
            },
            shape,
            strides,
            data_ptr,
        }
    }

    pub fn from_cuda(buf: Arc<DeviceBuffer>, bits: u8, shape: Vec<i64>) -> Self {
        let strides = contiguous_strides(&shape);
        let data_ptr = buf.device_ptr() as usize;
        let ordinal = buf.device_ordinal();
        Self {
            backing: BackingBuffer::Cuda(buf),
            device: DLDevice {
                device_type: K_DL_CUDA,
                device_id: ordinal,
            },
            dtype: DLDataType {
                code: K_DL_INT,
                bits,
                lanes: 1,
            },
            shape,
            strides,
            data_ptr,
        }
    }
}

fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    let mut acc = 1i64;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i].max(1);
    }
    strides
}

#[pymethods]
impl PyDlpackBuffer {
    #[getter]
    pub fn data_ptr(&self) -> usize {
        self.data_ptr
    }

    #[getter]
    pub fn shape(&self) -> Vec<i64> {
        self.shape.clone()
    }

    pub fn __dlpack_device__(&self) -> (i32, i32) {
        (self.device.device_type, self.device.device_id)
    }

    #[pyo3(signature = (*, stream = None, max_version = None, dl_device = None, copy = None))]
    pub fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<PyObject>,
        max_version: Option<(i32, i32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = (stream, max_version); // Producer copy stream event is synchronized prior to handoff.
        if let Some((req_type, req_id)) = dl_device {
            if req_type != self.device.device_type || req_id != self.device.device_id {
                return Err(PyValueError::new_err(format!(
                    "EpochFork DlpackBuffer does not support cross-device dl_device transfer (have ({}, {}), requested ({req_type}, {req_id}))",
                    self.device.device_type, self.device.device_id
                )));
            }
        }
        if copy == Some(true) {
            return Err(PyValueError::new_err(
                "EpochFork DlpackBuffer only supports zero-copy export (copy=True unsupported)",
            ));
        }
        let backing_clone = match &self.backing {
            BackingBuffer::CpuI64(a) => BackingBuffer::CpuI64(Arc::clone(a)),
            BackingBuffer::CpuI32(a) => BackingBuffer::CpuI32(Arc::clone(a)),
            BackingBuffer::Cuda(a) => BackingBuffer::Cuda(Arc::clone(a)),
        };
        let data_ptr = backing_clone.as_mut_data_ptr();

        let shape_raw: *mut [i64] = Box::into_raw(self.shape.clone().into_boxed_slice());
        let strides_raw: *mut [i64] = Box::into_raw(self.strides.clone().into_boxed_slice());
        let shape_ptr = shape_raw as *mut i64;
        let strides_ptr = strides_raw as *mut i64;

        let ctx = Box::new(ManagedContext {
            backing: Some(backing_clone),
            shape: shape_raw,
            strides: strides_raw,
        });
        let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr,
                device: self.device,
                ndim: self.shape.len() as i32,
                dtype: self.dtype,
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_deleter),
        });
        let managed_ptr = Box::into_raw(managed) as *mut c_void;

        // SAFETY: Valid C pointer & capsule name `"dltensor"` per DLPack spec.
        let cap_ptr = unsafe {
            ffi::PyCapsule_New(
                managed_ptr,
                c"dltensor".as_ptr(),
                Some(capsule_destructor),
            )
        };
        if cap_ptr.is_null() {
            unsafe {
                dlpack_deleter(managed_ptr as *mut DLManagedTensor);
            }
            return Err(PyErr::fetch(py));
        }
        Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) })
    }
}
