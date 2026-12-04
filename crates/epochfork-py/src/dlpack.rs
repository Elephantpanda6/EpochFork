//! Zero-copy DLPack (C ABI v0.8) bridge handing EpochFork CPU & CUDA buffers
//! directly to PyTorch via `torch.from_dlpack(...)` with safe reference-counted lifetimes.

use epochfork_cuda::DeviceBuffer;
use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Arc;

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

pub enum BackingBuffer {
    CpuI64(Arc<Vec<i64>>),
    CpuI32(Arc<Vec<i32>>),
    Cuda(Arc<DeviceBuffer>),
}

struct ManagedContext {
    _backing: BackingBuffer,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
}

unsafe extern "C" fn dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let boxed = Box::from_raw(managed);
    if !boxed.manager_ctx.is_null() {
        let _ = Box::from_raw(boxed.manager_ctx as *mut ManagedContext);
    }
}

unsafe extern "C" fn capsule_destructor(capsule: *mut ffi::PyObject) {
    // Only invoke deleter if PyTorch did NOT consume the capsule (PyTorch renames it to "used_dltensor").
    let name_ptr = ffi::PyCapsule_GetName(capsule);
    if !name_ptr.is_null() {
        let name = CStr::from_ptr(name_ptr);
        if name.to_bytes() == b"dltensor" {
            let ptr = ffi::PyCapsule_GetPointer(capsule, b"dltensor\0".as_ptr() as *const c_char);
            if !ptr.is_null() {
                let managed = ptr as *mut DLManagedTensor;
                if let Some(del) = (*managed).deleter {
                    del(managed);
                }
            }
        }
    }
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
        let arc = Arc::new(data);
        let data_ptr = arc.as_ptr() as usize;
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
        let arc = Arc::new(data);
        let data_ptr = arc.as_ptr() as usize;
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

    #[pyo3(signature = (*, stream = None))]
    pub fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream; // Our copy stream event is already synchronized prior to handing out the batch.
        let backing_clone = match &self.backing {
            BackingBuffer::CpuI64(a) => BackingBuffer::CpuI64(Arc::clone(a)),
            BackingBuffer::CpuI32(a) => BackingBuffer::CpuI32(Arc::clone(a)),
            BackingBuffer::Cuda(a) => BackingBuffer::Cuda(Arc::clone(a)),
        };

        let mut shape_box = self.shape.clone().into_boxed_slice();
        let mut strides_box = self.strides.clone().into_boxed_slice();
        let shape_ptr = shape_box.as_mut_ptr();
        let strides_ptr = strides_box.as_mut_ptr();

        let ctx = Box::new(ManagedContext {
            _backing: backing_clone,
            _shape: shape_box,
            _strides: strides_box,
        });
        let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: self.data_ptr as *mut c_void,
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
                b"dltensor\0".as_ptr() as *const c_char,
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
