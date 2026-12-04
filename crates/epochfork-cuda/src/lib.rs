pub mod driver;
pub mod kernels;

pub use driver::{
    CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuModule, CuResult, CuStream,
    CudaContextHandle, CudaDeviceInfo, CudaError, CudaEvent, CudaFunction, CudaModule, CudaStream,
    DeviceBuffer, PinnedBuffer,
};
pub use kernels::EpochForkGpuKernels;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_driver_primary_ctx_pinned_roundtrip() {
        let count = match CudaContextHandle::device_count() {
            Ok(c) => c,
            Err(CudaError::DriverUnavailable(_)) => return, // CPU-only CI host
            Err(e) => panic!("unexpected CUDA error: {e}"),
        };
        assert!(count >= 1, "expected >=1 CUDA device");

        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        println!(
            "CUDA device 0: {} ({} MiB)",
            ctx.info().name,
            ctx.info().total_mem_bytes / (1024 * 1024)
        );
        let stream = ctx.create_stream().unwrap();

        let n = 65_536usize;
        let bytes = n * 4;
        let mut h_src = ctx.alloc_pinned(bytes).unwrap();
        let mut h_dst = ctx.alloc_pinned(bytes).unwrap();
        let d_buf = ctx.alloc_device(bytes).unwrap();

        for (i, chunk) in h_src.as_mut_slice().chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&((i as u32).wrapping_mul(2654435761)).to_le_bytes());
        }

        stream.copy_htod_async(&d_buf, &h_src, bytes).unwrap();
        stream.copy_dtoh_async(&mut h_dst, &d_buf, bytes).unwrap();
        let ev = stream.record_event().unwrap();
        ev.synchronize().unwrap();

        assert_eq!(h_src.as_slice(), h_dst.as_slice());
    }
}
