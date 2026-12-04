pub mod cursor;
pub mod feistel;
pub mod ffi;

pub use cursor::StreamCursor;
pub use feistel::FeistelPermutation;
pub use ffi::{
    cpu_features, crc32c, delta_decode_bf16, delta_decode_fp32, delta_encode_bf16,
    delta_encode_fp32, minhash_tokens, ngram_hashes, pack_bfd, CpuFeatures, KernelError,
    FEAT_AVX2, FEAT_AVX512, FEAT_SSE42,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn zig_ffi_cpuid_and_crc32c() {
        let feat = cpu_features();
        assert!(feat.sse42(), "x86_64 host should expose SSE4.2");
        assert_eq!(crc32c(0, b"123456789"), 0xE306_9283);
    }

    #[test]
    fn zig_ffi_bf16_fp32_delta_roundtrip() {
        let base_bf16: Vec<u16> = (0..259u16).map(|i| i.wrapping_mul(251)).collect();
        let cur_bf16: Vec<u16> = base_bf16.iter().map(|&v| v.wrapping_add(1)).collect();
        let mut planes = vec![0u8; cur_bf16.len() * 2];
        let mut decoded = vec![0u16; cur_bf16.len()];
        delta_encode_bf16(&cur_bf16, &base_bf16, &mut planes).unwrap();
        delta_decode_bf16(&planes, &base_bf16, &mut decoded).unwrap();
        assert_eq!(cur_bf16, decoded);

        let base_fp32: Vec<u32> = (0..131i32)
            .map(|i| ((i - 65) as f32 * 0.125).to_bits())
            .collect();
        let cur_fp32: Vec<u32> = base_fp32
            .iter()
            .map(|&b| (f32::from_bits(b) + 1e-5).to_bits())
            .collect();
        let mut planes32 = vec![0u8; cur_fp32.len() * 4];
        let mut decoded32 = vec![0u32; cur_fp32.len()];
        delta_encode_fp32(&cur_fp32, &base_fp32, &mut planes32).unwrap();
        delta_decode_fp32(&planes32, &base_fp32, &mut decoded32).unwrap();
        assert_eq!(cur_fp32, decoded32);
    }

    #[test]
    fn feistel_exhaustive_bijection_and_invert() {
        let view_hash = *blake3::hash(b"test-view").as_bytes();
        for n in [1u64, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 1000, 4099] {
            let p = FeistelPermutation::new(n, &view_hash, 0, 42);
            let mut seen = HashSet::with_capacity(n as usize);
            for i in 0..n {
                let y = p.permute(i);
                assert!(y < n);
                assert!(seen.insert(y), "duplicate output {y} for n={n}");
                assert_eq!(p.invert(y), i, "invert mismatch for i={i}, n={n}");
            }
            assert_eq!(seen.len() as u64, n);
        }
    }

    #[test]
    fn feistel_different_epochs_produce_different_orders() {
        let view_hash = *blake3::hash(b"epoch-test").as_bytes();
        let p0 = FeistelPermutation::new(10_000, &view_hash, 0, 123);
        let p1 = FeistelPermutation::new(10_000, &view_hash, 1, 123);
        let same = (0..1000).filter(|&i| p0.permute(i) == p1.permute(i)).count();
        assert!(same < 10, "epochs 0 and 1 collided too often: {same}");
    }

    #[test]
    fn cursor_cbor_roundtrip() {
        let h = *blake3::hash(b"v1").as_bytes();
        let mut c = StreamCursor::initial(h, 999);
        c.epoch = 2;
        c.doc_cursor = 123_456;
        c.global_tokens_seen = 9_876_543;
        let bytes = c.to_cbor().unwrap();
        let c2 = StreamCursor::from_cbor(&bytes).unwrap();
        assert_eq!(c, c2);
    }
}
