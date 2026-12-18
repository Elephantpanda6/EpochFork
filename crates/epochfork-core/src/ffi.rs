//! Safe Rust FFI wrappers around the isolated x86_64 Zig SIMD kernel library.

use thiserror::Error;

pub const FEAT_SSE42: u32 = 1 << 0;
pub const FEAT_AVX2: u32 = 1 << 1;
pub const FEAT_AVX512: u32 = 1 << 2;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("length mismatch: {0}")]
    LengthMismatch(String),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub raw: u32,
}

impl CpuFeatures {
    pub fn sse42(self) -> bool {
        (self.raw & FEAT_SSE42) != 0
    }
    pub fn avx2(self) -> bool {
        (self.raw & FEAT_AVX2) != 0
    }
    pub fn avx512(self) -> bool {
        (self.raw & FEAT_AVX512) != 0
    }
    pub fn tier_name(self) -> &'static str {
        if self.avx512() {
            "x86_64_v4 (AVX-512)"
        } else if self.avx2() {
            "x86_64_v3 (AVX2+BMI2+SSE4.2)"
        } else if self.sse42() {
            "x86_64_v2 (SSE4.2)"
        } else {
            "x86_64 (Scalar)"
        }
    }
}

extern "C" {
    fn epfk_cpu_features() -> u32;
    fn epfk_delta_encode_bf16(cur: *const u16, base: *const u16, out_planes: *mut u8, n: usize);
    fn epfk_delta_decode_bf16(in_planes: *const u8, base: *const u16, out_cur: *mut u16, n: usize);
    fn epfk_delta_encode_fp32(cur: *const u32, base: *const u32, out_planes: *mut u8, n: usize);
    fn epfk_delta_decode_fp32(in_planes: *const u8, base: *const u32, out_cur: *mut u32, n: usize);
    fn epfk_crc32c(seed: u32, data: *const u8, len: usize) -> u32;
    fn epfk_pack_bfd(
        doc_lens: *const u32,
        n_docs: usize,
        seq_len: u32,
        out_bin_ids: *mut u32,
        scratch_rem: *mut u32,
        scratch_idx: *mut u32,
    ) -> usize;
    fn epfk_minhash_tokens(
        tokens: *const u32,
        n_tokens: usize,
        ngram_k: u32,
        n_perms: usize,
        out_sig: *mut u64,
    );
    fn epfk_ngram_hashes(
        tokens: *const u32,
        n_tokens: usize,
        ngram_k: u32,
        out_hashes: *mut u64,
    ) -> usize;

    // v2 high-throughput kernels (`kernels/cpu-x64/src/fast_v2.zig`)
    fn epfk_v2_delta_encode_bf16(
        cur_bytes: *const u8,
        base_bytes: *const u8,
        out_planes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_decode_bf16(
        in_planes: *const u8,
        base_bytes: *const u8,
        out_cur_bytes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_encode_fp16(
        cur_bytes: *const u8,
        base_bytes: *const u8,
        out_planes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_decode_fp16(
        in_planes: *const u8,
        base_bytes: *const u8,
        out_cur_bytes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_encode_fp32(
        cur_bytes: *const u8,
        base_bytes: *const u8,
        out_planes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_decode_fp32(
        in_planes: *const u8,
        base_bytes: *const u8,
        out_cur_bytes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_encode_fp8(
        cur_bytes: *const u8,
        base_bytes: *const u8,
        out_planes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_decode_fp8(
        in_planes: *const u8,
        base_bytes: *const u8,
        out_cur_bytes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_encode_int8(
        cur_bytes: *const u8,
        base_bytes: *const u8,
        out_planes: *mut u8,
        n: usize,
    );
    fn epfk_v2_delta_decode_int8(
        in_planes: *const u8,
        base_bytes: *const u8,
        out_cur_bytes: *mut u8,
        n: usize,
    );
    fn epfk_v2_crc32c(seed: u32, data: *const u8, len: usize) -> u32;
    fn epfk_v2_nthash_tokens(
        tokens: *const u32,
        n_tokens: usize,
        ngram_k: u32,
        out_hashes: *mut u64,
    ) -> usize;
    fn epfk_v2_superminhash_tokens(
        tokens: *const u32,
        n_tokens: usize,
        ngram_k: u32,
        n_perms: usize,
        out_sig: *mut u64,
    );
    fn epfk_pack_bfd_segtree(
        doc_lens: *const u32,
        n_docs: usize,
        seq_len: u32,
        out_bin_ids: *mut u32,
        scratch_rem: *mut u32,
        scratch_idx: *mut u32,
    ) -> usize;
    fn epfk_pack_ffd_segtree(
        doc_lens: *const u32,
        n_docs: usize,
        seq_len: u32,
        out_bin_ids: *mut u32,
        scratch_rem: *mut u32,
        scratch_idx: *mut u32,
    ) -> usize;
    fn epfk_philox_permute_batch(
        indices: *const u64,
        count: usize,
        domain_n: u64,
        seed: u64,
        epoch: u64,
        out_permuted: *mut u64,
    );
    fn epfk_philox_unpermute_batch(
        permuted: *const u64,
        count: usize,
        domain_n: u64,
        seed: u64,
        epoch: u64,
        out_indices: *mut u64,
    );
}

pub fn cpu_features() -> CpuFeatures {
    // SAFETY: Pure CPUID + XGETBV read with atomic caching in Zig core.
    CpuFeatures {
        raw: unsafe { epfk_cpu_features() },
    }
}

/// Hardware-accelerated CRC32C (Castagnoli) with scalar fallback.
pub fn crc32c(seed: u32, data: &[u8]) -> u32 {
    if data.is_empty() {
        return seed;
    }
    // SAFETY: `data` pointer is valid for `data.len()` bytes.
    unsafe { epfk_crc32c(seed, data.as_ptr(), data.len()) }
}

/// Lossless ordered-float ZigZag delta + 2-byte-plane transpose for BF16 (`u16` bits).
pub fn delta_encode_bf16(
    cur: &[u16],
    base: &[u16],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    if cur.len() != base.len() {
        return Err(KernelError::LengthMismatch(format!(
            "cur.len()={} != base.len()={}",
            cur.len(),
            base.len()
        )));
    }
    let expected = cur
        .len()
        .checked_mul(2)
        .ok_or_else(|| KernelError::InvalidArg("bf16 buffer overflow".into()))?;
    if out_planes.len() != expected {
        return Err(KernelError::LengthMismatch(format!(
            "out_planes.len()={} != {}",
            out_planes.len(),
            expected
        )));
    }
    if cur.is_empty() {
        return Ok(());
    }
    // SAFETY: Slice lengths verified above.
    unsafe {
        epfk_delta_encode_bf16(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), cur.len());
    }
    Ok(())
}

/// Inverse of `delta_encode_bf16` — reconstructs exact bit-identical `cur` BF16 bits.
pub fn delta_decode_bf16(
    in_planes: &[u8],
    base: &[u16],
    out_cur: &mut [u16],
) -> Result<(), KernelError> {
    if base.len() != out_cur.len() {
        return Err(KernelError::LengthMismatch(format!(
            "base.len()={} != out_cur.len()={}",
            base.len(),
            out_cur.len()
        )));
    }
    let expected = base
        .len()
        .checked_mul(2)
        .ok_or_else(|| KernelError::InvalidArg("bf16 buffer overflow".into()))?;
    if in_planes.len() != expected {
        return Err(KernelError::LengthMismatch(format!(
            "in_planes.len()={} != {}",
            in_planes.len(),
            expected
        )));
    }
    if base.is_empty() {
        return Ok(());
    }
    // SAFETY: Slice lengths verified above.
    unsafe {
        epfk_delta_decode_bf16(
            in_planes.as_ptr(),
            base.as_ptr(),
            out_cur.as_mut_ptr(),
            base.len(),
        );
    }
    Ok(())
}

/// Lossless ordered-float ZigZag delta + 4-byte-plane transpose for FP32 (`u32` bits).
pub fn delta_encode_fp32(
    cur: &[u32],
    base: &[u32],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    if cur.len() != base.len() {
        return Err(KernelError::LengthMismatch(format!(
            "cur.len()={} != base.len()={}",
            cur.len(),
            base.len()
        )));
    }
    let expected = cur
        .len()
        .checked_mul(4)
        .ok_or_else(|| KernelError::InvalidArg("fp32 buffer overflow".into()))?;
    if out_planes.len() != expected {
        return Err(KernelError::LengthMismatch(format!(
            "out_planes.len()={} != {}",
            out_planes.len(),
            expected
        )));
    }
    if cur.is_empty() {
        return Ok(());
    }
    // SAFETY: Slice lengths verified above.
    unsafe {
        epfk_delta_encode_fp32(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), cur.len());
    }
    Ok(())
}

/// Inverse of `delta_encode_fp32` — reconstructs exact bit-identical `cur` FP32 bits.
pub fn delta_decode_fp32(
    in_planes: &[u8],
    base: &[u32],
    out_cur: &mut [u32],
) -> Result<(), KernelError> {
    if base.len() != out_cur.len() {
        return Err(KernelError::LengthMismatch(format!(
            "base.len()={} != out_cur.len()={}",
            base.len(),
            out_cur.len()
        )));
    }
    let expected = base
        .len()
        .checked_mul(4)
        .ok_or_else(|| KernelError::InvalidArg("fp32 buffer overflow".into()))?;
    if in_planes.len() != expected {
        return Err(KernelError::LengthMismatch(format!(
            "in_planes.len()={} != {}",
            in_planes.len(),
            expected
        )));
    }
    if base.is_empty() {
        return Ok(());
    }
    // SAFETY: Slice lengths verified above.
    unsafe {
        epfk_delta_decode_fp32(
            in_planes.as_ptr(),
            base.as_ptr(),
            out_cur.as_mut_ptr(),
            base.len(),
        );
    }
    Ok(())
}

pub(crate) fn validate_pack_bfd_bounds(n: usize, seq_len: u32) -> Result<(), KernelError> {
    if seq_len == 0 {
        return Err(KernelError::InvalidArg("seq_len must be > 0".into()));
    }
    if n > u32::MAX as usize {
        return Err(KernelError::InvalidArg(format!(
            "doc_lens.len()={n} exceeds u32::MAX"
        )));
    }
    Ok(())
}

/// Best-Fit Decreasing sequence bin packing (zero-pad FlashAttention packing).
/// Returns `(num_bins, bin_ids)` where `bin_ids[i]` is the bin assigned to `doc_lens[i]`.
pub fn pack_bfd(doc_lens: &[u32], seq_len: u32) -> Result<(usize, Vec<u32>), KernelError> {
    let n = doc_lens.len();
    validate_pack_bfd_bounds(n, seq_len)?;
    if let Some((idx, &len)) = doc_lens.iter().enumerate().find(|(_, &l)| l > seq_len) {
        return Err(KernelError::InvalidArg(format!(
            "doc_lens[{idx}]={len} exceeds seq_len={seq_len}"
        )));
    }
    if n == 0 {
        return Ok((0, Vec::new()));
    }
    let mut bin_ids = vec![0u32; n];
    let mut scratch_rem = vec![0u32; n];
    let mut scratch_idx = vec![0u32; n];
    // SAFETY: All scratch buffers have length `n == doc_lens.len() <= u32::MAX`.
    let n_bins = unsafe {
        epfk_pack_bfd(
            doc_lens.as_ptr(),
            n,
            seq_len,
            bin_ids.as_mut_ptr(),
            scratch_rem.as_mut_ptr(),
            scratch_idx.as_mut_ptr(),
        )
    };
    Ok((n_bins, bin_ids))
}

/// Computes `n_perms` MinHash signature values over token k-grams.
pub fn minhash_tokens(tokens: &[u32], ngram_k: u32, n_perms: usize) -> Vec<u64> {
    let mut sig = vec![u64::MAX; n_perms];
    if tokens.is_empty() || ngram_k == 0 || n_perms == 0 {
        return sig;
    }
    // SAFETY: Buffer lengths verified.
    unsafe {
        epfk_minhash_tokens(tokens.as_ptr(), tokens.len(), ngram_k, n_perms, sig.as_mut_ptr());
    }
    sig
}

/// Computes all rolling k-gram 64-bit hashes (e.g., k=13 for eval-contamination filtering).
pub fn ngram_hashes(tokens: &[u32], ngram_k: u32) -> Vec<u64> {
    let k = ngram_k as usize;
    if k == 0 || tokens.len() < k {
        return Vec::new();
    }
    let count = tokens.len() - k + 1;
    let mut out = vec![0u64; count];
    // SAFETY: `out.len() == tokens.len() - k + 1`.
    let written = unsafe { epfk_ngram_hashes(tokens.as_ptr(), tokens.len(), ngram_k, out.as_mut_ptr()) };
    out.truncate(written);
    out
}

// ---------------------------------------------------------------------------
// Safe Rust wrappers around v2 high-throughput Zig kernels (`fast_v2.zig`)
// ---------------------------------------------------------------------------

fn validate_v2_delta_slices(
    a_name: &'static str,
    a_len: usize,
    b_name: &'static str,
    b_len: usize,
    out_name: &'static str,
    out_len: usize,
    elem_bytes: usize,
) -> Result<usize, KernelError> {
    if a_len != b_len {
        return Err(KernelError::LengthMismatch(format!(
            "{a_name}.len()={a_len} != {b_name}.len()={b_len}"
        )));
    }
    if out_len != a_len {
        return Err(KernelError::LengthMismatch(format!(
            "{out_name}.len()={out_len} != {a_len}"
        )));
    }
    if elem_bytes > 1 && (a_len % elem_bytes) != 0 {
        return Err(KernelError::InvalidArg(format!(
            "{a_name}.len()={a_len} is not a multiple of {elem_bytes}"
        )));
    }
    Ok(a_len / elem_bytes)
}

/// L2-tiled raw-byte ordered-float ZigZag delta + 2-byte-plane encode for BF16 (`len % 2 == 0`).
pub fn v2_delta_encode_bf16(
    cur: &[u8],
    base: &[u8],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("cur", cur.len(), "base", base.len(), "out_planes", out_planes.len(), 2)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `2 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_encode_bf16(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), n);
    }
    Ok(())
}

/// Inverse of [`v2_delta_encode_bf16`] on raw little-endian BF16 byte slices.
pub fn v2_delta_decode_bf16(
    in_planes: &[u8],
    base: &[u8],
    out_cur: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("in_planes", in_planes.len(), "base", base.len(), "out_cur", out_cur.len(), 2)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `2 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_decode_bf16(in_planes.as_ptr(), base.as_ptr(), out_cur.as_mut_ptr(), n);
    }
    Ok(())
}

/// L2-tiled raw-byte ordered-float ZigZag delta + 2-byte-plane encode for FP16 (`len % 2 == 0`).
pub fn v2_delta_encode_fp16(
    cur: &[u8],
    base: &[u8],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("cur", cur.len(), "base", base.len(), "out_planes", out_planes.len(), 2)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `2 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_encode_fp16(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), n);
    }
    Ok(())
}

/// Inverse of [`v2_delta_encode_fp16`] on raw little-endian FP16 byte slices.
pub fn v2_delta_decode_fp16(
    in_planes: &[u8],
    base: &[u8],
    out_cur: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("in_planes", in_planes.len(), "base", base.len(), "out_cur", out_cur.len(), 2)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `2 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_decode_fp16(in_planes.as_ptr(), base.as_ptr(), out_cur.as_mut_ptr(), n);
    }
    Ok(())
}

/// L2-tiled raw-byte ordered-float ZigZag delta + 4-byte-plane encode for FP32 (`len % 4 == 0`).
pub fn v2_delta_encode_fp32(
    cur: &[u8],
    base: &[u8],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("cur", cur.len(), "base", base.len(), "out_planes", out_planes.len(), 4)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `4 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_encode_fp32(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), n);
    }
    Ok(())
}

/// Inverse of [`v2_delta_encode_fp32`] on raw little-endian FP32 byte slices.
pub fn v2_delta_decode_fp32(
    in_planes: &[u8],
    base: &[u8],
    out_cur: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("in_planes", in_planes.len(), "base", base.len(), "out_cur", out_cur.len(), 4)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Byte lengths verified to equal `4 * n` above; kernel handles unaligned pointers.
    unsafe {
        epfk_v2_delta_decode_fp32(in_planes.as_ptr(), base.as_ptr(), out_cur.as_mut_ptr(), n);
    }
    Ok(())
}

/// Vectorized ordered-float ZigZag delta encode for FP8 (E4M3 / E5M2) bytes.
pub fn v2_delta_encode_fp8(
    cur: &[u8],
    base: &[u8],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("cur", cur.len(), "base", base.len(), "out_planes", out_planes.len(), 1)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Slice lengths verified equal to `n`.
    unsafe {
        epfk_v2_delta_encode_fp8(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), n);
    }
    Ok(())
}

/// Inverse of [`v2_delta_encode_fp8`] for FP8 (E4M3 / E5M2) bytes.
pub fn v2_delta_decode_fp8(
    in_planes: &[u8],
    base: &[u8],
    out_cur: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("in_planes", in_planes.len(), "base", base.len(), "out_cur", out_cur.len(), 1)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Slice lengths verified equal to `n`.
    unsafe {
        epfk_v2_delta_decode_fp8(in_planes.as_ptr(), base.as_ptr(), out_cur.as_mut_ptr(), n);
    }
    Ok(())
}

/// Vectorized ZigZag byte-delta encode for INT8 / U8 bytes.
pub fn v2_delta_encode_int8(
    cur: &[u8],
    base: &[u8],
    out_planes: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("cur", cur.len(), "base", base.len(), "out_planes", out_planes.len(), 1)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Slice lengths verified equal to `n`.
    unsafe {
        epfk_v2_delta_encode_int8(cur.as_ptr(), base.as_ptr(), out_planes.as_mut_ptr(), n);
    }
    Ok(())
}

/// Inverse of [`v2_delta_encode_int8`] for INT8 / U8 bytes.
pub fn v2_delta_decode_int8(
    in_planes: &[u8],
    base: &[u8],
    out_cur: &mut [u8],
) -> Result<(), KernelError> {
    let n = validate_v2_delta_slices("in_planes", in_planes.len(), "base", base.len(), "out_cur", out_cur.len(), 1)?;
    if n == 0 {
        return Ok(());
    }
    // SAFETY: Slice lengths verified equal to `n`.
    unsafe {
        epfk_v2_delta_decode_int8(in_planes.as_ptr(), base.as_ptr(), out_cur.as_mut_ptr(), n);
    }
    Ok(())
}

/// 3-way parallel hardware-dispatched CRC32C (Castagnoli) with GF(2) combine tables.
pub fn v2_crc32c(seed: u32, data: &[u8]) -> u32 {
    if data.is_empty() {
        return seed;
    }
    // SAFETY: `data` pointer is valid for `data.len()` bytes.
    unsafe { epfk_v2_crc32c(seed, data.as_ptr(), data.len()) }
}

/// Computes all rolling k-mer 64-bit hashes in strict O(N) time using `ntHash`.
pub fn v2_nthash_tokens(tokens: &[u32], ngram_k: u32) -> Vec<u64> {
    let k = ngram_k as usize;
    if k == 0 || tokens.len() < k {
        return Vec::new();
    }
    let count = tokens.len() - k + 1;
    let mut out = vec![0u64; count];
    // SAFETY: `out.len() == tokens.len() - k + 1`.
    let written =
        unsafe { epfk_v2_nthash_tokens(tokens.as_ptr(), tokens.len(), ngram_k, out.as_mut_ptr()) };
    out.truncate(written);
    out
}

/// Computes an `n_perms`-component SuperMinHash signature in O(N + m log m) expected time.
pub fn v2_superminhash_tokens(tokens: &[u32], ngram_k: u32, n_perms: usize) -> Vec<u64> {
    let mut sig = vec![u64::MAX; n_perms];
    if tokens.is_empty() || ngram_k == 0 || n_perms == 0 || n_perms > u32::MAX as usize {
        return sig;
    }
    // SAFETY: `tokens` and `sig` lengths verified above.
    unsafe {
        epfk_v2_superminhash_tokens(
            tokens.as_ptr(),
            tokens.len(),
            ngram_k,
            n_perms,
            sig.as_mut_ptr(),
        );
    }
    sig
}

/// O(N log B) Best-Fit Decreasing sequence packer (bit-exact parity with [`pack_bfd`]).
pub fn v2_pack_bfd_segtree(doc_lens: &[u32], seq_len: u32) -> Result<(usize, Vec<u32>), KernelError> {
    let n = doc_lens.len();
    validate_pack_bfd_bounds(n, seq_len)?;
    if let Some((idx, &len)) = doc_lens.iter().enumerate().find(|(_, &l)| l > seq_len) {
        return Err(KernelError::InvalidArg(format!(
            "doc_lens[{idx}]={len} exceeds seq_len={seq_len}"
        )));
    }
    if n == 0 {
        return Ok((0, Vec::new()));
    }
    let mut bin_ids = vec![0u32; n];
    let mut scratch_rem = vec![0u32; n];
    let mut scratch_idx = vec![0u32; n];
    // SAFETY: `bin_ids`, `scratch_rem`, and `scratch_idx` all have length `n == doc_lens.len() <= u32::MAX`.
    let n_bins = unsafe {
        epfk_pack_bfd_segtree(
            doc_lens.as_ptr(),
            n,
            seq_len,
            bin_ids.as_mut_ptr(),
            scratch_rem.as_mut_ptr(),
            scratch_idx.as_mut_ptr(),
        )
    };
    Ok((n_bins, bin_ids))
}

/// O(N log B) max-segment-tree First-Fit Decreasing sequence packer.
pub fn v2_pack_ffd_segtree(doc_lens: &[u32], seq_len: u32) -> Result<(usize, Vec<u32>), KernelError> {
    let n = doc_lens.len();
    validate_pack_bfd_bounds(n, seq_len)?;
    if let Some((idx, &len)) = doc_lens.iter().enumerate().find(|(_, &l)| l > seq_len) {
        return Err(KernelError::InvalidArg(format!(
            "doc_lens[{idx}]={len} exceeds seq_len={seq_len}"
        )));
    }
    if n == 0 {
        return Ok((0, Vec::new()));
    }
    let mut bin_ids = vec![0u32; n];
    let mut scratch_rem = vec![0u32; n];
    let mut scratch_idx = vec![0u32; n];
    // SAFETY: `bin_ids`, `scratch_rem`, and `scratch_idx` all have length `n == doc_lens.len() <= u32::MAX`.
    let n_bins = unsafe {
        epfk_pack_ffd_segtree(
            doc_lens.as_ptr(),
            n,
            seq_len,
            bin_ids.as_mut_ptr(),
            scratch_rem.as_mut_ptr(),
            scratch_idx.as_mut_ptr(),
        )
    };
    Ok((n_bins, bin_ids))
}

/// Batched 4-round cycle-walking Philox Feistel PRP over `[0 .. domain_n)`.
pub fn v2_philox_permute_batch(
    indices: &[u64],
    domain_n: u64,
    seed: u64,
    epoch: u64,
    out_permuted: &mut [u64],
) -> Result<(), KernelError> {
    if indices.len() != out_permuted.len() {
        return Err(KernelError::LengthMismatch(format!(
            "indices.len()={} != out_permuted.len()={}",
            indices.len(),
            out_permuted.len()
        )));
    }
    if indices.is_empty() {
        return Ok(());
    }
    if domain_n == 0 {
        return Err(KernelError::InvalidArg("domain_n must be > 0".into()));
    }
    // SAFETY: `indices` and `out_permuted` have equal non-zero length and `domain_n > 0`.
    unsafe {
        epfk_philox_permute_batch(
            indices.as_ptr(),
            indices.len(),
            domain_n,
            seed,
            epoch,
            out_permuted.as_mut_ptr(),
        );
    }
    Ok(())
}

/// Exact inverse of [`v2_philox_permute_batch`] for deterministic lineage/forensics replay.
pub fn v2_philox_unpermute_batch(
    permuted: &[u64],
    domain_n: u64,
    seed: u64,
    epoch: u64,
    out_indices: &mut [u64],
) -> Result<(), KernelError> {
    if permuted.len() != out_indices.len() {
        return Err(KernelError::LengthMismatch(format!(
            "permuted.len()={} != out_indices.len()={}",
            permuted.len(),
            out_indices.len()
        )));
    }
    if permuted.is_empty() {
        return Ok(());
    }
    if domain_n == 0 {
        return Err(KernelError::InvalidArg("domain_n must be > 0".into()));
    }
    // SAFETY: `permuted` and `out_indices` have equal non-zero length and `domain_n > 0`.
    unsafe {
        epfk_philox_unpermute_batch(
            permuted.as_ptr(),
            permuted.len(),
            domain_n,
            seed,
            epoch,
            out_indices.as_mut_ptr(),
        );
    }
    Ok(())
}
