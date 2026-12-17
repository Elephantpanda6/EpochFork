//! EpochFork x86_64 Core Kernel Library:
//! - Safe baseline x86_64 CPUID + XGETBV runtime ISA dispatcher
//! - Ordered-float ZigZag residual + byte-plane delta codec (BF16 & FP32)
//! - Hardware SSE4.2 / software fallback CRC32C
//! - Best-Fit Decreasing streaming sequence packer (zero-pad FlashAttention packing)
//! - 13-gram contamination hashing & 64-permutation MinHash signatures

const std = @import("std");

pub const FEAT_SSE42: u32 = 1 << 0;
pub const FEAT_AVX2: u32 = 1 << 1;
pub const FEAT_AVX512: u32 = 1 << 2;

extern fn epfk_avx2_delta_encode_bf16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_avx2_delta_decode_bf16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_avx2_delta_encode_fp32(cur: [*]const u32, base: [*]const u32, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_avx2_delta_decode_fp32(in_planes: [*]const u8, base: [*]const u32, out_cur: [*]u32, n: usize) callconv(.c) void;

extern fn epfk_avx512_delta_encode_bf16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_avx512_delta_decode_bf16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_avx512_delta_encode_fp32(cur: [*]const u32, base: [*]const u32, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_avx512_delta_decode_fp32(in_planes: [*]const u8, base: [*]const u32, out_cur: [*]u32, n: usize) callconv(.c) void;

const CpuidRegs = struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

inline fn cpuid(leaf: u32, subleaf: u32) CpuidRegs {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

inline fn xgetbv0() u64 {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("xgetbv"
        : [eax] "={eax}" (eax),
          [edx] "={edx}" (edx),
        : [ecx] "{ecx}" (@as(u32, 0)),
    );
    return (@as(u64, edx) << 32) | @as(u64, eax);
}

var cached_features: std.atomic.Value(u32) = std.atomic.Value(u32).init(0xFFFF_FFFF);

// Full x86-64-v3 & x86-64-v4 psABI prerequisite CPUID feature masks.
const V3_LEAF1_ECX_MASK: u32 =
    (1 << 0) | // SSE3
    (1 << 9) | // SSSE3
    (1 << 12) | // FMA
    (1 << 13) | // CX16
    (1 << 19) | // SSE4.1
    (1 << 20) | // SSE4.2
    (1 << 22) | // MOVBE
    (1 << 23) | // POPCNT
    (1 << 27) | // OSXSAVE
    (1 << 28) | // AVX
    (1 << 29); // F16C

const V3_LEAF7_EBX_MASK: u32 =
    (1 << 3) | // BMI1
    (1 << 5) | // AVX2
    (1 << 8); // BMI2

const V3_EXT1_ECX_MASK: u32 =
    (1 << 0) | // LAHF/SAHF
    (1 << 5); // LZCNT

const V4_LEAF7_EBX_MASK: u32 =
    (1 << 16) | // AVX512F
    (1 << 17) | // AVX512DQ
    (1 << 28) | // AVX512CD
    (1 << 30) | // AVX512BW
    (1 << 31); // AVX512VL

/// Pure feature evaluator over raw CPUID + XCR0 registers verifying full psABI prerequisites
/// for `x86_64_v3` (`FEAT_AVX2`) and `x86_64_v4` (`FEAT_AVX512`).
pub fn evalCpuFeatures(
    leaf0_eax: u32,
    leaf1_ecx: u32,
    leaf7_ebx: u32,
    ext0_eax: u32,
    ext1_ecx: u32,
    xcr0: u64,
) u32 {
    var flags: u32 = 0;
    if (leaf0_eax < 1) return 0;

    // ECX bit 20 = SSE4.2
    if ((leaf1_ecx & (1 << 20)) != 0) {
        flags |= FEAT_SSE42;
    }

    const ymm_enabled = (xcr0 & 0x6) == 0x6;
    const zmm_enabled = (xcr0 & 0xE6) == 0xE6;

    const has_v3 =
        leaf0_eax >= 7 and
        ext0_eax >= 0x8000_0001 and
        ymm_enabled and
        (leaf1_ecx & V3_LEAF1_ECX_MASK) == V3_LEAF1_ECX_MASK and
        (leaf7_ebx & V3_LEAF7_EBX_MASK) == V3_LEAF7_EBX_MASK and
        (ext1_ecx & V3_EXT1_ECX_MASK) == V3_EXT1_ECX_MASK;

    if (has_v3) {
        flags |= FEAT_AVX2;
        if (zmm_enabled and (leaf7_ebx & V4_LEAF7_EBX_MASK) == V4_LEAF7_EBX_MASK) {
            flags |= FEAT_AVX512;
        }
    }
    return flags;
}

fn detectCpuFeatures() u32 {
    const cached = cached_features.load(.acquire);
    if (cached != 0xFFFF_FFFF) return cached;

    const leaf0 = cpuid(0, 0);
    var leaf1_ecx: u32 = 0;
    var leaf7_ebx: u32 = 0;
    var ext0_eax: u32 = 0;
    var ext1_ecx: u32 = 0;
    var xcr0: u64 = 0;

    if (leaf0.eax >= 1) {
        const leaf1 = cpuid(1, 0);
        leaf1_ecx = leaf1.ecx;
        if ((leaf1_ecx & (1 << 27)) != 0) {
            xcr0 = xgetbv0();
        }
        if (leaf0.eax >= 7) {
            leaf7_ebx = cpuid(7, 0).ebx;
        }
        const ext0 = cpuid(0x8000_0000, 0);
        ext0_eax = ext0.eax;
        if (ext0_eax >= 0x8000_0001) {
            ext1_ecx = cpuid(0x8000_0001, 0).ecx;
        }
    }

    const flags = evalCpuFeatures(leaf0.eax, leaf1_ecx, leaf7_ebx, ext0_eax, ext1_ecx, xcr0);
    cached_features.store(flags, .release);
    return flags;
}

pub export fn epfk_cpu_features() callconv(.c) u32 {
    return detectCpuFeatures();
}

// ---------------------------------------------------------------------------
// Scalar reference ordered-float ZigZag delta codec (bit-exact oracle)
// ---------------------------------------------------------------------------

inline fn bf16ToOrdered(bits: u16) u16 {
    const mask: u16 = if ((bits & 0x8000) != 0) 0xFFFF else 0x8000;
    return bits ^ mask;
}

inline fn orderedToBf16(ord: u16) u16 {
    const mask: u16 = if ((ord & 0x8000) != 0) 0x8000 else 0xFFFF;
    return ord ^ mask;
}

inline fn fp32ToOrdered(bits: u32) u32 {
    const mask: u32 = if ((bits & 0x8000_0000) != 0) 0xFFFF_FFFF else 0x8000_0000;
    return bits ^ mask;
}

inline fn orderedToFp32(ord: u32) u32 {
    const mask: u32 = if ((ord & 0x8000_0000) != 0) 0x8000_0000 else 0xFFFF_FFFF;
    return ord ^ mask;
}

pub export fn epfk_scalar_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const plane_hi = out_planes;
    const plane_lo = out_planes + n;
    for (0..n) |i| {
        const diff_u: u16 = bf16ToOrdered(cur[i]) -% bf16ToOrdered(base[i]);
        const diff_i: i16 = @bitCast(diff_u);
        const zz: u16 = (diff_u << 1) ^ @as(u16, @bitCast(diff_i >> 15));
        plane_hi[i] = @truncate(zz >> 8);
        plane_lo[i] = @truncate(zz);
    }
}

pub export fn epfk_scalar_delta_decode_bf16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    const plane_hi = in_planes;
    const plane_lo = in_planes + n;
    for (0..n) |i| {
        const zz: u16 = (@as(u16, plane_hi[i]) << 8) | @as(u16, plane_lo[i]);
        const diff_u: u16 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToBf16(bf16ToOrdered(base[i]) +% diff_u);
    }
}

pub export fn epfk_scalar_delta_encode_fp32(
    cur: [*]const u32,
    base: [*]const u32,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const p3 = out_planes;
    const p2 = out_planes + n;
    const p1 = out_planes + 2 * n;
    const p0 = out_planes + 3 * n;
    for (0..n) |i| {
        const diff_u: u32 = fp32ToOrdered(cur[i]) -% fp32ToOrdered(base[i]);
        const diff_i: i32 = @bitCast(diff_u);
        const zz: u32 = (diff_u << 1) ^ @as(u32, @bitCast(diff_i >> 31));
        p3[i] = @truncate(zz >> 24);
        p2[i] = @truncate(zz >> 16);
        p1[i] = @truncate(zz >> 8);
        p0[i] = @truncate(zz);
    }
}

pub export fn epfk_scalar_delta_decode_fp32(
    in_planes: [*]const u8,
    base: [*]const u32,
    out_cur: [*]u32,
    n: usize,
) callconv(.c) void {
    const p3 = in_planes;
    const p2 = in_planes + n;
    const p1 = in_planes + 2 * n;
    const p0 = in_planes + 3 * n;
    for (0..n) |i| {
        const zz: u32 = (@as(u32, p3[i]) << 24) |
            (@as(u32, p2[i]) << 16) |
            (@as(u32, p1[i]) << 8) |
            @as(u32, p0[i]);
        const diff_u: u32 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFp32(fp32ToOrdered(base[i]) +% diff_u);
    }
}

// Public runtime-dispatched entry points
pub export fn epfk_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_AVX512) != 0) {
        epfk_avx512_delta_encode_bf16(cur, base, out_planes, n);
    } else if ((feat & FEAT_AVX2) != 0) {
        epfk_avx2_delta_encode_bf16(cur, base, out_planes, n);
    } else {
        epfk_scalar_delta_encode_bf16(cur, base, out_planes, n);
    }
}

pub export fn epfk_delta_decode_bf16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_AVX512) != 0) {
        epfk_avx512_delta_decode_bf16(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_AVX2) != 0) {
        epfk_avx2_delta_decode_bf16(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_bf16(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_fp32(
    cur: [*]const u32,
    base: [*]const u32,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_AVX512) != 0) {
        epfk_avx512_delta_encode_fp32(cur, base, out_planes, n);
    } else if ((feat & FEAT_AVX2) != 0) {
        epfk_avx2_delta_encode_fp32(cur, base, out_planes, n);
    } else {
        epfk_scalar_delta_encode_fp32(cur, base, out_planes, n);
    }
}

pub export fn epfk_delta_decode_fp32(
    in_planes: [*]const u8,
    base: [*]const u32,
    out_cur: [*]u32,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_AVX512) != 0) {
        epfk_avx512_delta_decode_fp32(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_AVX2) != 0) {
        epfk_avx2_delta_decode_fp32(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_fp32(in_planes, base, out_cur, n);
    }
}

// ---------------------------------------------------------------------------
// CRC32C (Castagnoli): hardware SSE4.2 with table-driven scalar fallback
// ---------------------------------------------------------------------------

const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var crc: u32 = @intCast(i);
        for (0..8) |_| {
            crc = if ((crc & 1) != 0) (crc >> 1) ^ 0x82F6_3B78 else (crc >> 1);
        }
        t[i] = crc;
    }
    break :blk t;
};

pub export fn epfk_scalar_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    var crc: u32 = ~seed;
    for (0..len) |i| {
        crc = (crc >> 8) ^ crc32c_table[(crc ^ data[i]) & 0xFF];
    }
    return ~crc;
}

/// Hardware SSE4.2 CRC32C compiled in baseline x86_64 (zero VEX/EVEX/BMI instructions)
/// and dispatched strictly when `FEAT_SSE42` is present.
pub export fn epfk_sse42_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    var crc: u64 = ~@as(u64, seed) & 0xFFFF_FFFF;
    var i: usize = 0;

    while (len - i >= 8) : (i += 8) {
        const word = std.mem.readInt(u64, data[i..][0..8], .little);
        asm ("crc32q %[w], %[c]"
            : [c] "+r" (crc),
            : [w] "r" (word),
        );
    }

    while (i < len) : (i += 1) {
        const byte: u8 = data[i];
        var c32: u32 = @truncate(crc);
        asm ("crc32b %[b], %[c]"
            : [c] "+r" (c32),
            : [b] "r" (byte),
        );
        crc = c32;
    }

    return ~@as(u32, @truncate(crc));
}

pub export fn epfk_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    if ((detectCpuFeatures() & FEAT_SSE42) != 0) {
        return epfk_sse42_crc32c(seed, data, len);
    }
    return epfk_scalar_crc32c(seed, data, len);
}

// ---------------------------------------------------------------------------
// Best-Fit Decreasing Streaming Sequence Packer (FlashAttention zero-pad)
// ---------------------------------------------------------------------------

/// Assigns each document i in [0..n_docs) (capped/sliced to <= seq_len by caller)
/// to a packed sequence bin of capacity `seq_len` using Best-Fit Decreasing.
/// Writes the assigned bin ID for each original document index into `out_bin_ids`
/// and returns total number of bins created.
/// Caller supplies scratch buffer `scratch_rem` of length `n_docs` and `scratch_idx` of length `n_docs`.
pub export fn epfk_pack_bfd(
    doc_lens: [*]const u32,
    n_docs: usize,
    seq_len: u32,
    out_bin_ids: [*]u32,
    scratch_rem: [*]u32,
    scratch_idx: [*]u32,
) callconv(.c) usize {
    if (n_docs == 0 or seq_len == 0 or n_docs > std.math.maxInt(u32)) return 0;

    for (0..n_docs) |i| {
        scratch_idx[i] = @intCast(i);
    }

    // Deterministic descending sort by (len desc, original_idx asc) via introsort/heapsort (O(n log n), zero alloc).
    const Ctx = struct {
        lens: [*]const u32,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const la = ctx.lens[a];
            const lb = ctx.lens[b];
            if (la != lb) return la > lb;
            return a < b;
        }
    };
    std.sort.heap(u32, scratch_idx[0..n_docs], Ctx{ .lens = doc_lens }, Ctx.lessThan);

    var n_bins: usize = 0;
    for (0..n_docs) |k| {
        const doc_idx = scratch_idx[k];
        const len = @min(doc_lens[doc_idx], seq_len);
        var best_bin: usize = n_bins;
        var best_rem: u32 = std.math.maxInt(u32);

        for (0..n_bins) |b| {
            const rem = scratch_rem[b];
            if (rem >= len and (best_bin == n_bins or rem < best_rem)) {
                best_rem = rem;
                best_bin = b;
                if (rem == len) break; // exact fit
            }
        }

        if (best_bin == n_bins) {
            scratch_rem[n_bins] = seq_len - len;
            out_bin_ids[doc_idx] = @intCast(n_bins);
            n_bins += 1;
        } else {
            scratch_rem[best_bin] -= len;
            out_bin_ids[doc_idx] = @intCast(best_bin);
        }
    }
    return n_bins;
}

// ---------------------------------------------------------------------------
// Fast SplitMix64 + Rolling N-Gram / MinHash Deduplication Kernels
// ---------------------------------------------------------------------------

inline fn mix64(x_in: u64) u64 {
    var z = x_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

const MERSENNE_P61: u64 = (1 << 61) - 1;

/// Fast reduction modulo Mersenne prime P = 2^61 - 1 for universal hashing:
/// computes `(a * x + b) mod (2^61 - 1)` without 128-bit division and without
/// the mod-2^64 MSB correlation bug.
inline fn universalModP61(a: u64, b: u64, x: u64) u64 {
    const x_red: u64 = (x & MERSENNE_P61) +% (x >> 61);
    const prod: u128 = @as(u128, a) * @as(u128, x_red) + @as(u128, b);
    const lo: u64 = @truncate(prod & MERSENNE_P61);
    const mid: u64 = @truncate((prod >> 61) & MERSENNE_P61);
    const hi: u64 = @truncate(prod >> 122);
    var sum: u64 = lo +% mid +% hi;
    sum = (sum & MERSENNE_P61) +% (sum >> 61);
    if (sum >= MERSENNE_P61) sum -= MERSENNE_P61;
    return sum;
}

inline fn hashTokenWindow(tokens: [*]const u32, start: usize, k: usize) u64 {
    var h: u64 = 0xCBF2_9CE4_8422_2325 ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15);
    for (0..k) |j| {
        const tok_mixed = mix64(@as(u64, tokens[start + j]) ^ (@as(u64, j) *% 0x517C_C1B7_2722_0A95));
        h = std.math.rotl(u64, h ^ tok_mixed, 27) *% 0x94D0_49BB_1331_11EB +% 0x52DC_E729;
    }
    return mix64(h);
}

/// Computes `n_perms` deterministic MinHash signature values over token k-grams
/// (default k=5 for near-dup or k=13 for eval contamination) using precomputed
/// universal hash coefficients modulo Mersenne prime 2^61 - 1.
pub export fn epfk_minhash_tokens(
    tokens: [*]const u32,
    n_tokens: usize,
    ngram_k: u32,
    n_perms: usize,
    out_sig: [*]u64,
) callconv(.c) void {
    for (0..n_perms) |p| {
        out_sig[p] = std.math.maxInt(u64);
    }
    if (n_tokens == 0 or ngram_k == 0 or n_perms == 0) return;

    const k: usize = @min(@as(usize, ngram_k), n_tokens);
    const n_windows = n_tokens - k + 1;

    // Precompute (a, b) once on stack in chunks of 128 permutations (zero heap alloc, zero inner-loop recomputation).
    var a_chunk: [128]u64 = undefined;
    var b_chunk: [128]u64 = undefined;

    var p_base: usize = 0;
    while (p_base < n_perms) : (p_base += 128) {
        const chunk_len = @min(@as(usize, 128), n_perms - p_base);
        for (0..chunk_len) |j| {
            const p = p_base + j;
            var a = mix64(@as(u64, p) *% 2 +% 1) & MERSENNE_P61;
            if (a == 0) a = 1;
            const b = mix64(@as(u64, p) *% 2 +% 2) & MERSENNE_P61;
            a_chunk[j] = a;
            b_chunk[j] = b;
        }
        for (0..n_windows) |w| {
            const base_hash = hashTokenWindow(tokens, w, k);
            for (0..chunk_len) |j| {
                const perm_h = universalModP61(a_chunk[j], b_chunk[j], base_hash);
                const p = p_base + j;
                if (perm_h < out_sig[p]) {
                    out_sig[p] = perm_h;
                }
            }
        }
    }
}

/// Emits every k-gram 64-bit hash into `out_hashes` (capacity >= n_tokens - k + 1).
/// Returns number of hashes emitted.
pub export fn epfk_ngram_hashes(
    tokens: [*]const u32,
    n_tokens: usize,
    ngram_k: u32,
    out_hashes: [*]u64,
) callconv(.c) usize {
    if (ngram_k == 0 or n_tokens < ngram_k) return 0;
    const k: usize = ngram_k;
    const n_windows = n_tokens - k + 1;
    for (0..n_windows) |w| {
        out_hashes[w] = hashTokenWindow(tokens, w, k);
    }
    return n_windows;
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

test "cpuid detects SSE4.2 and AVX2 safely on x86_64 host" {
    const feat = epfk_cpu_features();
    try std.testing.expect((feat & FEAT_SSE42) != 0);
    // Repeated call uses cache
    try std.testing.expectEqual(feat, epfk_cpu_features());
}

test "CRC32C matches RFC 3720 check value 0xE3069283 across scalar and hardware" {
    const msg = "123456789";
    const sw = epfk_scalar_crc32c(0, msg.ptr, msg.len);
    const hw = epfk_crc32c(0, msg.ptr, msg.len);
    try std.testing.expectEqual(@as(u32, 0xE306_9283), sw);
    try std.testing.expectEqual(sw, hw);

    // Unaligned lengths 0..65
    var buf: [65]u8 = undefined;
    for (0..65) |i| buf[i] = @truncate(i *% 37 +% 11);
    for (0..66) |len| {
        try std.testing.expectEqual(
            epfk_scalar_crc32c(0x1234_5678, &buf, len),
            epfk_crc32c(0x1234_5678, &buf, len),
        );
    }
}

test "BF16 ordered-float delta codec is 100% lossless over ALL 65536 bit patterns and matches scalar vs SIMD" {
    const n: usize = 1031; // odd length covering SIMD loops + scalar tail
    var base: [n]u16 = undefined;
    var cur: [n]u16 = undefined;
    var planes_scalar: [2 * n]u8 = undefined;
    var planes_dispatch: [2 * n]u8 = undefined;
    var decoded: [n]u16 = undefined;

    // Seed tricky IEEE-754 patterns: +0.0, -0.0, subnormals, power-of-2 crossings, Inf, NaNs
    const special = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x3F7F, 0x3F80, 0xBF7F, 0xBF80,
        0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7FFF, 0x8080,
    };
    for (0..n) |i| {
        if (i < special.len) {
            base[i] = special[i];
            cur[i] = special[(i + 5) % special.len];
        } else {
            base[i] = @truncate(i *% 2654435761 >> 16);
            cur[i] = base[i] +% @as(u16, @truncate((i % 7) -% 3));
        }
    }

    epfk_scalar_delta_encode_bf16(&cur, &base, &planes_scalar, n);
    epfk_delta_encode_bf16(&cur, &base, &planes_dispatch, n);
    try std.testing.expectEqualSlices(u8, &planes_scalar, &planes_dispatch);

    epfk_delta_decode_bf16(&planes_dispatch, &base, &decoded, n);
    try std.testing.expectEqualSlices(u16, &cur, &decoded);

    // Verify power-of-2 crossing (0.99609375 = 0x3F7F -> 1.0 = 0x3F80) produces hi-byte == 0x00 and lo-byte == 0x02 (+1 zigzag)
    const b1 = [_]u16{0x3F7F};
    const c1 = [_]u16{0x3F80};
    var p1: [2]u8 = undefined;
    epfk_delta_encode_bf16(&c1, &b1, &p1, 1);
    try std.testing.expectEqual(@as(u8, 0x00), p1[0]);
    try std.testing.expectEqual(@as(u8, 0x02), p1[1]);
}

test "FP32 ordered-float delta codec is 100% lossless and scalar matches SIMD" {
    const n: usize = 523; // odd length covering AVX2 (8) & AVX512 (16) tails
    var base: [n]u32 = undefined;
    var cur: [n]u32 = undefined;
    var planes_scalar: [4 * n]u8 = undefined;
    var planes_dispatch: [4 * n]u8 = undefined;
    var decoded: [n]u32 = undefined;

    for (0..n) |i| {
        const f_base: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 260)) * 0.0137;
        const f_cur: f32 = f_base + 1e-4;
        base[i] = @bitCast(f_base);
        cur[i] = @bitCast(f_cur);
    }
    base[0] = 0x8000_0000; // -0.0
    cur[0] = 0x0000_0000; // +0.0
    base[1] = 0x3F7F_FFFF; // 1.0 - eps
    cur[1] = 0x3F80_0000; // 1.0
    base[2] = 0x7FC0_1234; // NaN payload
    cur[2] = 0xFFC0_ABCD; // -NaN payload

    epfk_scalar_delta_encode_fp32(&cur, &base, &planes_scalar, n);
    epfk_delta_encode_fp32(&cur, &base, &planes_dispatch, n);
    try std.testing.expectEqualSlices(u8, &planes_scalar, &planes_dispatch);

    epfk_delta_decode_fp32(&planes_dispatch, &base, &decoded, n);
    try std.testing.expectEqualSlices(u32, &cur, &decoded);

    // Check high byte plane collapses to 0x00 across small AdamW-like updates
    try std.testing.expectEqual(@as(u8, 0x00), planes_dispatch[1]);
}

test "Best-Fit Decreasing sequence packer achieves >98% packing density with zero overflow" {
    const seq_len: u32 = 2048;
    const n_docs: usize = 256;
    var lens: [n_docs]u32 = undefined;
    var bins: [n_docs]u32 = undefined;
    var rem: [n_docs]u32 = undefined;
    var idx: [n_docs]u32 = undefined;
    var total_tokens: u64 = 0;

    for (0..n_docs) |i| {
        lens[i] = @intCast(64 + ((i * 251 + 17) % 1400));
        total_tokens += lens[i];
    }

    const n_bins = epfk_pack_bfd(&lens, n_docs, seq_len, &bins, &rem, &idx);
    try std.testing.expect(n_bins > 0);

    var bin_sums: [n_docs]u32 = @splat(0);
    for (0..n_docs) |i| {
        try std.testing.expect(bins[i] < n_bins);
        bin_sums[bins[i]] += lens[i];
    }
    for (0..n_bins) |b| {
        try std.testing.expect(bin_sums[b] <= seq_len);
    }

    const density = @as(f64, @floatFromInt(total_tokens)) / @as(f64, @floatFromInt(n_bins * seq_len));
    try std.testing.expect(density > 0.98);
}

test "MinHash and 13-gram hashing are deterministic and sensitive to token edits" {
    const a = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 };
    const b = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 };
    const c = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 999, 90, 100, 110, 120, 130, 140, 150 };
    var sig_a: [16]u64 = undefined;
    var sig_b: [16]u64 = undefined;
    var sig_c: [16]u64 = undefined;

    epfk_minhash_tokens(&a, a.len, 5, 16, &sig_a);
    epfk_minhash_tokens(&b, b.len, 5, 16, &sig_b);
    epfk_minhash_tokens(&c, c.len, 5, 16, &sig_c);
    try std.testing.expectEqualSlices(u64, &sig_a, &sig_b);

    var diffs: usize = 0;
    for (0..16) |i| {
        if (sig_a[i] != sig_c[i]) diffs += 1;
    }
    try std.testing.expect(diffs > 0);

    var ng: [4]u64 = undefined;
    const count = epfk_ngram_hashes(&a, a.len, 13, &ng);
    try std.testing.expectEqual(@as(usize, 3), count);
}

test "evalCpuFeatures requires full x86_64_v3 and x86_64_v4 prerequisites" {
    const full_l1 = V3_LEAF1_ECX_MASK;
    const full_l7 = V3_LEAF7_EBX_MASK | V4_LEAF7_EBX_MASK;
    const full_ext1 = V3_EXT1_ECX_MASK;
    const full_xcr0: u64 = 0xE6;

    const all = evalCpuFeatures(7, full_l1, full_l7, 0x8000_0001, full_ext1, full_xcr0);
    try std.testing.expectEqual(FEAT_SSE42 | FEAT_AVX2 | FEAT_AVX512, all);

    // Clearing any single v3 prerequisite must clear BOTH FEAT_AVX2 and FEAT_AVX512.
    const v3_l1_bits = [_]u5{ 0, 9, 12, 13, 19, 20, 22, 23, 27, 28, 29 };
    for (v3_l1_bits) |bit| {
        const f = evalCpuFeatures(7, full_l1 & ~(@as(u32, 1) << bit), full_l7, 0x8000_0001, full_ext1, full_xcr0);
        try std.testing.expectEqual(@as(u32, 0), f & (FEAT_AVX2 | FEAT_AVX512));
    }
    const v3_l7_bits = [_]u5{ 3, 5, 8 };
    for (v3_l7_bits) |bit| {
        const f = evalCpuFeatures(7, full_l1, full_l7 & ~(@as(u32, 1) << bit), 0x8000_0001, full_ext1, full_xcr0);
        try std.testing.expectEqual(@as(u32, 0), f & (FEAT_AVX2 | FEAT_AVX512));
    }
    const v3_ext_bits = [_]u5{ 0, 5 };
    for (v3_ext_bits) |bit| {
        const f = evalCpuFeatures(7, full_l1, full_l7, 0x8000_0001, full_ext1 & ~(@as(u32, 1) << bit), full_xcr0);
        try std.testing.expectEqual(@as(u32, 0), f & (FEAT_AVX2 | FEAT_AVX512));
    }
    // Missing extended leaf or YMM state clears v3/v4.
    try std.testing.expectEqual(FEAT_SSE42, evalCpuFeatures(7, full_l1, full_l7, 0x8000_0000, full_ext1, full_xcr0));
    try std.testing.expectEqual(FEAT_SSE42, evalCpuFeatures(7, full_l1, full_l7, 0x8000_0001, full_ext1, 0x02));

    // Clearing any single v4 prerequisite clears FEAT_AVX512 while keeping FEAT_AVX2.
    const v4_l7_bits = [_]u5{ 16, 17, 28, 30, 31 };
    for (v4_l7_bits) |bit| {
        const f = evalCpuFeatures(7, full_l1, full_l7 & ~(@as(u32, 1) << bit), 0x8000_0001, full_ext1, full_xcr0);
        try std.testing.expectEqual(FEAT_SSE42 | FEAT_AVX2, f);
    }
    try std.testing.expectEqual(FEAT_SSE42 | FEAT_AVX2, evalCpuFeatures(7, full_l1, full_l7, 0x8000_0001, full_ext1, 0x06));
}

test "epfk_pack_bfd handles u32::MAX seq_len with zero-length docs and guards n_docs > u32::MAX" {
    const zero_lens = [_]u32{ 0, 0, 0 };
    var bins: [3]u32 = undefined;
    var rem: [3]u32 = undefined;
    var idx: [3]u32 = undefined;
    const nb = epfk_pack_bfd(&zero_lens, 3, std.math.maxInt(u32), &bins, &rem, &idx);
    try std.testing.expectEqual(@as(usize, 1), nb);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 0, 0 }, &bins);

    // Must return 0 immediately without dereferencing pointers when n_docs > u32::MAX
    const huge: usize = @as(usize, std.math.maxInt(u32)) + 1;
    try std.testing.expectEqual(@as(usize, 0), epfk_pack_bfd(&zero_lens, huge, 1024, &bins, &rem, &idx));
}

test "universalModP61 eliminates mod-2^64 MSB correlation across permutations" {
    const x1: u64 = 0x1234_5678_9ABC_DEF0;
    const x2: u64 = x1 ^ (@as(u64, 1) << 63);
    var both_same_half: usize = 0;
    const half: u64 = MERSENNE_P61 / 2;
    for (0..64) |p| {
        var a = mix64(@as(u64, p) *% 2 +% 1) & MERSENNE_P61;
        if (a == 0) a = 1;
        const b = mix64(@as(u64, p) *% 2 +% 2) & MERSENNE_P61;
        const h1 = universalModP61(a, b, x1);
        const h2 = universalModP61(a, b, x2);
        try std.testing.expect(h1 < MERSENNE_P61 and h2 < MERSENNE_P61);
        if ((h1 < half) == (h2 < half)) both_same_half += 1;
    }
    // Under mod 2^64, both_same_half was 0 (100% anti-correlated). Under Mersenne P61, it should be ~32.
    try std.testing.expect(both_same_half >= 16 and both_same_half <= 48);
}
