//! EpochFork ARM64 (AArch64) Core Kernel Library:
//! - Safe baseline ARMv8-A runtime ISA dispatcher (NEON, CRC32, SVE, SVE2)
//! - Ordered-float ZigZag residual + byte-plane delta codec (BF16, FP16, FP32, FP8, INT8/U8)
//! - Hardware ARMv8 CRC32C / 3-way SVE2 CRC32C / software fallback CRC32C
//! - Best-Fit Decreasing streaming sequence packer (zero-pad FlashAttention packing)
//! - 13-gram contamination hashing & 64-permutation MinHash signatures (bit-exact with x86_64)

const std = @import("std");
const builtin = @import("builtin");

pub const FEAT_NEON: u32 = 1 << 0;
pub const FEAT_CRC32: u32 = 1 << 1;
pub const FEAT_SVE: u32 = 1 << 2;
pub const FEAT_SVE2: u32 = 1 << 3;
pub const FEAT_DOTPROD: u32 = 1 << 4;
pub const FEAT_BF16: u32 = 1 << 5;

extern fn epfk_neon_delta_encode_bf16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_decode_bf16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_encode_fp16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_decode_fp16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_encode_fp32(cur: [*]const u32, base: [*]const u32, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_decode_fp32(in_planes: [*]const u8, base: [*]const u32, out_cur: [*]u32, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_encode_fp8(cur: [*]const u8, base: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_decode_fp8(in_planes: [*]const u8, base: [*]const u8, out_cur: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_encode_u8(cur: [*]const u8, base: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_delta_decode_u8(in_planes: [*]const u8, base: [*]const u8, out_cur: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_byte_plane_transpose_2(src: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_byte_plane_untranspose_2(in_planes: [*]const u8, dst: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_byte_plane_transpose_4(src: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_byte_plane_untranspose_4(in_planes: [*]const u8, dst: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_neon_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32;

extern fn epfk_sve2_vl_bytes() callconv(.c) usize;
extern fn epfk_sve2_delta_encode_bf16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_decode_bf16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_encode_fp16(cur: [*]const u16, base: [*]const u16, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_decode_fp16(in_planes: [*]const u8, base: [*]const u16, out_cur: [*]u16, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_encode_fp32(cur: [*]const u32, base: [*]const u32, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_decode_fp32(in_planes: [*]const u8, base: [*]const u32, out_cur: [*]u32, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_encode_fp8(cur: [*]const u8, base: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_decode_fp8(in_planes: [*]const u8, base: [*]const u8, out_cur: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_encode_u8(cur: [*]const u8, base: [*]const u8, out_planes: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_delta_decode_u8(in_planes: [*]const u8, base: [*]const u8, out_cur: [*]u8, n: usize) callconv(.c) void;
extern fn epfk_sve2_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32;

// Linux AArch64 AT_HWCAP / AT_HWCAP2 bit definitions (arch/arm64/include/uapi/asm/hwcap.h)
const HWCAP_ASIMD: u64 = 1 << 1;
const HWCAP_CRC32: u64 = 1 << 7;
const HWCAP_ASIMDDP: u64 = 1 << 20;
const HWCAP_SVE: u64 = 1 << 22;

const HWCAP2_SVE2: u64 = 1 << 1;
const HWCAP2_BF16: u64 = 1 << 14;

const AT_NULL: u64 = 0;
const AT_HWCAP: u64 = 16;
const AT_HWCAP2: u64 = 26;

var cached_features: std.atomic.Value(u32) = std.atomic.Value(u32).init(0xFFFF_FFFF);

/// Pure feature evaluator over Linux AArch64 `AT_HWCAP` and `AT_HWCAP2`.
/// Enforces full prerequisites for `epochfork_k_sve2` (`NEON` + `CRC32` + `SVE` + `SVE2`).
pub fn evalArm64Hwcap(hwcap: u64, hwcap2: u64) u32 {
    var flags: u32 = 0;
    if ((hwcap & HWCAP_ASIMD) != 0) flags |= FEAT_NEON;
    if ((hwcap & HWCAP_CRC32) != 0) flags |= FEAT_CRC32;
    if ((hwcap & HWCAP_ASIMDDP) != 0) flags |= FEAT_DOTPROD;
    if ((hwcap & HWCAP_SVE) != 0) flags |= FEAT_SVE;
    if ((hwcap2 & HWCAP2_BF16) != 0) flags |= FEAT_BF16;

    // `epochfork_k_sve2` is built with `+neon +crc +sve +sve2`: require all prerequisites.
    const has_sve2_prereqs =
        (flags & FEAT_NEON) != 0 and
        (flags & FEAT_CRC32) != 0 and
        (flags & FEAT_SVE) != 0 and
        (hwcap2 & HWCAP2_SVE2) != 0;
    if (has_sve2_prereqs) {
        flags |= FEAT_SVE2;
    }
    return flags;
}

fn detectLinuxAuxvFeatures() u32 {
    if (comptime builtin.os.tag != .linux) return FEAT_NEON;

    const path: [:0]const u8 = "/proc/self/auxv";
    const at_fdcwd: usize = @bitCast(@as(isize, -100));
    const fd_rc = std.os.linux.syscall4(.openat, at_fdcwd, @intFromPtr(path.ptr), 0, 0);
    if (@as(isize, @bitCast(fd_rc)) < 0) {
        return FEAT_NEON;
    }
    defer _ = std.os.linux.syscall1(.close, fd_rc);

    var hwcap: u64 = 0;
    var hwcap2: u64 = 0;
    var found_any = false;
    var buf: [512]u8 = undefined;

    outer: while (true) {
        const n_rc = std.os.linux.syscall3(.read, fd_rc, @intFromPtr(&buf), buf.len);
        const n_signed: isize = @bitCast(n_rc);
        if (n_signed <= 0) break;
        const n_bytes: usize = @intCast(n_signed);
        var off: usize = 0;
        while (off + 16 <= n_bytes) : (off += 16) {
            const tag = std.mem.readInt(u64, buf[off..][0..8], .little);
            const val = std.mem.readInt(u64, buf[off + 8 ..][0..8], .little);
            if (tag == AT_NULL) break :outer;
            if (tag == AT_HWCAP) {
                hwcap = val;
                found_any = true;
            } else if (tag == AT_HWCAP2) {
                hwcap2 = val;
                found_any = true;
            }
        }
    }

    if (!found_any) return FEAT_NEON;
    return evalArm64Hwcap(hwcap, hwcap2);
}

const win_api = if (builtin.os.tag == .windows) struct {
    extern "kernel32" fn IsProcessorFeaturePresent(feature: u32) callconv(.c) i32;
} else struct {};

fn detectWindowsArm64Features() u32 {
    if (comptime builtin.os.tag != .windows) return FEAT_NEON;
    var flags: u32 = FEAT_NEON;
    const PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE: u32 = 31;
    const PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE: u32 = 43;
    const PF_ARM_SVE_INSTRUCTIONS_AVAILABLE: u32 = 46;
    const PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE: u32 = 47;

    if (win_api.IsProcessorFeaturePresent(PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE) != 0) {
        flags |= FEAT_CRC32;
    }
    if (win_api.IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0) {
        flags |= FEAT_DOTPROD;
    }
    if (win_api.IsProcessorFeaturePresent(PF_ARM_SVE_INSTRUCTIONS_AVAILABLE) != 0) {
        flags |= FEAT_SVE;
    }
    if ((flags & (FEAT_NEON | FEAT_CRC32 | FEAT_SVE)) == (FEAT_NEON | FEAT_CRC32 | FEAT_SVE) and
        win_api.IsProcessorFeaturePresent(PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE) != 0)
    {
        flags |= FEAT_SVE2;
    }
    return flags;
}

fn detectCpuFeatures() u32 {
    const cached = cached_features.load(.acquire);
    if (cached != 0xFFFF_FFFF) return cached;

    const flags: u32 = switch (builtin.os.tag) {
        .linux => detectLinuxAuxvFeatures(),
        // Apple Silicon always exposes ARMv8.4+ NEON, CRC32, and DotProd (never SVE2).
        .macos => FEAT_NEON | FEAT_CRC32 | FEAT_DOTPROD,
        .windows => detectWindowsArm64Features(),
        else => FEAT_NEON,
    };

    cached_features.store(flags, .release);
    return flags;
}

pub export fn epfk_cpu_features() callconv(.c) u32 {
    return detectCpuFeatures();
}

// ---------------------------------------------------------------------------
// Scalar reference ordered-float ZigZag delta codec (bit-exact oracle)
// ---------------------------------------------------------------------------

inline fn float16ToOrdered(bits: u16) u16 {
    const mask: u16 = if ((bits & 0x8000) != 0) 0xFFFF else 0x8000;
    return bits ^ mask;
}

inline fn orderedToFloat16(ord: u16) u16 {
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

inline fn fp8ToOrdered(bits: u8) u8 {
    const mask: u8 = if ((bits & 0x80) != 0) 0xFF else 0x80;
    return bits ^ mask;
}

inline fn orderedToFp8(ord: u8) u8 {
    const mask: u8 = if ((ord & 0x80) != 0) 0x80 else 0xFF;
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
        const diff_u: u16 = float16ToOrdered(cur[i]) -% float16ToOrdered(base[i]);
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
        out_cur[i] = orderedToFloat16(float16ToOrdered(base[i]) +% diff_u);
    }
}

pub export fn epfk_scalar_delta_encode_fp16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    epfk_scalar_delta_encode_bf16(cur, base, out_planes, n);
}

pub export fn epfk_scalar_delta_decode_fp16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    epfk_scalar_delta_decode_bf16(in_planes, base, out_cur, n);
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

pub export fn epfk_scalar_delta_encode_fp8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    for (0..n) |i| {
        const diff_u: u8 = fp8ToOrdered(cur[i]) -% fp8ToOrdered(base[i]);
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_scalar_delta_decode_fp8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    for (0..n) |i| {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFp8(fp8ToOrdered(base[i]) +% diff_u);
    }
}

pub export fn epfk_scalar_delta_encode_u8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    for (0..n) |i| {
        const diff_u: u8 = cur[i] -% base[i];
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_scalar_delta_decode_u8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    for (0..n) |i| {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = base[i] +% diff_u;
    }
}

// ---------------------------------------------------------------------------
// Public runtime-dispatched entry points (SVE2 -> NEON -> Scalar)
// ---------------------------------------------------------------------------

pub export fn epfk_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_encode_bf16(cur, base, out_planes, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_encode_bf16(cur, base, out_planes, n);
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
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_decode_bf16(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_decode_bf16(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_bf16(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_fp16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_encode_fp16(cur, base, out_planes, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_encode_fp16(cur, base, out_planes, n);
    } else {
        epfk_scalar_delta_encode_fp16(cur, base, out_planes, n);
    }
}

pub export fn epfk_delta_decode_fp16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_decode_fp16(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_decode_fp16(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_fp16(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_fp32(
    cur: [*]const u32,
    base: [*]const u32,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_encode_fp32(cur, base, out_planes, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_encode_fp32(cur, base, out_planes, n);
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
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_decode_fp32(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_decode_fp32(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_fp32(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_fp8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_encode_fp8(cur, base, out_planes, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_encode_fp8(cur, base, out_planes, n);
    } else {
        epfk_scalar_delta_encode_fp8(cur, base, out_planes, n);
    }
}

pub export fn epfk_delta_decode_fp8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_decode_fp8(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_decode_fp8(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_fp8(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_u8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_encode_u8(cur, base, out_planes, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_encode_u8(cur, base, out_planes, n);
    } else {
        epfk_scalar_delta_encode_u8(cur, base, out_planes, n);
    }
}

pub export fn epfk_delta_decode_u8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        epfk_sve2_delta_decode_u8(in_planes, base, out_cur, n);
    } else if ((feat & FEAT_NEON) != 0) {
        epfk_neon_delta_decode_u8(in_planes, base, out_cur, n);
    } else {
        epfk_scalar_delta_decode_u8(in_planes, base, out_cur, n);
    }
}

pub export fn epfk_delta_encode_int8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    epfk_delta_encode_u8(cur, base, out_planes, n);
}

pub export fn epfk_delta_decode_int8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    epfk_delta_decode_u8(in_planes, base, out_cur, n);
}

// ---------------------------------------------------------------------------
// CRC32C (Castagnoli): 3-way SVE2/CRC32 -> NEON/CRC32 -> table scalar fallback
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

pub export fn epfk_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    const feat = detectCpuFeatures();
    if ((feat & FEAT_SVE2) != 0) {
        return epfk_sve2_crc32c(seed, data, len);
    }
    if ((feat & FEAT_CRC32) != 0) {
        return epfk_neon_crc32c(seed, data, len);
    }
    return epfk_scalar_crc32c(seed, data, len);
}

// ---------------------------------------------------------------------------
// Best-Fit Decreasing Streaming Sequence Packer (bit-exact with x86_64)
// ---------------------------------------------------------------------------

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
                if (rem == len) break;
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
// Fast SplitMix64 + Rolling N-Gram / MinHash Deduplication Kernels (bit-exact with x86_64)
// ---------------------------------------------------------------------------

inline fn mix64(x_in: u64) u64 {
    var z = x_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

const MERSENNE_P61: u64 = (1 << 61) - 1;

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
// Comprehensive Differential Unit Tests
// ---------------------------------------------------------------------------

test "ARM64 runtime feature detection always reports NEON and caches" {
    const feat = epfk_cpu_features();
    try std.testing.expect((feat & FEAT_NEON) != 0);
    try std.testing.expectEqual(feat, epfk_cpu_features());
    if ((feat & FEAT_SVE2) != 0) {
        const vl = epfk_sve2_vl_bytes();
        try std.testing.expect(vl >= 16 and (vl % 16) == 0);
    }
}

test "evalArm64Hwcap enforces full SVE2 prerequisites (NEON + CRC32 + SVE + SVE2)" {
    const full_hw = HWCAP_ASIMD | HWCAP_CRC32 | HWCAP_ASIMDDP | HWCAP_SVE;
    const full_hw2 = HWCAP2_SVE2 | HWCAP2_BF16;

    const all = evalArm64Hwcap(full_hw, full_hw2);
    try std.testing.expectEqual(
        FEAT_NEON | FEAT_CRC32 | FEAT_DOTPROD | FEAT_SVE | FEAT_SVE2 | FEAT_BF16,
        all,
    );

    // Clearing any prerequisite must clear FEAT_SVE2
    try std.testing.expectEqual(@as(u32, 0), evalArm64Hwcap(full_hw & ~HWCAP_ASIMD, full_hw2) & FEAT_SVE2);
    try std.testing.expectEqual(@as(u32, 0), evalArm64Hwcap(full_hw & ~HWCAP_CRC32, full_hw2) & FEAT_SVE2);
    try std.testing.expectEqual(@as(u32, 0), evalArm64Hwcap(full_hw & ~HWCAP_SVE, full_hw2) & FEAT_SVE2);
    try std.testing.expectEqual(@as(u32, 0), evalArm64Hwcap(full_hw, full_hw2 & ~HWCAP2_SVE2) & FEAT_SVE2);
}

test "CRC32C matches RFC 3720 check value 0xE3069283 across scalar, NEON/HW, and SVE2" {
    const msg: []const u8 = "123456789";
    const sw = epfk_scalar_crc32c(0, msg.ptr, msg.len);
    const hw = epfk_crc32c(0, msg.ptr, msg.len);
    try std.testing.expectEqual(@as(u32, 0xE306_9283), sw);
    try std.testing.expectEqual(sw, hw);

    const feat = epfk_cpu_features();
    const edge_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 255, 256, 767, 768, 769, 1025 };
    var buf: [1025]u8 = undefined;
    for (0..buf.len) |i| buf[i] = @truncate(i *% 37 +% 11);

    for (edge_lens) |len| {
        const ref = epfk_scalar_crc32c(0x1234_5678, &buf, len);
        try std.testing.expectEqual(ref, epfk_crc32c(0x1234_5678, &buf, len));
        if ((feat & FEAT_CRC32) != 0) {
            try std.testing.expectEqual(ref, epfk_neon_crc32c(0x1234_5678, &buf, len));
        }
        if ((feat & FEAT_SVE2) != 0) {
            try std.testing.expectEqual(ref, epfk_sve2_crc32c(0x1234_5678, &buf, len));
        }
    }
}

test "BF16 and FP16 differential parity across edge lengths and IEEE-754 corners" {
    const edge_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 1025 };
    const special = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x3F7F, 0x3F80, 0xBF7F, 0xBF80,
        0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7FFF, 0x8080,
        0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x03FF,
    };

    var base: [1025]u16 = undefined;
    var cur: [1025]u16 = undefined;
    var p_scalar: [2050]u8 = undefined;
    var p_neon: [2050]u8 = undefined;
    var p_disp: [2050]u8 = undefined;
    var dec: [1025]u16 = undefined;

    for (0..1025) |i| {
        if (i < special.len) {
            base[i] = special[i];
            cur[i] = special[(i + 7) % special.len];
        } else {
            base[i] = @truncate((i *% 2654435761) >> 16);
            cur[i] = base[i] +% @as(u16, @truncate((i % 9) -% 4));
        }
    }

    for (edge_lens) |n| {
        epfk_scalar_delta_encode_bf16(&cur, &base, &p_scalar, n);
        epfk_neon_delta_encode_bf16(&cur, &base, &p_neon, n);
        epfk_delta_encode_bf16(&cur, &base, &p_disp, n);
        try std.testing.expectEqualSlices(u8, p_scalar[0 .. 2 * n], p_neon[0 .. 2 * n]);
        try std.testing.expectEqualSlices(u8, p_scalar[0 .. 2 * n], p_disp[0 .. 2 * n]);

        epfk_delta_decode_bf16(&p_disp, &base, &dec, n);
        try std.testing.expectEqualSlices(u16, cur[0..n], dec[0..n]);

        epfk_delta_encode_fp16(&cur, &base, &p_disp, n);
        try std.testing.expectEqualSlices(u8, p_scalar[0 .. 2 * n], p_disp[0 .. 2 * n]);
        epfk_delta_decode_fp16(&p_disp, &base, &dec, n);
        try std.testing.expectEqualSlices(u16, cur[0..n], dec[0..n]);
    }
}

test "FP32 differential parity across edge lengths and IEEE-754 corners" {
    const edge_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 1025 };
    const special = [_]u32{
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001,
        0x007F_FFFF, 0x0080_0000, 0x3F7F_FFFF, 0x3F80_0000,
        0x7F80_0000, 0xFF80_0000, 0x7FC0_1234, 0xFFC0_ABCD,
        0x7F80_0001, 0xFFFF_FFFF,
    };

    var base: [1025]u32 = undefined;
    var cur: [1025]u32 = undefined;
    var p_scalar: [4100]u8 = undefined;
    var p_neon: [4100]u8 = undefined;
    var p_disp: [4100]u8 = undefined;
    var dec: [1025]u32 = undefined;

    for (0..1025) |i| {
        if (i < special.len) {
            base[i] = special[i];
            cur[i] = special[(i + 5) % special.len];
        } else {
            const fb: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 512)) * 0.0137;
            const fc: f32 = fb + 1e-4;
            base[i] = @bitCast(fb);
            cur[i] = @bitCast(fc);
        }
    }

    for (edge_lens) |n| {
        epfk_scalar_delta_encode_fp32(&cur, &base, &p_scalar, n);
        epfk_neon_delta_encode_fp32(&cur, &base, &p_neon, n);
        epfk_delta_encode_fp32(&cur, &base, &p_disp, n);
        try std.testing.expectEqualSlices(u8, p_scalar[0 .. 4 * n], p_neon[0 .. 4 * n]);
        try std.testing.expectEqualSlices(u8, p_scalar[0 .. 4 * n], p_disp[0 .. 4 * n]);

        epfk_delta_decode_fp32(&p_disp, &base, &dec, n);
        try std.testing.expectEqualSlices(u32, cur[0..n], dec[0..n]);
    }
}

test "FP8 and U8/INT8 differential parity across edge lengths and all 256 byte values" {
    const edge_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 1025 };
    var base: [1025]u8 = undefined;
    var cur: [1025]u8 = undefined;
    var p_scalar: [1025]u8 = undefined;
    var p_neon: [1025]u8 = undefined;
    var p_disp: [1025]u8 = undefined;
    var dec: [1025]u8 = undefined;

    for (0..1025) |i| {
        base[i] = @truncate(i);
        cur[i] = @truncate(i *% 5 +% 0x7F);
    }

    for (edge_lens) |n| {
        epfk_scalar_delta_encode_fp8(&cur, &base, &p_scalar, n);
        epfk_neon_delta_encode_fp8(&cur, &base, &p_neon, n);
        epfk_delta_encode_fp8(&cur, &base, &p_disp, n);
        try std.testing.expectEqualSlices(u8, p_scalar[0..n], p_neon[0..n]);
        try std.testing.expectEqualSlices(u8, p_scalar[0..n], p_disp[0..n]);
        epfk_delta_decode_fp8(&p_disp, &base, &dec, n);
        try std.testing.expectEqualSlices(u8, cur[0..n], dec[0..n]);

        epfk_scalar_delta_encode_u8(&cur, &base, &p_scalar, n);
        epfk_neon_delta_encode_u8(&cur, &base, &p_neon, n);
        epfk_delta_encode_u8(&cur, &base, &p_disp, n);
        try std.testing.expectEqualSlices(u8, p_scalar[0..n], p_neon[0..n]);
        try std.testing.expectEqualSlices(u8, p_scalar[0..n], p_disp[0..n]);
        epfk_delta_decode_u8(&p_disp, &base, &dec, n);
        try std.testing.expectEqualSlices(u8, cur[0..n], dec[0..n]);
    }
}

test "NEON byte-plane transpose/untranspose round-trips cleanly across edge lengths" {
    const edge_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 1025 };
    var src2: [2050]u8 = undefined;
    var planes2: [2050]u8 = undefined;
    var dst2: [2050]u8 = undefined;
    var src4: [4100]u8 = undefined;
    var planes4: [4100]u8 = undefined;
    var dst4: [4100]u8 = undefined;

    for (0..src2.len) |i| src2[i] = @truncate(i *% 29 +% 3);
    for (0..src4.len) |i| src4[i] = @truncate(i *% 53 +% 7);

    for (edge_lens) |n| {
        epfk_neon_byte_plane_transpose_2(&src2, &planes2, n);
        for (0..n) |i| {
            try std.testing.expectEqual(src2[2 * i + 1], planes2[i]);
            try std.testing.expectEqual(src2[2 * i], planes2[n + i]);
        }
        epfk_neon_byte_plane_untranspose_2(&planes2, &dst2, n);
        try std.testing.expectEqualSlices(u8, src2[0 .. 2 * n], dst2[0 .. 2 * n]);

        epfk_neon_byte_plane_transpose_4(&src4, &planes4, n);
        for (0..n) |i| {
            try std.testing.expectEqual(src4[4 * i + 3], planes4[i]);
            try std.testing.expectEqual(src4[4 * i + 2], planes4[n + i]);
            try std.testing.expectEqual(src4[4 * i + 1], planes4[2 * n + i]);
            try std.testing.expectEqual(src4[4 * i], planes4[3 * n + i]);
        }
        epfk_neon_byte_plane_untranspose_4(&planes4, &dst4, n);
        try std.testing.expectEqualSlices(u8, src4[0 .. 4 * n], dst4[0 .. 4 * n]);
    }
}

test "BFD packer, MinHash, and 13-gram hashing match x86_64 contracts" {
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
    const density = @as(f64, @floatFromInt(total_tokens)) / @as(f64, @floatFromInt(n_bins * seq_len));
    try std.testing.expect(density > 0.98);

    const a = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 };
    const c = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 999, 90, 100, 110, 120, 130, 140, 150 };
    var sig_a: [16]u64 = undefined;
    var sig_c: [16]u64 = undefined;
    epfk_minhash_tokens(&a, a.len, 5, 16, &sig_a);
    epfk_minhash_tokens(&c, c.len, 5, 16, &sig_c);
    var diffs: usize = 0;
    for (0..16) |i| {
        if (sig_a[i] != sig_c[i]) diffs += 1;
    }
    try std.testing.expect(diffs > 0);

    var ng: [4]u64 = undefined;
    try std.testing.expectEqual(@as(usize, 3), epfk_ngram_hashes(&a, a.len, 13, &ng));
}
