//! EpochFork ARM64 SVE2 scalable-vector width-agnostic kernels.
//! Compiled strictly in an isolated `aarch64 +neon +crc +sve +sve2` translation unit
//! and dispatched ONLY after runtime SVE2 verification in `root.zig`.
//!
//! Uses width-agnostic comptime-parameterized vector chunks (lowered to SVE2 by LLVM)
//! and 3-way parallel hardware CRC32C with comptime GF(2) zero-shift combine tables.

const std = @import("std");
const builtin = @import("builtin");

const has_arm_sve: bool = builtin.cpu.arch == .aarch64 and
    std.Target.aarch64.featureSetHas(builtin.cpu.features, .sve);
const has_arm_crc: bool = builtin.cpu.arch == .aarch64 and
    std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc);

fn sveChunkLen(comptime T: type) comptime_int {
    const suggested = std.simd.suggestVectorLength(T) orelse (32 / @sizeOf(T));
    const min_wide = 64 / @sizeOf(T);
    return if (suggested > min_wide) suggested else min_wide;
}

const W16 = sveChunkLen(u16);
const W32 = sveChunkLen(u32);
const W8 = sveChunkLen(u8);

const VecU16 = @Vector(W16, u16);
const VecI16 = @Vector(W16, i16);
const VecU32 = @Vector(W32, u32);
const VecI32 = @Vector(W32, i32);
const VecU8 = @Vector(W8, u8);
const VecI8 = @Vector(W8, i8);

/// Returns the active hardware SVE vector length in bytes (e.g., 16, 32, 64)
/// via `rdvl`, or 16 when built without SVE.
pub export fn epfk_sve2_vl_bytes() callconv(.c) usize {
    if (comptime !has_arm_sve) return 16;
    var vl: u64 = 0;
    asm ("rdvl %[vl:x], #1"
        : [vl] "=r" (vl),
    );
    return @intCast(vl);
}

// ---------------------------------------------------------------------------
// Scalar tail helpers
// ---------------------------------------------------------------------------

inline fn float16ToOrderedScalar(bits: u16) u16 {
    const mask: u16 = if ((bits & 0x8000) != 0) 0xFFFF else 0x8000;
    return bits ^ mask;
}

inline fn orderedToFloat16Scalar(ord: u16) u16 {
    const mask: u16 = if ((ord & 0x8000) != 0) 0x8000 else 0xFFFF;
    return ord ^ mask;
}

inline fn fp32ToOrderedScalar(bits: u32) u32 {
    const mask: u32 = if ((bits & 0x8000_0000) != 0) 0xFFFF_FFFF else 0x8000_0000;
    return bits ^ mask;
}

inline fn orderedToFp32Scalar(ord: u32) u32 {
    const mask: u32 = if ((ord & 0x8000_0000) != 0) 0x8000_0000 else 0xFFFF_FFFF;
    return ord ^ mask;
}

inline fn fp8ToOrderedScalar(bits: u8) u8 {
    const mask: u8 = if ((bits & 0x80) != 0) 0xFF else 0x80;
    return bits ^ mask;
}

inline fn orderedToFp8Scalar(ord: u8) u8 {
    const mask: u8 = if ((ord & 0x80) != 0) 0x80 else 0xFF;
    return ord ^ mask;
}

// ---------------------------------------------------------------------------
// Width-agnostic vector ordered-float bijections
// ---------------------------------------------------------------------------

inline fn float16ToOrderedVec(bits: VecU16) VecU16 {
    const sbits: VecI16 = @bitCast(bits);
    const sign_mask: VecU16 = @bitCast(sbits >> @splat(15));
    return bits ^ (sign_mask | @as(VecU16, @splat(0x8000)));
}

inline fn orderedToFloat16Vec(ord: VecU16) VecU16 {
    const sord: VecI16 = @bitCast(ord);
    const pos_mask: VecU16 = @bitCast(sord >> @splat(15));
    return ord ^ ((~pos_mask) | @as(VecU16, @splat(0x8000)));
}

inline fn fp32ToOrderedVec(bits: VecU32) VecU32 {
    const sbits: VecI32 = @bitCast(bits);
    const sign_mask: VecU32 = @bitCast(sbits >> @splat(31));
    return bits ^ (sign_mask | @as(VecU32, @splat(0x8000_0000)));
}

inline fn orderedToFp32Vec(ord: VecU32) VecU32 {
    const sord: VecI32 = @bitCast(ord);
    const pos_mask: VecU32 = @bitCast(sord >> @splat(31));
    return ord ^ ((~pos_mask) | @as(VecU32, @splat(0x8000_0000)));
}

inline fn fp8ToOrderedVec(bits: VecU8) VecU8 {
    const sbits: VecI8 = @bitCast(bits);
    const sign_mask: VecU8 = @bitCast(sbits >> @splat(7));
    return bits ^ (sign_mask | @as(VecU8, @splat(0x80)));
}

inline fn orderedToFp8Vec(ord: VecU8) VecU8 {
    const sord: VecI8 = @bitCast(ord);
    const pos_mask: VecU8 = @bitCast(sord >> @splat(7));
    return ord ^ ((~pos_mask) | @as(VecU8, @splat(0x80)));
}

// ---------------------------------------------------------------------------
// BF16 / FP16 SVE2 Ordered-Float Delta Encode / Decode
// ---------------------------------------------------------------------------

inline fn deltaEncodeFloat16Impl(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) void {
    const plane_hi = out_planes;
    const plane_lo = out_planes + n;
    var i: usize = 0;

    while (n - i >= W16) : (i += W16) {
        const vc: VecU16 = cur[i..][0..W16].*;
        const vb: VecU16 = base[i..][0..W16].*;
        const diff_u: VecU16 = float16ToOrderedVec(vc) -% float16ToOrderedVec(vb);
        const diff_i: VecI16 = @bitCast(diff_u);
        const sign: VecU16 = @bitCast(diff_i >> @splat(15));
        const zz: VecU16 = (diff_u << @splat(1)) ^ sign;
        plane_hi[i..][0..W16].* = @as(@Vector(W16, u8), @truncate(zz >> @splat(8)));
        plane_lo[i..][0..W16].* = @as(@Vector(W16, u8), @truncate(zz));
    }

    while (i < n) : (i += 1) {
        const diff_u: u16 = float16ToOrderedScalar(cur[i]) -% float16ToOrderedScalar(base[i]);
        const diff_i: i16 = @bitCast(diff_u);
        const zz: u16 = (diff_u << 1) ^ @as(u16, @bitCast(diff_i >> 15));
        plane_hi[i] = @truncate(zz >> 8);
        plane_lo[i] = @truncate(zz);
    }
}

inline fn deltaDecodeFloat16Impl(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) void {
    const plane_hi = in_planes;
    const plane_lo = in_planes + n;
    var i: usize = 0;

    while (n - i >= W16) : (i += W16) {
        const hi: VecU16 = @as(@Vector(W16, u8), plane_hi[i..][0..W16].*);
        const lo: VecU16 = @as(@Vector(W16, u8), plane_lo[i..][0..W16].*);
        const zz: VecU16 = (hi << @splat(8)) | lo;
        const lsb: VecU16 = zz & @as(VecU16, @splat(1));
        const diff_u: VecU16 = (zz >> @splat(1)) ^ (@as(VecU16, @splat(0)) -% lsb);
        const vb: VecU16 = base[i..][0..W16].*;
        out_cur[i..][0..W16].* = orderedToFloat16Vec(float16ToOrderedVec(vb) +% diff_u);
    }

    while (i < n) : (i += 1) {
        const zz: u16 = (@as(u16, plane_hi[i]) << 8) | @as(u16, plane_lo[i]);
        const diff_u: u16 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFloat16Scalar(float16ToOrderedScalar(base[i]) +% diff_u);
    }
}

pub export fn epfk_sve2_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeFloat16Impl(cur, base, out_planes, n);
}

pub export fn epfk_sve2_delta_decode_bf16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    deltaDecodeFloat16Impl(in_planes, base, out_cur, n);
}

pub export fn epfk_sve2_delta_encode_fp16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeFloat16Impl(cur, base, out_planes, n);
}

pub export fn epfk_sve2_delta_decode_fp16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    deltaDecodeFloat16Impl(in_planes, base, out_cur, n);
}

// ---------------------------------------------------------------------------
// FP32 SVE2 Ordered-Float Delta Encode / Decode
// ---------------------------------------------------------------------------

pub export fn epfk_sve2_delta_encode_fp32(
    cur: [*]const u32,
    base: [*]const u32,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const p3 = out_planes;
    const p2 = out_planes + n;
    const p1 = out_planes + 2 * n;
    const p0 = out_planes + 3 * n;
    var i: usize = 0;

    while (n - i >= W32) : (i += W32) {
        const vc: VecU32 = cur[i..][0..W32].*;
        const vb: VecU32 = base[i..][0..W32].*;
        const diff_u: VecU32 = fp32ToOrderedVec(vc) -% fp32ToOrderedVec(vb);
        const diff_i: VecI32 = @bitCast(diff_u);
        const sign: VecU32 = @bitCast(diff_i >> @splat(31));
        const zz: VecU32 = (diff_u << @splat(1)) ^ sign;
        p3[i..][0..W32].* = @as(@Vector(W32, u8), @truncate(zz >> @splat(24)));
        p2[i..][0..W32].* = @as(@Vector(W32, u8), @truncate(zz >> @splat(16)));
        p1[i..][0..W32].* = @as(@Vector(W32, u8), @truncate(zz >> @splat(8)));
        p0[i..][0..W32].* = @as(@Vector(W32, u8), @truncate(zz));
    }

    while (i < n) : (i += 1) {
        const diff_u: u32 = fp32ToOrderedScalar(cur[i]) -% fp32ToOrderedScalar(base[i]);
        const diff_i: i32 = @bitCast(diff_u);
        const zz: u32 = (diff_u << 1) ^ @as(u32, @bitCast(diff_i >> 31));
        p3[i] = @truncate(zz >> 24);
        p2[i] = @truncate(zz >> 16);
        p1[i] = @truncate(zz >> 8);
        p0[i] = @truncate(zz);
    }
}

pub export fn epfk_sve2_delta_decode_fp32(
    in_planes: [*]const u8,
    base: [*]const u32,
    out_cur: [*]u32,
    n: usize,
) callconv(.c) void {
    const p3 = in_planes;
    const p2 = in_planes + n;
    const p1 = in_planes + 2 * n;
    const p0 = in_planes + 3 * n;
    var i: usize = 0;

    while (n - i >= W32) : (i += W32) {
        const b3: VecU32 = @as(@Vector(W32, u8), p3[i..][0..W32].*);
        const b2: VecU32 = @as(@Vector(W32, u8), p2[i..][0..W32].*);
        const b1: VecU32 = @as(@Vector(W32, u8), p1[i..][0..W32].*);
        const b0: VecU32 = @as(@Vector(W32, u8), p0[i..][0..W32].*);
        const zz: VecU32 = (b3 << @splat(24)) | (b2 << @splat(16)) | (b1 << @splat(8)) | b0;
        const lsb: VecU32 = zz & @as(VecU32, @splat(1));
        const diff_u: VecU32 = (zz >> @splat(1)) ^ (@as(VecU32, @splat(0)) -% lsb);
        const vb: VecU32 = base[i..][0..W32].*;
        out_cur[i..][0..W32].* = orderedToFp32Vec(fp32ToOrderedVec(vb) +% diff_u);
    }

    while (i < n) : (i += 1) {
        const zz: u32 = (@as(u32, p3[i]) << 24) |
            (@as(u32, p2[i]) << 16) |
            (@as(u32, p1[i]) << 8) |
            @as(u32, p0[i]);
        const diff_u: u32 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFp32Scalar(fp32ToOrderedScalar(base[i]) +% diff_u);
    }
}

// ---------------------------------------------------------------------------
// FP8 / U8 SVE2 Delta Encode / Decode
// ---------------------------------------------------------------------------

pub export fn epfk_sve2_delta_encode_fp8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= W8) : (i += W8) {
        const vc: VecU8 = cur[i..][0..W8].*;
        const vb: VecU8 = base[i..][0..W8].*;
        const diff_u: VecU8 = fp8ToOrderedVec(vc) -% fp8ToOrderedVec(vb);
        const diff_i: VecI8 = @bitCast(diff_u);
        const sign: VecU8 = @bitCast(diff_i >> @splat(7));
        out_planes[i..][0..W8].* = (diff_u << @splat(1)) ^ sign;
    }

    while (i < n) : (i += 1) {
        const diff_u: u8 = fp8ToOrderedScalar(cur[i]) -% fp8ToOrderedScalar(base[i]);
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_sve2_delta_decode_fp8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= W8) : (i += W8) {
        const zz: VecU8 = in_planes[i..][0..W8].*;
        const lsb: VecU8 = zz & @as(VecU8, @splat(1));
        const diff_u: VecU8 = (zz >> @splat(1)) ^ (@as(VecU8, @splat(0)) -% lsb);
        const vb: VecU8 = base[i..][0..W8].*;
        out_cur[i..][0..W8].* = orderedToFp8Vec(fp8ToOrderedVec(vb) +% diff_u);
    }

    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFp8Scalar(fp8ToOrderedScalar(base[i]) +% diff_u);
    }
}

pub export fn epfk_sve2_delta_encode_u8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= W8) : (i += W8) {
        const vc: VecU8 = cur[i..][0..W8].*;
        const vb: VecU8 = base[i..][0..W8].*;
        const diff_u: VecU8 = vc -% vb;
        const diff_i: VecI8 = @bitCast(diff_u);
        const sign: VecU8 = @bitCast(diff_i >> @splat(7));
        out_planes[i..][0..W8].* = (diff_u << @splat(1)) ^ sign;
    }

    while (i < n) : (i += 1) {
        const diff_u: u8 = cur[i] -% base[i];
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_sve2_delta_decode_u8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= W8) : (i += W8) {
        const zz: VecU8 = in_planes[i..][0..W8].*;
        const lsb: VecU8 = zz & @as(VecU8, @splat(1));
        const diff_u: VecU8 = (zz >> @splat(1)) ^ (@as(VecU8, @splat(0)) -% lsb);
        const vb: VecU8 = base[i..][0..W8].*;
        out_cur[i..][0..W8].* = vb +% diff_u;
    }

    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = base[i] +% diff_u;
    }
}

// ---------------------------------------------------------------------------
// Fast 3-Way Parallel Hardware CRC32C with Comptime GF(2) Shift Combine
// ---------------------------------------------------------------------------

const CRC32C_POLY: u32 = 0x82F6_3B78;
const PARALLEL_BLK: usize = 256;

fn gf2MatVecMul(mat: [32]u32, vec_in: u32) u32 {
    var v = vec_in;
    var sum: u32 = 0;
    var idx: usize = 0;
    while (v != 0) : ({
        v >>= 1;
        idx += 1;
    }) {
        if ((v & 1) != 0) sum ^= mat[idx];
    }
    return sum;
}

fn gf2MatSquare(mat: [32]u32) [32]u32 {
    var out: [32]u32 = undefined;
    for (0..32) |j| {
        out[j] = gf2MatVecMul(mat, mat[j]);
    }
    return out;
}

fn gf2ShiftMatrixPow2Bytes(comptime log2_bytes: usize) [32]u32 {
    var m: [32]u32 = undefined;
    m[0] = CRC32C_POLY;
    for (1..32) |j| {
        m[j] = @as(u32, 1) << @intCast(j - 1);
    }
    for (0..3) |_| {
        m = gf2MatSquare(m);
    }
    for (0..log2_bytes) |_| {
        m = gf2MatSquare(m);
    }
    return m;
}

fn buildByteShiftTable(comptime log2_bytes: usize) [4][256]u32 {
    @setEvalBranchQuota(500_000);
    const m = gf2ShiftMatrixPow2Bytes(log2_bytes);
    var tbl: [4][256]u32 = undefined;
    for (0..4) |byte_pos| {
        for (0..256) |b| {
            const shifted: u32 = @as(u32, @intCast(b)) << @intCast(byte_pos * 8);
            tbl[byte_pos][b] = gf2MatVecMul(m, shifted);
        }
    }
    return tbl;
}

const SHIFT_256_TBL: [4][256]u32 = buildByteShiftTable(8);
const SHIFT_512_TBL: [4][256]u32 = buildByteShiftTable(9);

inline fn applyShiftTable(tbl: *const [4][256]u32, x: u32) u32 {
    return tbl[0][x & 0xFF] ^
        tbl[1][(x >> 8) & 0xFF] ^
        tbl[2][(x >> 16) & 0xFF] ^
        tbl[3][(x >> 24) & 0xFF];
}

fn scalarCrc32cFallback(seed: u32, data: [*]const u8, len: usize) u32 {
    const table: [256]u32 = comptime blk: {
        @setEvalBranchQuota(10_000);
        var t: [256]u32 = undefined;
        for (0..256) |idx| {
            var c: u32 = @intCast(idx);
            for (0..8) |_| {
                c = if ((c & 1) != 0) (c >> 1) ^ CRC32C_POLY else (c >> 1);
            }
            t[idx] = c;
        }
        break :blk t;
    };
    var crc: u32 = ~seed;
    for (0..len) |i| {
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xFF];
    }
    return ~crc;
}

/// 3-way parallel ARMv8 CRC32C saturating triple-issue CRC pipes on Neoverse N2/V2.
pub export fn epfk_sve2_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    if (comptime !has_arm_crc) {
        return scalarCrc32cFallback(seed, data, len);
    }

    var crc: u32 = ~seed;
    var i: usize = 0;

    while (len - i >= 3 * PARALLEL_BLK) : (i += 3 * PARALLEL_BLK) {
        var c0: u32 = crc;
        var c1: u32 = 0;
        var c2: u32 = 0;
        var k: usize = 0;
        while (k < PARALLEL_BLK) : (k += 8) {
            const w0 = std.mem.readInt(u64, data[i + k ..][0..8], .little);
            const w1 = std.mem.readInt(u64, data[i + PARALLEL_BLK + k ..][0..8], .little);
            const w2 = std.mem.readInt(u64, data[i + 2 * PARALLEL_BLK + k ..][0..8], .little);
            asm ("crc32cx %[c:w], %[c:w], %[w:x]"
                : [c] "+r" (c0),
                : [w] "r" (w0),
            );
            asm ("crc32cx %[c:w], %[c:w], %[w:x]"
                : [c] "+r" (c1),
                : [w] "r" (w1),
            );
            asm ("crc32cx %[c:w], %[c:w], %[w:x]"
                : [c] "+r" (c2),
                : [w] "r" (w2),
            );
        }
        crc = applyShiftTable(&SHIFT_512_TBL, c0) ^ applyShiftTable(&SHIFT_256_TBL, c1) ^ c2;
    }

    while (len - i >= 8) : (i += 8) {
        const word = std.mem.readInt(u64, data[i..][0..8], .little);
        asm ("crc32cx %[c:w], %[c:w], %[w:x]"
            : [c] "+r" (crc),
            : [w] "r" (word),
        );
    }

    if (len - i >= 4) {
        const word32 = std.mem.readInt(u32, data[i..][0..4], .little);
        asm ("crc32cw %[c:w], %[c:w], %[w:w]"
            : [c] "+r" (crc),
            : [w] "r" (word32),
        );
        i += 4;
    }

    while (i < len) : (i += 1) {
        const byte32: u32 = data[i];
        asm ("crc32cb %[c:w], %[c:w], %[b:w]"
            : [c] "+r" (crc),
            : [b] "r" (byte32),
        );
    }

    return ~crc;
}
