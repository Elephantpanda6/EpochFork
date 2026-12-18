//! EpochFork ARM64 NEON + ARMv8 CRC32C kernels.
//! Compiled in an isolated `aarch64 +neon +crc` translation unit.
//! NEON delta & transpose kernels are safe on all ARMv8-A AArch64 CPUs;
//! `epfk_neon_crc32c` is dispatched strictly after runtime CRC32 verification in `root.zig`.

const std = @import("std");
const builtin = @import("builtin");

const Vec16u16 = @Vector(16, u16);
const Vec16i16 = @Vector(16, i16);
const Vec8u32 = @Vector(8, u32);
const Vec8i32 = @Vector(8, i32);
const Vec32u8 = @Vector(32, u8);
const Vec32i8 = @Vector(32, i8);
const Vec16u8 = @Vector(16, u8);
const Vec8u16 = @Vector(8, u16);

// ---------------------------------------------------------------------------
// Scalar helpers (tail elements)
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
// NEON SIMD ordered-float bijections (2x 128-bit unrolled for dual-issue ILP)
// ---------------------------------------------------------------------------

inline fn float16ToOrderedVec(bits: Vec16u16) Vec16u16 {
    const sbits: Vec16i16 = @bitCast(bits);
    const sign_mask: Vec16u16 = @bitCast(sbits >> @splat(15));
    const flip_mask: Vec16u16 = sign_mask | @as(Vec16u16, @splat(0x8000));
    return bits ^ flip_mask;
}

inline fn orderedToFloat16Vec(ord: Vec16u16) Vec16u16 {
    const sord: Vec16i16 = @bitCast(ord);
    const pos_mask: Vec16u16 = @bitCast(sord >> @splat(15));
    const flip_mask: Vec16u16 = (~pos_mask) | @as(Vec16u16, @splat(0x8000));
    return ord ^ flip_mask;
}

inline fn fp32ToOrderedVec(bits: Vec8u32) Vec8u32 {
    const sbits: Vec8i32 = @bitCast(bits);
    const sign_mask: Vec8u32 = @bitCast(sbits >> @splat(31));
    const flip_mask: Vec8u32 = sign_mask | @as(Vec8u32, @splat(0x8000_0000));
    return bits ^ flip_mask;
}

inline fn orderedToFp32Vec(ord: Vec8u32) Vec8u32 {
    const sord: Vec8i32 = @bitCast(ord);
    const pos_mask: Vec8u32 = @bitCast(sord >> @splat(31));
    const flip_mask: Vec8u32 = (~pos_mask) | @as(Vec8u32, @splat(0x8000_0000));
    return ord ^ flip_mask;
}

inline fn fp8ToOrderedVec(bits: Vec32u8) Vec32u8 {
    const sbits: Vec32i8 = @bitCast(bits);
    const sign_mask: Vec32u8 = @bitCast(sbits >> @splat(7));
    const flip_mask: Vec32u8 = sign_mask | @as(Vec32u8, @splat(0x80));
    return bits ^ flip_mask;
}

inline fn orderedToFp8Vec(ord: Vec32u8) Vec32u8 {
    const sord: Vec32i8 = @bitCast(ord);
    const pos_mask: Vec32u8 = @bitCast(sord >> @splat(7));
    const flip_mask: Vec32u8 = (~pos_mask) | @as(Vec32u8, @splat(0x80));
    return ord ^ flip_mask;
}

// ---------------------------------------------------------------------------
// BF16 / FP16 Ordered-Float ZigZag Delta + Byte-Plane Split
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

    while (n - i >= 16) : (i += 16) {
        const vc: Vec16u16 = cur[i..][0..16].*;
        const vb: Vec16u16 = base[i..][0..16].*;
        const diff_u: Vec16u16 = float16ToOrderedVec(vc) -% float16ToOrderedVec(vb);
        const diff_i: Vec16i16 = @bitCast(diff_u);
        const sign: Vec16u16 = @bitCast(diff_i >> @splat(15));
        const zz: Vec16u16 = (diff_u << @splat(1)) ^ sign;
        plane_hi[i..][0..16].* = @as(@Vector(16, u8), @truncate(zz >> @splat(8)));
        plane_lo[i..][0..16].* = @as(@Vector(16, u8), @truncate(zz));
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

    while (n - i >= 16) : (i += 16) {
        const hi: Vec16u16 = @as(@Vector(16, u8), plane_hi[i..][0..16].*);
        const lo: Vec16u16 = @as(@Vector(16, u8), plane_lo[i..][0..16].*);
        const zz: Vec16u16 = (hi << @splat(8)) | lo;
        const lsb: Vec16u16 = zz & @as(Vec16u16, @splat(1));
        const diff_u: Vec16u16 = (zz >> @splat(1)) ^ (@as(Vec16u16, @splat(0)) -% lsb);
        const vb: Vec16u16 = base[i..][0..16].*;
        out_cur[i..][0..16].* = orderedToFloat16Vec(float16ToOrderedVec(vb) +% diff_u);
    }

    while (i < n) : (i += 1) {
        const zz: u16 = (@as(u16, plane_hi[i]) << 8) | @as(u16, plane_lo[i]);
        const diff_u: u16 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFloat16Scalar(float16ToOrderedScalar(base[i]) +% diff_u);
    }
}

pub export fn epfk_neon_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeFloat16Impl(cur, base, out_planes, n);
}

pub export fn epfk_neon_delta_decode_bf16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    deltaDecodeFloat16Impl(in_planes, base, out_cur, n);
}

pub export fn epfk_neon_delta_encode_fp16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeFloat16Impl(cur, base, out_planes, n);
}

pub export fn epfk_neon_delta_decode_fp16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    deltaDecodeFloat16Impl(in_planes, base, out_cur, n);
}

// ---------------------------------------------------------------------------
// FP32 Ordered-Float ZigZag Delta + 4-Plane Split
// ---------------------------------------------------------------------------

pub export fn epfk_neon_delta_encode_fp32(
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

    while (n - i >= 8) : (i += 8) {
        const vc: Vec8u32 = cur[i..][0..8].*;
        const vb: Vec8u32 = base[i..][0..8].*;
        const diff_u: Vec8u32 = fp32ToOrderedVec(vc) -% fp32ToOrderedVec(vb);
        const diff_i: Vec8i32 = @bitCast(diff_u);
        const sign: Vec8u32 = @bitCast(diff_i >> @splat(31));
        const zz: Vec8u32 = (diff_u << @splat(1)) ^ sign;
        p3[i..][0..8].* = @as(@Vector(8, u8), @truncate(zz >> @splat(24)));
        p2[i..][0..8].* = @as(@Vector(8, u8), @truncate(zz >> @splat(16)));
        p1[i..][0..8].* = @as(@Vector(8, u8), @truncate(zz >> @splat(8)));
        p0[i..][0..8].* = @as(@Vector(8, u8), @truncate(zz));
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

pub export fn epfk_neon_delta_decode_fp32(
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

    while (n - i >= 8) : (i += 8) {
        const b3: Vec8u32 = @as(@Vector(8, u8), p3[i..][0..8].*);
        const b2: Vec8u32 = @as(@Vector(8, u8), p2[i..][0..8].*);
        const b1: Vec8u32 = @as(@Vector(8, u8), p1[i..][0..8].*);
        const b0: Vec8u32 = @as(@Vector(8, u8), p0[i..][0..8].*);
        const zz: Vec8u32 = (b3 << @splat(24)) | (b2 << @splat(16)) | (b1 << @splat(8)) | b0;
        const lsb: Vec8u32 = zz & @as(Vec8u32, @splat(1));
        const diff_u: Vec8u32 = (zz >> @splat(1)) ^ (@as(Vec8u32, @splat(0)) -% lsb);
        const vb: Vec8u32 = base[i..][0..8].*;
        out_cur[i..][0..8].* = orderedToFp32Vec(fp32ToOrderedVec(vb) +% diff_u);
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
// FP8 (E4M3/E5M2) Ordered-Float ZigZag Delta
// ---------------------------------------------------------------------------

pub export fn epfk_neon_delta_encode_fp8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= 32) : (i += 32) {
        const vc: Vec32u8 = cur[i..][0..32].*;
        const vb: Vec32u8 = base[i..][0..32].*;
        const diff_u: Vec32u8 = fp8ToOrderedVec(vc) -% fp8ToOrderedVec(vb);
        const diff_i: Vec32i8 = @bitCast(diff_u);
        const sign: Vec32u8 = @bitCast(diff_i >> @splat(7));
        const zz: Vec32u8 = (diff_u << @splat(1)) ^ sign;
        out_planes[i..][0..32].* = zz;
    }

    while (i < n) : (i += 1) {
        const diff_u: u8 = fp8ToOrderedScalar(cur[i]) -% fp8ToOrderedScalar(base[i]);
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_neon_delta_decode_fp8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;

    while (n - i >= 32) : (i += 32) {
        const zz: Vec32u8 = in_planes[i..][0..32].*;
        const lsb: Vec32u8 = zz & @as(Vec32u8, @splat(1));
        const diff_u: Vec32u8 = (zz >> @splat(1)) ^ (@as(Vec32u8, @splat(0)) -% lsb);
        const vb: Vec32u8 = base[i..][0..32].*;
        out_cur[i..][0..32].* = orderedToFp8Vec(fp8ToOrderedVec(vb) +% diff_u);
    }

    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = orderedToFp8Scalar(fp8ToOrderedScalar(base[i]) +% diff_u);
    }
}

// ---------------------------------------------------------------------------
// INT8 / U8 Modular ZigZag Delta
// ---------------------------------------------------------------------------

inline fn deltaEncodeU8Impl(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) void {
    var i: usize = 0;

    while (n - i >= 32) : (i += 32) {
        const vc: Vec32u8 = cur[i..][0..32].*;
        const vb: Vec32u8 = base[i..][0..32].*;
        const diff_u: Vec32u8 = vc -% vb;
        const diff_i: Vec32i8 = @bitCast(diff_u);
        const sign: Vec32u8 = @bitCast(diff_i >> @splat(7));
        out_planes[i..][0..32].* = (diff_u << @splat(1)) ^ sign;
    }

    while (i < n) : (i += 1) {
        const diff_u: u8 = cur[i] -% base[i];
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

inline fn deltaDecodeU8Impl(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) void {
    var i: usize = 0;

    while (n - i >= 32) : (i += 32) {
        const zz: Vec32u8 = in_planes[i..][0..32].*;
        const lsb: Vec32u8 = zz & @as(Vec32u8, @splat(1));
        const diff_u: Vec32u8 = (zz >> @splat(1)) ^ (@as(Vec32u8, @splat(0)) -% lsb);
        const vb: Vec32u8 = base[i..][0..32].*;
        out_cur[i..][0..32].* = vb +% diff_u;
    }

    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur[i] = base[i] +% diff_u;
    }
}

pub export fn epfk_neon_delta_encode_int8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeU8Impl(cur, base, out_planes, n);
}

pub export fn epfk_neon_delta_decode_int8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaDecodeU8Impl(in_planes, base, out_cur, n);
}

pub export fn epfk_neon_delta_encode_u8(
    cur: [*]const u8,
    base: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaEncodeU8Impl(cur, base, out_planes, n);
}

pub export fn epfk_neon_delta_decode_u8(
    in_planes: [*]const u8,
    base: [*]const u8,
    out_cur: [*]u8,
    n: usize,
) callconv(.c) void {
    deltaDecodeU8Impl(in_planes, base, out_cur, n);
}

// ---------------------------------------------------------------------------
// NEON Byte-Plane Transpose / Untranspose (lowers directly to UZP1/UZP2 & ZIP1/ZIP2)
// ---------------------------------------------------------------------------

const UZP1_U8_MASK = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
const UZP2_U8_MASK = [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };
const ZIP1_U8_MASK = [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
const ZIP2_U8_MASK = [16]i32{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 };
const ZIP1_U16_MASK = [8]i32{ 0, -1, 1, -2, 2, -3, 3, -4 };
const ZIP2_U16_MASK = [8]i32{ 4, -5, 5, -6, 6, -7, 7, -8 };

/// Transposes `n` little-endian 2-byte elements from `src` (`2*n` bytes)
/// into MSB-first byte planes: `out_planes[0..n]` = high bytes, `out_planes[n..2*n]` = low bytes.
pub export fn epfk_neon_byte_plane_transpose_2(
    src: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const plane_hi = out_planes;
    const plane_lo = out_planes + n;
    var i: usize = 0;

    while (n - i >= 16) : (i += 16) {
        const v0: Vec16u8 = src[2 * i ..][0..16].*;
        const v1: Vec16u8 = src[2 * i + 16 ..][0..16].*;
        const lo: Vec16u8 = @shuffle(u8, v0, v1, UZP1_U8_MASK);
        const hi: Vec16u8 = @shuffle(u8, v0, v1, UZP2_U8_MASK);
        plane_hi[i..][0..16].* = hi;
        plane_lo[i..][0..16].* = lo;
    }

    while (i < n) : (i += 1) {
        plane_lo[i] = src[2 * i];
        plane_hi[i] = src[2 * i + 1];
    }
}

/// Inverse of `epfk_neon_byte_plane_transpose_2`.
pub export fn epfk_neon_byte_plane_untranspose_2(
    in_planes: [*]const u8,
    dst: [*]u8,
    n: usize,
) callconv(.c) void {
    const plane_hi = in_planes;
    const plane_lo = in_planes + n;
    var i: usize = 0;

    while (n - i >= 16) : (i += 16) {
        const hi: Vec16u8 = plane_hi[i..][0..16].*;
        const lo: Vec16u8 = plane_lo[i..][0..16].*;
        const out0: Vec16u8 = @shuffle(u8, lo, hi, ZIP1_U8_MASK);
        const out1: Vec16u8 = @shuffle(u8, lo, hi, ZIP2_U8_MASK);
        dst[2 * i ..][0..16].* = out0;
        dst[2 * i + 16 ..][0..16].* = out1;
    }

    while (i < n) : (i += 1) {
        dst[2 * i] = plane_lo[i];
        dst[2 * i + 1] = plane_hi[i];
    }
}

/// Transposes `n` little-endian 4-byte elements from `src` (`4*n` bytes)
/// into MSB-first byte planes: `[p3, p2, p1, p0]` each of length `n`.
pub export fn epfk_neon_byte_plane_transpose_4(
    src: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const p3 = out_planes;
    const p2 = out_planes + n;
    const p1 = out_planes + 2 * n;
    const p0 = out_planes + 3 * n;
    var i: usize = 0;

    while (n - i >= 16) : (i += 16) {
        const base_off = 4 * i;
        const v0: Vec16u8 = src[base_off..][0..16].*;
        const v1: Vec16u8 = src[base_off + 16 ..][0..16].*;
        const v2: Vec16u8 = src[base_off + 32 ..][0..16].*;
        const v3: Vec16u8 = src[base_off + 48 ..][0..16].*;

        const e01: Vec16u8 = @shuffle(u8, v0, v1, UZP1_U8_MASK);
        const o01: Vec16u8 = @shuffle(u8, v0, v1, UZP2_U8_MASK);
        const e23: Vec16u8 = @shuffle(u8, v2, v3, UZP1_U8_MASK);
        const o23: Vec16u8 = @shuffle(u8, v2, v3, UZP2_U8_MASK);

        p0[i..][0..16].* = @shuffle(u8, e01, e23, UZP1_U8_MASK);
        p2[i..][0..16].* = @shuffle(u8, e01, e23, UZP2_U8_MASK);
        p1[i..][0..16].* = @shuffle(u8, o01, o23, UZP1_U8_MASK);
        p3[i..][0..16].* = @shuffle(u8, o01, o23, UZP2_U8_MASK);
    }

    while (i < n) : (i += 1) {
        p0[i] = src[4 * i];
        p1[i] = src[4 * i + 1];
        p2[i] = src[4 * i + 2];
        p3[i] = src[4 * i + 3];
    }
}

/// Inverse of `epfk_neon_byte_plane_transpose_4`.
pub export fn epfk_neon_byte_plane_untranspose_4(
    in_planes: [*]const u8,
    dst: [*]u8,
    n: usize,
) callconv(.c) void {
    const p3 = in_planes;
    const p2 = in_planes + n;
    const p1 = in_planes + 2 * n;
    const p0 = in_planes + 3 * n;
    var i: usize = 0;

    while (n - i >= 16) : (i += 16) {
        const b3: Vec16u8 = p3[i..][0..16].*;
        const b2: Vec16u8 = p2[i..][0..16].*;
        const b1: Vec16u8 = p1[i..][0..16].*;
        const b0: Vec16u8 = p0[i..][0..16].*;

        const lo01: Vec8u16 = @bitCast(@shuffle(u8, b0, b1, ZIP1_U8_MASK));
        const hi01: Vec8u16 = @bitCast(@shuffle(u8, b2, b3, ZIP1_U8_MASK));
        const lo23: Vec8u16 = @bitCast(@shuffle(u8, b0, b1, ZIP2_U8_MASK));
        const hi23: Vec8u16 = @bitCast(@shuffle(u8, b2, b3, ZIP2_U8_MASK));

        const out0: Vec16u8 = @bitCast(@shuffle(u16, lo01, hi01, ZIP1_U16_MASK));
        const out1: Vec16u8 = @bitCast(@shuffle(u16, lo01, hi01, ZIP2_U16_MASK));
        const out2: Vec16u8 = @bitCast(@shuffle(u16, lo23, hi23, ZIP1_U16_MASK));
        const out3: Vec16u8 = @bitCast(@shuffle(u16, lo23, hi23, ZIP2_U16_MASK));

        const base_off = 4 * i;
        dst[base_off..][0..16].* = out0;
        dst[base_off + 16 ..][0..16].* = out1;
        dst[base_off + 32 ..][0..16].* = out2;
        dst[base_off + 48 ..][0..16].* = out3;
    }

    while (i < n) : (i += 1) {
        dst[4 * i] = p0[i];
        dst[4 * i + 1] = p1[i];
        dst[4 * i + 2] = p2[i];
        dst[4 * i + 3] = p3[i];
    }
}

// ---------------------------------------------------------------------------
// ARMv8 Hardware CRC32C (Castagnoli) Helper
// ---------------------------------------------------------------------------

const has_arm_crc: bool = builtin.cpu.arch == .aarch64 and
    std.Target.aarch64.featureSetHas(builtin.cpu.features, .crc);

fn scalarCrc32cFallback(seed: u32, data: [*]const u8, len: usize) u32 {
    const table: [256]u32 = comptime blk: {
        @setEvalBranchQuota(10_000);
        var t: [256]u32 = undefined;
        for (0..256) |idx| {
            var c: u32 = @intCast(idx);
            for (0..8) |_| {
                c = if ((c & 1) != 0) (c >> 1) ^ 0x82F6_3B78 else (c >> 1);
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

/// Hardware ARMv8 CRC32C (`crc32cx`/`crc32cw`/`crc32cb`), compiled in `+crc` unit
/// and dispatched strictly after runtime CRC32 verification.
pub export fn epfk_neon_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    if (comptime !has_arm_crc) {
        return scalarCrc32cFallback(seed, data, len);
    }

    var crc: u32 = ~seed;
    var i: usize = 0;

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
