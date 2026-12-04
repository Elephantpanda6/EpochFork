//! EpochFork AVX2 + SSE4.2 (x86_64_v3) kernels.
//! Compiled strictly in an isolated x86_64_v3 translation unit and dispatched
//! only after runtime CPUID + XGETBV verification in `root.zig`.

const std = @import("std");

const Vec16u16 = @Vector(16, u16);
const Vec16i16 = @Vector(16, i16);
const Vec8u32 = @Vector(8, u32);
const Vec8i32 = @Vector(8, i32);

inline fn bf16ToOrderedScalar(bits: u16) u16 {
    const mask: u16 = if ((bits & 0x8000) != 0) 0xFFFF else 0x8000;
    return bits ^ mask;
}

inline fn orderedToBf16Scalar(ord: u16) u16 {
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

inline fn bf16ToOrderedVec(bits: Vec16u16) Vec16u16 {
    const sbits: Vec16i16 = @bitCast(bits);
    const sign_mask: Vec16u16 = @bitCast(sbits >> @splat(15));
    const flip_mask: Vec16u16 = sign_mask | @as(Vec16u16, @splat(0x8000));
    return bits ^ flip_mask;
}

inline fn orderedToBf16Vec(ord: Vec16u16) Vec16u16 {
    const sord: Vec16i16 = @bitCast(ord);
    // Negative original values have sign bit 0 in ordered form -> mask 0xFFFF.
    // Positive original values have sign bit 1 in ordered form -> mask 0x8000.
    const pos_mask: Vec16u16 = @bitCast(sord >> @splat(15));
    const neg_mask: Vec16u16 = ~pos_mask;
    const flip_mask: Vec16u16 = neg_mask | @as(Vec16u16, @splat(0x8000));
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
    const neg_mask: Vec8u32 = ~pos_mask;
    const flip_mask: Vec8u32 = neg_mask | @as(Vec8u32, @splat(0x8000_0000));
    return ord ^ flip_mask;
}

pub export fn epfk_avx2_delta_encode_bf16(
    cur: [*]const u16,
    base: [*]const u16,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    const plane_hi = out_planes;
    const plane_lo = out_planes + n;
    var i: usize = 0;

    while (i + 16 <= n) : (i += 16) {
        const vc: Vec16u16 = cur[i..][0..16].*;
        const vb: Vec16u16 = base[i..][0..16].*;
        const oc = bf16ToOrderedVec(vc);
        const ob = bf16ToOrderedVec(vb);
        const diff_u: Vec16u16 = oc -% ob;
        const diff_i: Vec16i16 = @bitCast(diff_u);
        const sign: Vec16u16 = @bitCast(diff_i >> @splat(15));
        const zz: Vec16u16 = (diff_u << @splat(1)) ^ sign;
        const hi: @Vector(16, u8) = @truncate(zz >> @splat(8));
        const lo: @Vector(16, u8) = @truncate(zz);
        plane_hi[i..][0..16].* = hi;
        plane_lo[i..][0..16].* = lo;
    }

    while (i < n) : (i += 1) {
        const diff_u: u16 = bf16ToOrderedScalar(cur[i]) -% bf16ToOrderedScalar(base[i]);
        const diff_i: i16 = @bitCast(diff_u);
        const zz: u16 = (diff_u << 1) ^ @as(u16, @bitCast(diff_i >> 15));
        plane_hi[i] = @truncate(zz >> 8);
        plane_lo[i] = @truncate(zz);
    }
}

pub export fn epfk_avx2_delta_decode_bf16(
    in_planes: [*]const u8,
    base: [*]const u16,
    out_cur: [*]u16,
    n: usize,
) callconv(.c) void {
    const plane_hi = in_planes;
    const plane_lo = in_planes + n;
    var i: usize = 0;

    while (i + 16 <= n) : (i += 16) {
        const hi_u8: @Vector(16, u8) = plane_hi[i..][0..16].*;
        const lo_u8: @Vector(16, u8) = plane_lo[i..][0..16].*;
        const hi: Vec16u16 = hi_u8;
        const lo: Vec16u16 = lo_u8;
        const zz: Vec16u16 = (hi << @splat(8)) | lo;
        const lsb: Vec16u16 = zz & @as(Vec16u16, @splat(1));
        const diff_u: Vec16u16 = (zz >> @splat(1)) ^ (@as(Vec16u16, @splat(0)) -% lsb);
        const vb: Vec16u16 = base[i..][0..16].*;
        const oc: Vec16u16 = bf16ToOrderedVec(vb) +% diff_u;
        out_cur[i..][0..16].* = orderedToBf16Vec(oc);
    }

    while (i < n) : (i += 1) {
        const zz: u16 = (@as(u16, plane_hi[i]) << 8) | @as(u16, plane_lo[i]);
        const diff_u: u16 = (zz >> 1) ^ (0 -% (zz & 1));
        const oc: u16 = bf16ToOrderedScalar(base[i]) +% diff_u;
        out_cur[i] = orderedToBf16Scalar(oc);
    }
}

pub export fn epfk_avx2_delta_encode_fp32(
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

    while (i + 8 <= n) : (i += 8) {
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

pub export fn epfk_avx2_delta_decode_fp32(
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

    while (i + 8 <= n) : (i += 8) {
        const b3: Vec8u32 = @as(@Vector(8, u8), p3[i..][0..8].*);
        const b2: Vec8u32 = @as(@Vector(8, u8), p2[i..][0..8].*);
        const b1: Vec8u32 = @as(@Vector(8, u8), p1[i..][0..8].*);
        const b0: Vec8u32 = @as(@Vector(8, u8), p0[i..][0..8].*);
        const zz: Vec8u32 = (b3 << @splat(24)) | (b2 << @splat(16)) | (b1 << @splat(8)) | b0;
        const lsb: Vec8u32 = zz & @as(Vec8u32, @splat(1));
        const diff_u: Vec8u32 = (zz >> @splat(1)) ^ (@as(Vec8u32, @splat(0)) -% lsb);
        const vb: Vec8u32 = base[i..][0..8].*;
        const oc: Vec8u32 = fp32ToOrderedVec(vb) +% diff_u;
        out_cur[i..][0..8].* = orderedToFp32Vec(oc);
    }

    while (i < n) : (i += 1) {
        const zz: u32 = (@as(u32, p3[i]) << 24) |
            (@as(u32, p2[i]) << 16) |
            (@as(u32, p1[i]) << 8) |
            @as(u32, p0[i]);
        const diff_u: u32 = (zz >> 1) ^ (0 -% (zz & 1));
        const oc: u32 = fp32ToOrderedScalar(base[i]) +% diff_u;
        out_cur[i] = orderedToFp32Scalar(oc);
    }
}

/// Hardware SSE4.2 CRC32C using inline x86_64 `crc32q` / `crc32b` instructions.
pub export fn epfk_sse42_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    var crc: u64 = ~@as(u64, seed) & 0xFFFF_FFFF;
    var i: usize = 0;

    while (i + 8 <= len) : (i += 8) {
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
