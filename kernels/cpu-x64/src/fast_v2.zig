//! EpochFork High-Throughput v2 Kernels (Standalone Zig 0.17.1 Module)
//!
//! Self-contained v2 kernel suite (does not modify legacy `root.zig`, `avx2.zig`, or `avx512.zig`):
//! - L2-tiled ordered-float ZigZag delta encode/decode on raw unaligned byte pointers
//!   supporting BF16, FP16, FP32, FP8 (E4M3/E5M2), and INT8/U8
//! - 3-way parallel CRC32C (Castagnoli) with comptime GF(2) 256B/512B combine tables
//! - O(N) rolling `ntHash` k-mer token hasher (independent of k)
//! - O(N + m log m) exact integer-packed SuperMinHash with early-exit threshold
//! - O(N log B) Best-Fit Decreasing bin packer (`epfk_pack_bfd_segtree`) +
//!   O(N log B) max-segment-tree First-Fit Decreasing packer (`epfk_pack_ffd_segtree`)
//! - Batched 4-round cycle-walking Philox Feistel PRP (`epfk_philox_permute_batch` & inverse)
//! - Differential unit tests across edge lengths {0,1,7,15,16,17,31,32,33,1025} and IEEE-754 corners.

const std = @import("std");
const builtin = @import("builtin");

const Vec32u8 = @Vector(32, u8);
const Vec32i8 = @Vector(32, i8);
const Vec16u8 = @Vector(16, u8);
const Vec16u16 = @Vector(16, u16);
const Vec16i16 = @Vector(16, i16);
const Vec8u8 = @Vector(8, u8);
const Vec8u32 = @Vector(8, u32);
const Vec8i32 = @Vector(8, i32);

// L1/L2 cache-friendly tile sizes (keep 2-plane/4-plane staging buffers <= 8 KiB in L1D)
const TILE_16: usize = 4096;
const TILE_32: usize = 2048;

// ---------------------------------------------------------------------------
// Ordered-Float Bijections (Scalar + SIMD)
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

inline fn float16ToOrderedVec(bits: Vec16u16) Vec16u16 {
    const sbits: Vec16i16 = @bitCast(bits);
    const sign_mask: Vec16u16 = @bitCast(sbits >> @splat(15));
    return bits ^ (sign_mask | @as(Vec16u16, @splat(0x8000)));
}

inline fn orderedToFloat16Vec(ord: Vec16u16) Vec16u16 {
    const sord: Vec16i16 = @bitCast(ord);
    const pos_mask: Vec16u16 = @bitCast(sord >> @splat(15));
    return ord ^ ((~pos_mask) | @as(Vec16u16, @splat(0x8000)));
}

inline fn fp32ToOrderedVec(bits: Vec8u32) Vec8u32 {
    const sbits: Vec8i32 = @bitCast(bits);
    const sign_mask: Vec8u32 = @bitCast(sbits >> @splat(31));
    return bits ^ (sign_mask | @as(Vec8u32, @splat(0x8000_0000)));
}

inline fn orderedToFp32Vec(ord: Vec8u32) Vec8u32 {
    const sord: Vec8i32 = @bitCast(ord);
    const pos_mask: Vec8u32 = @bitCast(sord >> @splat(31));
    return ord ^ ((~pos_mask) | @as(Vec8u32, @splat(0x8000_0000)));
}

inline fn fp8ToOrderedVec(bits: Vec32u8) Vec32u8 {
    const sbits: Vec32i8 = @bitCast(bits);
    const sign_mask: Vec32u8 = @bitCast(sbits >> @splat(7));
    return bits ^ (sign_mask | @as(Vec32u8, @splat(0x80)));
}

inline fn orderedToFp8Vec(ord: Vec32u8) Vec32u8 {
    const sord: Vec32i8 = @bitCast(ord);
    const pos_mask: Vec32u8 = @bitCast(sord >> @splat(7));
    return ord ^ ((~pos_mask) | @as(Vec32u8, @splat(0x80)));
}

// ---------------------------------------------------------------------------
// 1. L2-Tiled Ordered-Float Delta Codecs on Raw Unaligned Byte Pointers
// ---------------------------------------------------------------------------

fn tiledDeltaEncodeFloat16(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) void {
    if (n == 0) return;

    var tile_hi: [TILE_16]u8 = undefined;
    var tile_lo: [TILE_16]u8 = undefined;
    var t_start: usize = 0;

    while (t_start < n) {
        const t_len = @min(TILE_16, n - t_start);
        const c_ptr = cur_bytes + 2 * t_start;
        const b_ptr = base_bytes + 2 * t_start;
        var i: usize = 0;

        while (t_len - i >= 16) : (i += 16) {
            const vc: Vec16u16 = @bitCast(@as(Vec32u8, c_ptr[2 * i ..][0..32].*));
            const vb: Vec16u16 = @bitCast(@as(Vec32u8, b_ptr[2 * i ..][0..32].*));
            const diff_u: Vec16u16 = float16ToOrderedVec(vc) -% float16ToOrderedVec(vb);
            const diff_i: Vec16i16 = @bitCast(diff_u);
            const sign: Vec16u16 = @bitCast(diff_i >> @splat(15));
            const zz: Vec16u16 = (diff_u << @splat(1)) ^ sign;
            tile_hi[i..][0..16].* = @as(Vec16u8, @truncate(zz >> @splat(8)));
            tile_lo[i..][0..16].* = @as(Vec16u8, @truncate(zz));
        }

        while (i < t_len) : (i += 1) {
            const c_u16 = std.mem.readInt(u16, c_ptr[2 * i ..][0..2], .little);
            const b_u16 = std.mem.readInt(u16, b_ptr[2 * i ..][0..2], .little);
            const diff_u: u16 = float16ToOrderedScalar(c_u16) -% float16ToOrderedScalar(b_u16);
            const diff_i: i16 = @bitCast(diff_u);
            const zz: u16 = (diff_u << 1) ^ @as(u16, @bitCast(diff_i >> 15));
            tile_hi[i] = @truncate(zz >> 8);
            tile_lo[i] = @truncate(zz);
        }

        @memcpy((out_planes + t_start)[0..t_len], tile_hi[0..t_len]);
        @memcpy((out_planes + n + t_start)[0..t_len], tile_lo[0..t_len]);
        t_start += t_len;
    }
}

fn tiledDeltaDecodeFloat16(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) void {
    if (n == 0) return;

    var tile_hi: [TILE_16]u8 = undefined;
    var tile_lo: [TILE_16]u8 = undefined;
    var t_start: usize = 0;

    while (t_start < n) {
        const t_len = @min(TILE_16, n - t_start);
        @memcpy(tile_hi[0..t_len], (in_planes + t_start)[0..t_len]);
        @memcpy(tile_lo[0..t_len], (in_planes + n + t_start)[0..t_len]);

        const b_ptr = base_bytes + 2 * t_start;
        const o_ptr = out_cur_bytes + 2 * t_start;
        var i: usize = 0;

        while (t_len - i >= 16) : (i += 16) {
            const hi: Vec16u16 = @as(Vec16u8, tile_hi[i..][0..16].*);
            const lo: Vec16u16 = @as(Vec16u8, tile_lo[i..][0..16].*);
            const zz: Vec16u16 = (hi << @splat(8)) | lo;
            const lsb: Vec16u16 = zz & @as(Vec16u16, @splat(1));
            const diff_u: Vec16u16 = (zz >> @splat(1)) ^ (@as(Vec16u16, @splat(0)) -% lsb);
            const vb: Vec16u16 = @bitCast(@as(Vec32u8, b_ptr[2 * i ..][0..32].*));
            const out_v: Vec16u16 = orderedToFloat16Vec(float16ToOrderedVec(vb) +% diff_u);
            const out_bytes: Vec32u8 = @bitCast(out_v);
            o_ptr[2 * i ..][0..32].* = out_bytes;
        }

        while (i < t_len) : (i += 1) {
            const zz: u16 = (@as(u16, tile_hi[i]) << 8) | @as(u16, tile_lo[i]);
            const diff_u: u16 = (zz >> 1) ^ (0 -% (zz & 1));
            const b_u16 = std.mem.readInt(u16, b_ptr[2 * i ..][0..2], .little);
            const out_u16 = orderedToFloat16Scalar(float16ToOrderedScalar(b_u16) +% diff_u);
            std.mem.writeInt(u16, o_ptr[2 * i ..][0..2], out_u16, .little);
        }

        t_start += t_len;
    }
}

pub export fn epfk_v2_delta_encode_bf16(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    tiledDeltaEncodeFloat16(cur_bytes, base_bytes, out_planes, n);
}

pub export fn epfk_v2_delta_decode_bf16(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) callconv(.c) void {
    tiledDeltaDecodeFloat16(in_planes, base_bytes, out_cur_bytes, n);
}

pub export fn epfk_v2_delta_encode_fp16(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    tiledDeltaEncodeFloat16(cur_bytes, base_bytes, out_planes, n);
}

pub export fn epfk_v2_delta_decode_fp16(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) callconv(.c) void {
    tiledDeltaDecodeFloat16(in_planes, base_bytes, out_cur_bytes, n);
}

pub export fn epfk_v2_delta_encode_fp32(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    if (n == 0) return;

    var tile_p3: [TILE_32]u8 = undefined;
    var tile_p2: [TILE_32]u8 = undefined;
    var tile_p1: [TILE_32]u8 = undefined;
    var tile_p0: [TILE_32]u8 = undefined;
    var t_start: usize = 0;

    while (t_start < n) {
        const t_len = @min(TILE_32, n - t_start);
        const c_ptr = cur_bytes + 4 * t_start;
        const b_ptr = base_bytes + 4 * t_start;
        var i: usize = 0;

        while (t_len - i >= 8) : (i += 8) {
            const vc: Vec8u32 = @bitCast(@as(Vec32u8, c_ptr[4 * i ..][0..32].*));
            const vb: Vec8u32 = @bitCast(@as(Vec32u8, b_ptr[4 * i ..][0..32].*));
            const diff_u: Vec8u32 = fp32ToOrderedVec(vc) -% fp32ToOrderedVec(vb);
            const diff_i: Vec8i32 = @bitCast(diff_u);
            const sign: Vec8u32 = @bitCast(diff_i >> @splat(31));
            const zz: Vec8u32 = (diff_u << @splat(1)) ^ sign;
            tile_p3[i..][0..8].* = @as(Vec8u8, @truncate(zz >> @splat(24)));
            tile_p2[i..][0..8].* = @as(Vec8u8, @truncate(zz >> @splat(16)));
            tile_p1[i..][0..8].* = @as(Vec8u8, @truncate(zz >> @splat(8)));
            tile_p0[i..][0..8].* = @as(Vec8u8, @truncate(zz));
        }

        while (i < t_len) : (i += 1) {
            const c_u32 = std.mem.readInt(u32, c_ptr[4 * i ..][0..4], .little);
            const b_u32 = std.mem.readInt(u32, b_ptr[4 * i ..][0..4], .little);
            const diff_u: u32 = fp32ToOrderedScalar(c_u32) -% fp32ToOrderedScalar(b_u32);
            const diff_i: i32 = @bitCast(diff_u);
            const zz: u32 = (diff_u << 1) ^ @as(u32, @bitCast(diff_i >> 31));
            tile_p3[i] = @truncate(zz >> 24);
            tile_p2[i] = @truncate(zz >> 16);
            tile_p1[i] = @truncate(zz >> 8);
            tile_p0[i] = @truncate(zz);
        }

        @memcpy((out_planes + t_start)[0..t_len], tile_p3[0..t_len]);
        @memcpy((out_planes + n + t_start)[0..t_len], tile_p2[0..t_len]);
        @memcpy((out_planes + 2 * n + t_start)[0..t_len], tile_p1[0..t_len]);
        @memcpy((out_planes + 3 * n + t_start)[0..t_len], tile_p0[0..t_len]);
        t_start += t_len;
    }
}

pub export fn epfk_v2_delta_decode_fp32(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) callconv(.c) void {
    if (n == 0) return;

    var tile_p3: [TILE_32]u8 = undefined;
    var tile_p2: [TILE_32]u8 = undefined;
    var tile_p1: [TILE_32]u8 = undefined;
    var tile_p0: [TILE_32]u8 = undefined;
    var t_start: usize = 0;

    while (t_start < n) {
        const t_len = @min(TILE_32, n - t_start);
        @memcpy(tile_p3[0..t_len], (in_planes + t_start)[0..t_len]);
        @memcpy(tile_p2[0..t_len], (in_planes + n + t_start)[0..t_len]);
        @memcpy(tile_p1[0..t_len], (in_planes + 2 * n + t_start)[0..t_len]);
        @memcpy(tile_p0[0..t_len], (in_planes + 3 * n + t_start)[0..t_len]);

        const b_ptr = base_bytes + 4 * t_start;
        const o_ptr = out_cur_bytes + 4 * t_start;
        var i: usize = 0;

        while (t_len - i >= 8) : (i += 8) {
            const b3: Vec8u32 = @as(Vec8u8, tile_p3[i..][0..8].*);
            const b2: Vec8u32 = @as(Vec8u8, tile_p2[i..][0..8].*);
            const b1: Vec8u32 = @as(Vec8u8, tile_p1[i..][0..8].*);
            const b0: Vec8u32 = @as(Vec8u8, tile_p0[i..][0..8].*);
            const zz: Vec8u32 = (b3 << @splat(24)) | (b2 << @splat(16)) | (b1 << @splat(8)) | b0;
            const lsb: Vec8u32 = zz & @as(Vec8u32, @splat(1));
            const diff_u: Vec8u32 = (zz >> @splat(1)) ^ (@as(Vec8u32, @splat(0)) -% lsb);
            const vb: Vec8u32 = @bitCast(@as(Vec32u8, b_ptr[4 * i ..][0..32].*));
            const out_v: Vec8u32 = orderedToFp32Vec(fp32ToOrderedVec(vb) +% diff_u);
            const out_bytes: Vec32u8 = @bitCast(out_v);
            o_ptr[4 * i ..][0..32].* = out_bytes;
        }

        while (i < t_len) : (i += 1) {
            const zz: u32 = (@as(u32, tile_p3[i]) << 24) |
                (@as(u32, tile_p2[i]) << 16) |
                (@as(u32, tile_p1[i]) << 8) |
                @as(u32, tile_p0[i]);
            const diff_u: u32 = (zz >> 1) ^ (0 -% (zz & 1));
            const b_u32 = std.mem.readInt(u32, b_ptr[4 * i ..][0..4], .little);
            const out_u32 = orderedToFp32Scalar(fp32ToOrderedScalar(b_u32) +% diff_u);
            std.mem.writeInt(u32, o_ptr[4 * i ..][0..4], out_u32, .little);
        }

        t_start += t_len;
    }
}

pub export fn epfk_v2_delta_encode_fp8(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;
    while (n - i >= 32) : (i += 32) {
        const vc: Vec32u8 = cur_bytes[i..][0..32].*;
        const vb: Vec32u8 = base_bytes[i..][0..32].*;
        const diff_u: Vec32u8 = fp8ToOrderedVec(vc) -% fp8ToOrderedVec(vb);
        const diff_i: Vec32i8 = @bitCast(diff_u);
        const sign: Vec32u8 = @bitCast(diff_i >> @splat(7));
        out_planes[i..][0..32].* = (diff_u << @splat(1)) ^ sign;
    }
    while (i < n) : (i += 1) {
        const diff_u: u8 = fp8ToOrderedScalar(cur_bytes[i]) -% fp8ToOrderedScalar(base_bytes[i]);
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_v2_delta_decode_fp8(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;
    while (n - i >= 32) : (i += 32) {
        const zz: Vec32u8 = in_planes[i..][0..32].*;
        const lsb: Vec32u8 = zz & @as(Vec32u8, @splat(1));
        const diff_u: Vec32u8 = (zz >> @splat(1)) ^ (@as(Vec32u8, @splat(0)) -% lsb);
        const vb: Vec32u8 = base_bytes[i..][0..32].*;
        out_cur_bytes[i..][0..32].* = orderedToFp8Vec(fp8ToOrderedVec(vb) +% diff_u);
    }
    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur_bytes[i] = orderedToFp8Scalar(fp8ToOrderedScalar(base_bytes[i]) +% diff_u);
    }
}

pub export fn epfk_v2_delta_encode_int8(
    cur_bytes: [*]const u8,
    base_bytes: [*]const u8,
    out_planes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;
    while (n - i >= 32) : (i += 32) {
        const vc: Vec32u8 = cur_bytes[i..][0..32].*;
        const vb: Vec32u8 = base_bytes[i..][0..32].*;
        const diff_u: Vec32u8 = vc -% vb;
        const diff_i: Vec32i8 = @bitCast(diff_u);
        const sign: Vec32u8 = @bitCast(diff_i >> @splat(7));
        out_planes[i..][0..32].* = (diff_u << @splat(1)) ^ sign;
    }
    while (i < n) : (i += 1) {
        const diff_u: u8 = cur_bytes[i] -% base_bytes[i];
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

pub export fn epfk_v2_delta_decode_int8(
    in_planes: [*]const u8,
    base_bytes: [*]const u8,
    out_cur_bytes: [*]u8,
    n: usize,
) callconv(.c) void {
    var i: usize = 0;
    while (n - i >= 32) : (i += 32) {
        const zz: Vec32u8 = in_planes[i..][0..32].*;
        const lsb: Vec32u8 = zz & @as(Vec32u8, @splat(1));
        const diff_u: Vec32u8 = (zz >> @splat(1)) ^ (@as(Vec32u8, @splat(0)) -% lsb);
        const vb: Vec32u8 = base_bytes[i..][0..32].*;
        out_cur_bytes[i..][0..32].* = vb +% diff_u;
    }
    while (i < n) : (i += 1) {
        const zz: u8 = in_planes[i];
        const diff_u: u8 = (zz >> 1) ^ (0 -% (zz & 1));
        out_cur_bytes[i] = base_bytes[i] +% diff_u;
    }
}

// ---------------------------------------------------------------------------
// 2. 3-Way Parallel CRC32C (Castagnoli) with Comptime GF(2) Combine Tables
// ---------------------------------------------------------------------------

const CRC32C_POLY: u32 = 0x82F6_3B78;
const CRC_LANE_BLK: usize = 256;

const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) (c >> 1) ^ CRC32C_POLY else (c >> 1);
        }
        t[i] = c;
    }
    break :blk t;
};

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

var cached_sse42: std.atomic.Value(u32) = std.atomic.Value(u32).init(0xFFFF_FFFF);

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

fn hasX64Sse42() bool {
    if (comptime builtin.cpu.arch != .x86_64) return false;
    const cached = cached_sse42.load(.acquire);
    if (cached != 0xFFFF_FFFF) return cached != 0;

    const leaf0 = cpuid(0, 0);
    var flag: u32 = 0;
    if (leaf0.eax >= 1) {
        const leaf1 = cpuid(1, 0);
        if ((leaf1.ecx & (1 << 20)) != 0) flag = 1;
    }
    cached_sse42.store(flag, .release);
    return flag != 0;
}

pub export fn epfk_v2_crc32c_scalar(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    var crc: u32 = ~seed;
    for (0..len) |i| {
        crc = (crc >> 8) ^ crc32c_table[(crc ^ data[i]) & 0xFF];
    }
    return ~crc;
}

fn crc32cParallelSoftware(seed: u32, data: [*]const u8, len: usize) u32 {
    var crc: u32 = ~seed;
    var i: usize = 0;

    while (len - i >= 3 * CRC_LANE_BLK) : (i += 3 * CRC_LANE_BLK) {
        var c0: u32 = crc;
        var c1: u32 = 0;
        var c2: u32 = 0;
        for (0..CRC_LANE_BLK) |k| {
            c0 = (c0 >> 8) ^ crc32c_table[(c0 ^ data[i + k]) & 0xFF];
            c1 = (c1 >> 8) ^ crc32c_table[(c1 ^ data[i + CRC_LANE_BLK + k]) & 0xFF];
            c2 = (c2 >> 8) ^ crc32c_table[(c2 ^ data[i + 2 * CRC_LANE_BLK + k]) & 0xFF];
        }
        crc = applyShiftTable(&SHIFT_512_TBL, c0) ^ applyShiftTable(&SHIFT_256_TBL, c1) ^ c2;
    }

    while (i < len) : (i += 1) {
        crc = (crc >> 8) ^ crc32c_table[(crc ^ data[i]) & 0xFF];
    }
    return ~crc;
}

fn crc32cParallelSse42(seed: u32, data: [*]const u8, len: usize) u32 {
    if (comptime builtin.cpu.arch != .x86_64) {
        return crc32cParallelSoftware(seed, data, len);
    }

    var crc: u64 = ~@as(u64, seed) & 0xFFFF_FFFF;
    var i: usize = 0;

    while (len - i >= 3 * CRC_LANE_BLK) : (i += 3 * CRC_LANE_BLK) {
        var c0: u64 = crc;
        var c1: u64 = 0;
        var c2: u64 = 0;
        var k: usize = 0;
        while (k < CRC_LANE_BLK) : (k += 8) {
            const w0 = std.mem.readInt(u64, data[i + k ..][0..8], .little);
            const w1 = std.mem.readInt(u64, data[i + CRC_LANE_BLK + k ..][0..8], .little);
            const w2 = std.mem.readInt(u64, data[i + 2 * CRC_LANE_BLK + k ..][0..8], .little);
            asm ("crc32q %[w], %[c]"
                : [c] "+r" (c0),
                : [w] "r" (w0),
            );
            asm ("crc32q %[w], %[c]"
                : [c] "+r" (c1),
                : [w] "r" (w1),
            );
            asm ("crc32q %[w], %[c]"
                : [c] "+r" (c2),
                : [w] "r" (w2),
            );
        }
        const combined: u32 = applyShiftTable(&SHIFT_512_TBL, @truncate(c0)) ^
            applyShiftTable(&SHIFT_256_TBL, @truncate(c1)) ^
            @as(u32, @truncate(c2));
        crc = combined;
    }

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

/// 3-way parallel CRC32C dispatching to SSE4.2 3-pipe `crc32q` when available,
/// falling back to 3-way table-driven software CRC32C otherwise.
pub export fn epfk_v2_crc32c(seed: u32, data: [*]const u8, len: usize) callconv(.c) u32 {
    if (hasX64Sse42()) {
        return crc32cParallelSse42(seed, data, len);
    }
    return crc32cParallelSoftware(seed, data, len);
}

// ---------------------------------------------------------------------------
// 3. O(N) Rolling `ntHash` K-mer Token Hasher
// ---------------------------------------------------------------------------

inline fn mix64(x_in: u64) u64 {
    var z = x_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

inline fn ntHashToken(tok: u32) u64 {
    return mix64(@as(u64, tok) ^ 0xA076_1D64_78BD_642F);
}

/// Computes `n_tokens - k + 1` rolling k-mer 64-bit hashes in strict O(N) time
/// (independent of k) using the `ntHash` cyclic-XOR recurrence.
/// Returns the number of emitted hashes.
pub export fn epfk_v2_nthash_tokens(
    tokens: [*]const u32,
    n_tokens: usize,
    ngram_k: u32,
    out_hashes: [*]u64,
) callconv(.c) usize {
    if (ngram_k == 0 or n_tokens < ngram_k) return 0;
    const k: usize = ngram_k;
    const n_windows = n_tokens - k + 1;
    const k_salt: u64 = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
    const rot_out: u6 = @intCast(k % 64);

    var h_roll: u64 = 0;
    for (0..k) |j| {
        const r: u6 = @intCast((k - 1 - j) % 64);
        h_roll ^= std.math.rotl(u64, ntHashToken(tokens[j]), r);
    }
    out_hashes[0] = mix64(h_roll ^ k_salt);

    for (1..n_windows) |w| {
        const out_tok = std.math.rotl(u64, ntHashToken(tokens[w - 1]), rot_out);
        const in_tok = ntHashToken(tokens[w + k - 1]);
        h_roll = std.math.rotl(u64, h_roll, 1) ^ out_tok ^ in_tok;
        out_hashes[w] = mix64(h_roll ^ k_salt);
    }
    return n_windows;
}

// ---------------------------------------------------------------------------
// 4. SuperMinHash (O(N + m log m) with exact integer-packed threshold early-exit)
// ---------------------------------------------------------------------------

fn superMinHashCore(
    tokens: [*]const u32,
    n_tokens: usize,
    ngram_k: u32,
    m: usize,
    out_sig: [*]u64,
    q: []u64,
    p: []usize,
    b: []u32,
    comptime enable_early_exit: bool,
) void {
    const sentinel: u64 = @as(u64, @intCast(m)) << 32;
    for (0..m) |i| {
        out_sig[i] = sentinel;
        q[i] = 0;
        p[i] = 0;
        b[i] = 0;
    }
    b[m - 1] = @intCast(m);
    var a: usize = m - 1;

    const k: usize = @min(@as(usize, ngram_k), n_tokens);
    const n_windows = n_tokens - k + 1;
    const k_salt: u64 = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
    const rot_out: u6 = @intCast(k % 64);

    var h_roll: u64 = 0;
    for (0..k) |j| {
        const r: u6 = @intCast((k - 1 - j) % 64);
        h_roll ^= std.math.rotl(u64, ntHashToken(tokens[j]), r);
    }

    for (0..n_windows) |w| {
        if (w > 0) {
            const out_tok = std.math.rotl(u64, ntHashToken(tokens[w - 1]), rot_out);
            const in_tok = ntHashToken(tokens[w + k - 1]);
            h_roll = std.math.rotl(u64, h_roll, 1) ^ out_tok ^ in_tok;
        }
        const base_hash = mix64(h_roll ^ k_salt);
        const item_id: u64 = @as(u64, w) + 1;
        var rng_state: u64 = base_hash;

        var j: usize = 0;
        while (if (enable_early_exit) j <= a else j < m) : (j += 1) {
            rng_state = mix64(rng_state +% 0x9E37_79B9_7F4A_7C15);
            const r_bits = rng_state;
            rng_state = mix64(rng_state +% 0x9E37_79B9_7F4A_7C15);
            const k_bits = rng_state;

            const span: u64 = @intCast(m - j);
            const offset: usize = @intCast((@as(u128, k_bits) * @as(u128, span)) >> 64);
            const k_idx: usize = j + offset;

            if (q[j] != item_id) {
                q[j] = item_id;
                p[j] = j;
            }
            if (q[k_idx] != item_id) {
                q[k_idx] = item_id;
                p[k_idx] = k_idx;
            }
            const tmp = p[j];
            p[j] = p[k_idx];
            p[k_idx] = tmp;

            const slot = p[j];
            const val: u64 = (@as(u64, @intCast(j)) << 32) | @as(u64, @truncate(r_bits >> 32));
            if (val < out_sig[slot]) {
                const j_old: usize = @min(@as(usize, @intCast(out_sig[slot] >> 32)), m - 1);
                out_sig[slot] = val;
                if (j < j_old) {
                    b[j_old] -= 1;
                    b[j] += 1;
                    while (a > 0 and b[a] == 0) : (a -= 1) {}
                }
            }
        }
    }
}

/// Computes an `n_perms`-component SuperMinHash signature in O(N + m log m) expected time
/// over O(N) rolling `ntHash` k-mers. Zero heap allocations for `n_perms <= 512`.
pub export fn epfk_v2_superminhash_tokens(
    tokens: [*]const u32,
    n_tokens: usize,
    ngram_k: u32,
    n_perms: usize,
    out_sig: [*]u64,
) callconv(.c) void {
    if (n_perms == 0) return;
    if (n_tokens == 0 or ngram_k == 0 or n_perms > std.math.maxInt(u32)) {
        for (0..n_perms) |i| out_sig[i] = std.math.maxInt(u64);
        return;
    }

    const STACK_CAP: usize = 512;
    if (n_perms <= STACK_CAP) {
        var q_buf: [STACK_CAP]u64 = undefined;
        var p_buf: [STACK_CAP]usize = undefined;
        var b_buf: [STACK_CAP]u32 = undefined;
        superMinHashCore(
            tokens,
            n_tokens,
            ngram_k,
            n_perms,
            out_sig,
            q_buf[0..n_perms],
            p_buf[0..n_perms],
            b_buf[0..n_perms],
            true,
        );
        return;
    }

    const alloc = std.heap.page_allocator;
    const q_buf = alloc.alloc(u64, n_perms) catch {
        for (0..n_perms) |i| out_sig[i] = std.math.maxInt(u64);
        return;
    };
    defer alloc.free(q_buf);
    const p_buf = alloc.alloc(usize, n_perms) catch {
        for (0..n_perms) |i| out_sig[i] = std.math.maxInt(u64);
        return;
    };
    defer alloc.free(p_buf);
    const b_buf = alloc.alloc(u32, n_perms) catch {
        for (0..n_perms) |i| out_sig[i] = std.math.maxInt(u64);
        return;
    };
    defer alloc.free(b_buf);

    superMinHashCore(tokens, n_tokens, ngram_k, n_perms, out_sig, q_buf, p_buf, b_buf, true);
}

// ---------------------------------------------------------------------------
// 5. O(N log B) Best-Fit Decreasing & Max-Segment-Tree Bin Packers
// ---------------------------------------------------------------------------

const TREAP_NONE: u32 = std.math.maxInt(u32);

const BfdNode = struct {
    left: u32,
    right: u32,
    prio: u64,
};

inline fn bfdNodeKey(rem: [*]const u32, bid: u32) u64 {
    return (@as(u64, rem[bid]) << 32) | @as(u64, bid);
}

fn treapSplit(nodes: []BfdNode, rem: [*]const u32, root: u32, key: u64) struct { l: u32, r: u32 } {
    var l_head: u32 = TREAP_NONE;
    var r_head: u32 = TREAP_NONE;
    var l_tail: *u32 = &l_head;
    var r_tail: *u32 = &r_head;
    var cur: u32 = root;

    while (cur != TREAP_NONE) {
        if (bfdNodeKey(rem, cur) < key) {
            l_tail.* = cur;
            l_tail = &nodes[cur].right;
            cur = nodes[cur].right;
        } else {
            r_tail.* = cur;
            r_tail = &nodes[cur].left;
            cur = nodes[cur].left;
        }
    }
    l_tail.* = TREAP_NONE;
    r_tail.* = TREAP_NONE;
    return .{ .l = l_head, .r = r_head };
}

fn treapMerge(nodes: []BfdNode, a_in: u32, b_in: u32) u32 {
    var head: u32 = TREAP_NONE;
    var tail: *u32 = &head;
    var a = a_in;
    var b = b_in;

    while (a != TREAP_NONE and b != TREAP_NONE) {
        if (nodes[a].prio >= nodes[b].prio) {
            tail.* = a;
            tail = &nodes[a].right;
            a = nodes[a].right;
        } else {
            tail.* = b;
            tail = &nodes[b].left;
            b = nodes[b].left;
        }
    }
    tail.* = if (a != TREAP_NONE) a else b;
    return head;
}

fn treapInsert(nodes: []BfdNode, rem: [*]const u32, root: u32, bid: u32) u32 {
    const key = bfdNodeKey(rem, bid);
    const sp = treapSplit(nodes, rem, root, key);
    nodes[bid].left = TREAP_NONE;
    nodes[bid].right = TREAP_NONE;
    return treapMerge(nodes, treapMerge(nodes, sp.l, bid), sp.r);
}

fn treapErase(nodes: []BfdNode, rem: [*]const u32, root: u32, bid: u32) u32 {
    const target_key = bfdNodeKey(rem, bid);
    var head: u32 = root;
    var link: *u32 = &head;
    var cur: u32 = root;

    while (cur != TREAP_NONE) {
        if (cur == bid) {
            link.* = treapMerge(nodes, nodes[cur].left, nodes[cur].right);
            nodes[cur].left = TREAP_NONE;
            nodes[cur].right = TREAP_NONE;
            break;
        }
        if (target_key < bfdNodeKey(rem, cur)) {
            link = &nodes[cur].left;
            cur = nodes[cur].left;
        } else {
            link = &nodes[cur].right;
            cur = nodes[cur].right;
        }
    }
    return head;
}

fn treapLowerBound(nodes: []const BfdNode, rem: [*]const u32, root: u32, min_rem: u32) u32 {
    const target_key: u64 = @as(u64, min_rem) << 32;
    var cur: u32 = root;
    var best: u32 = TREAP_NONE;

    while (cur != TREAP_NONE) {
        const k = bfdNodeKey(rem, cur);
        if (k >= target_key) {
            best = cur;
            cur = nodes[cur].left;
        } else {
            cur = nodes[cur].right;
        }
    }
    return best;
}

fn packBfdWithTree(
    doc_lens: [*]const u32,
    n_docs: usize,
    seq_len: u32,
    out_bin_ids: [*]u32,
    scratch_rem: [*]u32,
    scratch_idx: [*]const u32,
    nodes: []BfdNode,
) usize {
    var root: u32 = TREAP_NONE;
    var n_bins: usize = 0;

    for (0..n_docs) |k| {
        const doc_idx = scratch_idx[k];
        const len = @min(doc_lens[doc_idx], seq_len);
        const best = treapLowerBound(nodes, scratch_rem, root, len);

        if (best == TREAP_NONE) {
            const bid: u32 = @intCast(n_bins);
            scratch_rem[bid] = seq_len - len;
            out_bin_ids[doc_idx] = bid;
            nodes[bid] = .{
                .left = TREAP_NONE,
                .right = TREAP_NONE,
                .prio = mix64(@as(u64, bid) ^ 0x517C_C1B7_2722_0A95),
            };
            root = treapInsert(nodes, scratch_rem, root, bid);
            n_bins += 1;
        } else {
            root = treapErase(nodes, scratch_rem, root, best);
            scratch_rem[best] -= len;
            out_bin_ids[doc_idx] = best;
            root = treapInsert(nodes, scratch_rem, root, best);
        }
    }
    return n_bins;
}

fn packBfdLinearFallback(
    doc_lens: [*]const u32,
    n_docs: usize,
    seq_len: u32,
    out_bin_ids: [*]u32,
    scratch_rem: [*]u32,
    scratch_idx: [*]const u32,
) usize {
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

/// O(N log B) Best-Fit Decreasing bin packer with bit-exact parity to `epfk_pack_bfd`
/// (finds minimum `rem >= len`, breaking ties by lowest bin ID).
/// Drop-in C-ABI compatible with `epfk_pack_bfd`; zero heap allocations for `n_docs <= 2048`.
pub export fn epfk_pack_bfd_segtree(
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

    const STACK_DOCS: usize = 2048;
    if (n_docs <= STACK_DOCS) {
        var stack_nodes: [STACK_DOCS]BfdNode = undefined;
        return packBfdWithTree(doc_lens, n_docs, seq_len, out_bin_ids, scratch_rem, scratch_idx, stack_nodes[0..n_docs]);
    }

    const heap_nodes = std.heap.page_allocator.alloc(BfdNode, n_docs) catch {
        return packBfdLinearFallback(doc_lens, n_docs, seq_len, out_bin_ids, scratch_rem, scratch_idx);
    };
    defer std.heap.page_allocator.free(heap_nodes);
    return packBfdWithTree(doc_lens, n_docs, seq_len, out_bin_ids, scratch_rem, scratch_idx, heap_nodes);
}

/// Pure iterative max-segment-tree First-Fit Decreasing packer in O(N log B).
pub export fn epfk_pack_ffd_segtree(
    doc_lens: [*]const u32,
    n_docs: usize,
    seq_len: u32,
    out_bin_ids: [*]u32,
    scratch_rem: [*]u32,
    scratch_idx: [*]u32,
) callconv(.c) usize {
    if (n_docs == 0 or seq_len == 0 or n_docs > std.math.maxInt(u32)) return 0;

    for (0..n_docs) |i| scratch_idx[i] = @intCast(i);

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

    var cap: usize = 1;
    while (cap < n_docs) cap <<= 1;

    const STACK_CAP: usize = 2048;
    var stack_tree: [2 * STACK_CAP]u32 = undefined;
    const heap_tree: ?[]u32 = if (cap <= STACK_CAP) null else std.heap.page_allocator.alloc(u32, 2 * cap) catch null;
    defer if (heap_tree) |ht| std.heap.page_allocator.free(ht);

    const tree: []u32 = if (cap <= STACK_CAP)
        stack_tree[0 .. 2 * cap]
    else if (heap_tree) |ht|
        ht
    else
        return packBfdLinearFallback(doc_lens, n_docs, seq_len, out_bin_ids, scratch_rem, scratch_idx);

    @memset(tree, 0);

    var n_bins: usize = 0;
    for (0..n_docs) |k| {
        const doc_idx = scratch_idx[k];
        const len = @min(doc_lens[doc_idx], seq_len);

        var target_bin: usize = n_bins;
        if (n_bins > 0 and tree[1] >= len and len > 0) {
            var node: usize = 1;
            while (node < cap) {
                const left = node << 1;
                if (tree[left] >= len) {
                    node = left;
                } else {
                    node = left | 1;
                }
            }
            const leaf_idx = node - cap;
            if (leaf_idx < n_bins and scratch_rem[leaf_idx] >= len) {
                target_bin = leaf_idx;
            }
        } else if (len == 0 and n_bins > 0) {
            target_bin = 0;
        }

        if (target_bin == n_bins) {
            scratch_rem[n_bins] = seq_len - len;
            out_bin_ids[doc_idx] = @intCast(n_bins);
            n_bins += 1;
        } else {
            scratch_rem[target_bin] -= len;
            out_bin_ids[doc_idx] = @intCast(target_bin);
        }

        var pos = cap + target_bin;
        tree[pos] = scratch_rem[target_bin];
        pos >>= 1;
        while (pos >= 1) : (pos >>= 1) {
            const left_v = tree[pos << 1];
            const right_v = tree[(pos << 1) | 1];
            tree[pos] = if (left_v >= right_v) left_v else right_v;
        }
    }
    return n_bins;
}

// ---------------------------------------------------------------------------
// 6. Batched 4-Round Cycle-Walking Philox PRP (`epfk_philox_permute_batch`)
// ---------------------------------------------------------------------------

const PHILOX_M0: u64 = 0xD2B7_4407_B1CE_6E93;
const PHILOX_W0: u64 = 0x9E37_79B9_7F4A_7C15;

inline fn philoxKey(seed: u64, epoch: u64, domain_n: u64) u64 {
    return mix64(seed ^ (epoch *% PHILOX_W0) ^ (domain_n *% 0xBF58_476D_1CE4_E5B9));
}

inline fn philoxFeistel4Forward(x_in: u64, key0: u64, half_bits: u6, half_mask: u64) u64 {
    var l: u64 = x_in & half_mask;
    var r: u64 = x_in >> half_bits;
    var k: u64 = key0;
    inline for (0..4) |_| {
        const prod: u128 = @as(u128, r ^ k) * @as(u128, PHILOX_M0);
        const hi: u64 = @truncate(prod >> 64);
        const lo: u64 = @truncate(prod);
        const f: u64 = (hi ^ lo ^ (lo >> 17)) & half_mask;
        const next_l = r;
        const next_r = l ^ f;
        l = next_l;
        r = next_r;
        k +%= PHILOX_W0;
    }
    return (r << half_bits) | l;
}

inline fn philoxFeistel4Inverse(x_in: u64, key0: u64, half_bits: u6, half_mask: u64) u64 {
    var l: u64 = x_in & half_mask;
    var r: u64 = x_in >> half_bits;
    var k: u64 = key0 +% (3 *% PHILOX_W0);
    inline for (0..4) |_| {
        const prod: u128 = @as(u128, l ^ k) * @as(u128, PHILOX_M0);
        const hi: u64 = @truncate(prod >> 64);
        const lo: u64 = @truncate(prod);
        const f: u64 = (hi ^ lo ^ (lo >> 17)) & half_mask;
        const prev_r = l;
        const prev_l = r ^ f;
        l = prev_l;
        r = prev_r;
        k -%= PHILOX_W0;
    }
    return (r << half_bits) | l;
}

inline fn philoxPermuteOne(idx_in: u64, domain_n: u64, key0: u64, half_bits: u6, half_mask: u64) u64 {
    var x: u64 = if (idx_in < domain_n) idx_in else idx_in % domain_n;
    while (true) {
        x = philoxFeistel4Forward(x, key0, half_bits, half_mask);
        if (x < domain_n) return x;
    }
}

inline fn philoxUnpermuteOne(idx_in: u64, domain_n: u64, key0: u64, half_bits: u6, half_mask: u64) u64 {
    var x: u64 = if (idx_in < domain_n) idx_in else idx_in % domain_n;
    while (true) {
        x = philoxFeistel4Inverse(x, key0, half_bits, half_mask);
        if (x < domain_n) return x;
    }
}

/// Batched 4-round cycle-walking Philox Feistel PRP over `[0 .. domain_n)`.
/// 4-way unrolled for multiplier pipeline saturation; exact bijection for all `domain_n >= 1`.
pub export fn epfk_philox_permute_batch(
    indices: [*]const u64,
    count: usize,
    domain_n: u64,
    seed: u64,
    epoch: u64,
    out_permuted: [*]u64,
) callconv(.c) void {
    if (count == 0 or domain_n == 0) return;
    if (domain_n == 1) {
        for (0..count) |i| out_permuted[i] = 0;
        return;
    }

    const raw_bits: u7 = 64 - @as(u7, @clz(domain_n - 1));
    const half_bits: u6 = @intCast((raw_bits + 1) / 2);
    const half_mask: u64 = if (half_bits == 32)
        0xFFFF_FFFF
    else
        (@as(u64, 1) << half_bits) - 1;
    const key0 = philoxKey(seed, epoch, domain_n);

    var i: usize = 0;
    while (count - i >= 4) : (i += 4) {
        var x0 = if (indices[i] < domain_n) indices[i] else indices[i] % domain_n;
        var x1 = if (indices[i + 1] < domain_n) indices[i + 1] else indices[i + 1] % domain_n;
        var x2 = if (indices[i + 2] < domain_n) indices[i + 2] else indices[i + 2] % domain_n;
        var x3 = if (indices[i + 3] < domain_n) indices[i + 3] else indices[i + 3] % domain_n;

        x0 = philoxFeistel4Forward(x0, key0, half_bits, half_mask);
        x1 = philoxFeistel4Forward(x1, key0, half_bits, half_mask);
        x2 = philoxFeistel4Forward(x2, key0, half_bits, half_mask);
        x3 = philoxFeistel4Forward(x3, key0, half_bits, half_mask);

        while (x0 >= domain_n) x0 = philoxFeistel4Forward(x0, key0, half_bits, half_mask);
        while (x1 >= domain_n) x1 = philoxFeistel4Forward(x1, key0, half_bits, half_mask);
        while (x2 >= domain_n) x2 = philoxFeistel4Forward(x2, key0, half_bits, half_mask);
        while (x3 >= domain_n) x3 = philoxFeistel4Forward(x3, key0, half_bits, half_mask);

        out_permuted[i] = x0;
        out_permuted[i + 1] = x1;
        out_permuted[i + 2] = x2;
        out_permuted[i + 3] = x3;
    }

    while (i < count) : (i += 1) {
        out_permuted[i] = philoxPermuteOne(indices[i], domain_n, key0, half_bits, half_mask);
    }
}

/// Exact inverse of `epfk_philox_permute_batch` for deterministic lineage/forensics replay.
pub export fn epfk_philox_unpermute_batch(
    permuted: [*]const u64,
    count: usize,
    domain_n: u64,
    seed: u64,
    epoch: u64,
    out_indices: [*]u64,
) callconv(.c) void {
    if (count == 0 or domain_n == 0) return;
    if (domain_n == 1) {
        for (0..count) |i| out_indices[i] = 0;
        return;
    }

    const raw_bits: u7 = 64 - @as(u7, @clz(domain_n - 1));
    const half_bits: u6 = @intCast((raw_bits + 1) / 2);
    const half_mask: u64 = if (half_bits == 32)
        0xFFFF_FFFF
    else
        (@as(u64, 1) << half_bits) - 1;
    const key0 = philoxKey(seed, epoch, domain_n);

    for (0..count) |i| {
        out_indices[i] = philoxUnpermuteOne(permuted[i], domain_n, key0, half_bits, half_mask);
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Differential Unit Tests (Edge Lengths + IEEE-754 Corners)
// ---------------------------------------------------------------------------

const EDGE_LENS = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 1025 };

fn refDeltaEncodeFloat16(cur: []const u8, base: []const u8, out_planes: []u8, n: usize) void {
    for (0..n) |i| {
        const c = std.mem.readInt(u16, cur[2 * i ..][0..2], .little);
        const b = std.mem.readInt(u16, base[2 * i ..][0..2], .little);
        const diff_u: u16 = float16ToOrderedScalar(c) -% float16ToOrderedScalar(b);
        const diff_i: i16 = @bitCast(diff_u);
        const zz: u16 = (diff_u << 1) ^ @as(u16, @bitCast(diff_i >> 15));
        out_planes[i] = @truncate(zz >> 8);
        out_planes[n + i] = @truncate(zz);
    }
}

fn refDeltaEncodeFp32(cur: []const u8, base: []const u8, out_planes: []u8, n: usize) void {
    for (0..n) |i| {
        const c = std.mem.readInt(u32, cur[4 * i ..][0..4], .little);
        const b = std.mem.readInt(u32, base[4 * i ..][0..4], .little);
        const diff_u: u32 = fp32ToOrderedScalar(c) -% fp32ToOrderedScalar(b);
        const diff_i: i32 = @bitCast(diff_u);
        const zz: u32 = (diff_u << 1) ^ @as(u32, @bitCast(diff_i >> 31));
        out_planes[i] = @truncate(zz >> 24);
        out_planes[n + i] = @truncate(zz >> 16);
        out_planes[2 * n + i] = @truncate(zz >> 8);
        out_planes[3 * n + i] = @truncate(zz);
    }
}

fn refDeltaEncodeFp8(cur: []const u8, base: []const u8, out_planes: []u8, n: usize) void {
    for (0..n) |i| {
        const diff_u: u8 = fp8ToOrderedScalar(cur[i]) -% fp8ToOrderedScalar(base[i]);
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

fn refDeltaEncodeInt8(cur: []const u8, base: []const u8, out_planes: []u8, n: usize) void {
    for (0..n) |i| {
        const diff_u: u8 = cur[i] -% base[i];
        const diff_i: i8 = @bitCast(diff_u);
        out_planes[i] = (diff_u << 1) ^ @as(u8, @bitCast(diff_i >> 7));
    }
}

test "v2 tiled BF16/FP16 raw-byte delta codecs match scalar across edge lengths, unaligned offsets, and IEEE-754 corners" {
    // IEEE-754 BF16 + FP16 corners: +0.0, -0.0, min/max subnormals, +/-1.0 crossings, +/-Inf, qNaN/sNaN/-NaN
    const corners = [_]u16{
        0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080,
        0x03FF, 0x83FF, 0x0400, 0x8400, 0x3C00, 0xBC00, 0x3F7F, 0x3F80,
        0xBF7F, 0xBF80, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01,
        0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7FFF, 0xFFFF,
    };

    // Include 1-byte leading pad to force unaligned raw byte pointers
    const max_n: usize = 5003; // exceeds TILE_16=4096 to exercise multi-tile boundary
    var base_storage: [2 * max_n + 1]u8 = undefined;
    var cur_storage: [2 * max_n + 1]u8 = undefined;
    var out_storage: [2 * max_n + 1]u8 = undefined;
    var planes_ref: [2 * max_n]u8 = undefined;
    var planes_v2: [2 * max_n]u8 = undefined;

    const base_bytes: []u8 = base_storage[1..];
    const cur_bytes: []u8 = cur_storage[1..];
    const out_bytes: []u8 = out_storage[1..];

    for (0..max_n) |i| {
        const b_val: u16 = if (i < corners.len) corners[i] else @truncate((i *% 2654435761) >> 16);
        const c_val: u16 = if (i < corners.len) corners[(i + 9) % corners.len] else b_val +% @as(u16, @truncate((i % 11) -% 5));
        std.mem.writeInt(u16, base_bytes[2 * i ..][0..2], b_val, .little);
        std.mem.writeInt(u16, cur_bytes[2 * i ..][0..2], c_val, .little);
    }

    const test_lens = EDGE_LENS ++ [_]usize{ 4095, 4096, 4097, max_n };
    for (test_lens) |n| {
        refDeltaEncodeFloat16(cur_bytes, base_bytes, &planes_ref, n);
        epfk_v2_delta_encode_bf16(cur_bytes.ptr, base_bytes.ptr, &planes_v2, n);
        try std.testing.expectEqualSlices(u8, planes_ref[0 .. 2 * n], planes_v2[0 .. 2 * n]);

        epfk_v2_delta_decode_bf16(&planes_v2, base_bytes.ptr, out_bytes.ptr, n);
        try std.testing.expectEqualSlices(u8, cur_bytes[0 .. 2 * n], out_bytes[0 .. 2 * n]);

        epfk_v2_delta_encode_fp16(cur_bytes.ptr, base_bytes.ptr, &planes_v2, n);
        try std.testing.expectEqualSlices(u8, planes_ref[0 .. 2 * n], planes_v2[0 .. 2 * n]);
        epfk_v2_delta_decode_fp16(&planes_v2, base_bytes.ptr, out_bytes.ptr, n);
        try std.testing.expectEqualSlices(u8, cur_bytes[0 .. 2 * n], out_bytes[0 .. 2 * n]);
    }
}

test "v2 tiled FP32 raw-byte delta codec matches scalar across edge lengths, multi-tile, and IEEE-754 corners" {
    const corners = [_]u32{
        0x0000_0000, 0x8000_0000, // +0.0, -0.0
        0x0000_0001, 0x8000_0001, // min subnormals
        0x007F_FFFF, 0x807F_FFFF, // max subnormals
        0x0080_0000, 0x8080_0000, // min normals
        0x3F7F_FFFF, 0x3F80_0000, // 1.0 crossing
        0xBF7F_FFFF, 0xBF80_0000, // -1.0 crossing
        0x7F7F_FFFF, 0xFF7F_FFFF, // max normals
        0x7F80_0000, 0xFF80_0000, // +Inf, -Inf
        0x7F80_0001, 0xFF80_0001, // sNaN, -sNaN
        0x7FC0_1234, 0xFFC0_ABCD, // qNaN payloads
        0x7FFF_FFFF, 0xFFFF_FFFF, // max NaN payloads
    };

    const max_n: usize = 2601; // exceeds TILE_32=2048
    var base_storage: [4 * max_n + 3]u8 = undefined;
    var cur_storage: [4 * max_n + 3]u8 = undefined;
    var out_storage: [4 * max_n + 3]u8 = undefined;
    var planes_ref: [4 * max_n]u8 = undefined;
    var planes_v2: [4 * max_n]u8 = undefined;

    const base_bytes: []u8 = base_storage[3..]; // deliberately unaligned mod 4
    const cur_bytes: []u8 = cur_storage[3..];
    const out_bytes: []u8 = out_storage[3..];

    for (0..max_n) |i| {
        const b_val: u32 = if (i < corners.len)
            corners[i]
        else
            @bitCast(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 1300)) * 0.0137);
        const c_val: u32 = if (i < corners.len)
            corners[(i + 7) % corners.len]
        else
            @bitCast(@as(f32, @bitCast(b_val)) + 1e-4);
        std.mem.writeInt(u32, base_bytes[4 * i ..][0..4], b_val, .little);
        std.mem.writeInt(u32, cur_bytes[4 * i ..][0..4], c_val, .little);
    }

    const test_lens = EDGE_LENS ++ [_]usize{ 2047, 2048, 2049, max_n };
    for (test_lens) |n| {
        refDeltaEncodeFp32(cur_bytes, base_bytes, &planes_ref, n);
        epfk_v2_delta_encode_fp32(cur_bytes.ptr, base_bytes.ptr, &planes_v2, n);
        try std.testing.expectEqualSlices(u8, planes_ref[0 .. 4 * n], planes_v2[0 .. 4 * n]);

        epfk_v2_delta_decode_fp32(&planes_v2, base_bytes.ptr, out_bytes.ptr, n);
        try std.testing.expectEqualSlices(u8, cur_bytes[0 .. 4 * n], out_bytes[0 .. 4 * n]);
    }
}

test "v2 FP8 and INT8 raw-byte delta codecs match scalar across edge lengths and all 256 bit patterns" {
    var base: [1025]u8 = undefined;
    var cur: [1025]u8 = undefined;
    var planes_ref: [1025]u8 = undefined;
    var planes_v2: [1025]u8 = undefined;
    var decoded: [1025]u8 = undefined;

    // Cover +0.0 (0x00), -0.0 (0x80), subnormals (0x01, 0x81), Inf/NaN (0x7E, 0x7F, 0xFE, 0xFF) and all 256 values
    for (0..1025) |i| {
        base[i] = @truncate(i);
        cur[i] = @truncate(i *% 13 +% 0x7F);
    }

    for (EDGE_LENS) |n| {
        refDeltaEncodeFp8(&cur, &base, &planes_ref, n);
        epfk_v2_delta_encode_fp8(&cur, &base, &planes_v2, n);
        try std.testing.expectEqualSlices(u8, planes_ref[0..n], planes_v2[0..n]);
        epfk_v2_delta_decode_fp8(&planes_v2, &base, &decoded, n);
        try std.testing.expectEqualSlices(u8, cur[0..n], decoded[0..n]);

        refDeltaEncodeInt8(&cur, &base, &planes_ref, n);
        epfk_v2_delta_encode_int8(&cur, &base, &planes_v2, n);
        try std.testing.expectEqualSlices(u8, planes_ref[0..n], planes_v2[0..n]);
        epfk_v2_delta_decode_int8(&planes_v2, &base, &decoded, n);
        try std.testing.expectEqualSlices(u8, cur[0..n], decoded[0..n]);
    }
}

test "v2 3-way parallel CRC32C matches RFC 3720 and scalar oracle across all edge and multi-block lengths" {
    const msg: []const u8 = "123456789";
    try std.testing.expectEqual(@as(u32, 0xE306_9283), epfk_v2_crc32c_scalar(0, msg.ptr, msg.len));
    try std.testing.expectEqual(@as(u32, 0xE306_9283), epfk_v2_crc32c(0, msg.ptr, msg.len));
    try std.testing.expectEqual(@as(u32, 0xE306_9283), crc32cParallelSoftware(0, msg.ptr, msg.len));

    var buf: [4099]u8 = undefined;
    for (0..buf.len) |i| buf[i] = @truncate(i *% 73 +% 19);

    const crc_lens = EDGE_LENS ++ [_]usize{ 255, 256, 257, 767, 768, 769, 1536, 3071, 3072, 3073, 4099 };
    for (crc_lens) |len| {
        const ref = epfk_v2_crc32c_scalar(0xDEAD_BEEF, &buf, len);
        try std.testing.expectEqual(ref, epfk_v2_crc32c(0xDEAD_BEEF, &buf, len));
        try std.testing.expectEqual(ref, crc32cParallelSoftware(0xDEAD_BEEF, &buf, len));
    }
}

test "v2 O(N) rolling ntHash matches O(N*k) direct reference across edge lengths and k=1,5,13,64,65" {
    var tokens: [1025]u32 = undefined;
    for (0..tokens.len) |i| tokens[i] = @truncate((i *% 2654435761) ^ 0x55AA_33CC);

    var out_fast: [1025]u64 = undefined;
    const ks = [_]u32{ 1, 5, 13, 64, 65 };

    for (ks) |k| {
        for (EDGE_LENS) |n| {
            const emitted = epfk_v2_nthash_tokens(&tokens, n, k, &out_fast);
            const expected_count: usize = if (n < k) 0 else n - k + 1;
            try std.testing.expectEqual(expected_count, emitted);

            const k_salt: u64 = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
            for (0..emitted) |w| {
                var h_ref: u64 = 0;
                for (0..k) |j| {
                    const r: u6 = @intCast((k - 1 - j) % 64);
                    h_ref ^= std.math.rotl(u64, ntHashToken(tokens[w + j]), r);
                }
                try std.testing.expectEqual(mix64(h_ref ^ k_salt), out_fast[w]);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), epfk_v2_nthash_tokens(&tokens, 32, 0, &out_fast));
}

test "v2 SuperMinHash early-exit matches full reference bit-for-bit and estimates Jaccard similarity" {
    const m: usize = 256;
    var doc_a: [1025]u32 = undefined;
    var doc_b: [1025]u32 = undefined;
    var doc_c: [1025]u32 = undefined;
    for (0..1025) |i| {
        doc_a[i] = @intCast(i + 100);
        // 50% prefix overlap with doc_a
        doc_b[i] = if (i < 512) doc_a[i] else @intCast(i + 100_000);
        // Completely disjoint
        doc_c[i] = @intCast(i + 500_000);
    }

    var sig_fast: [m]u64 = undefined;
    var sig_ref: [m]u64 = undefined;
    var q_buf: [m]u64 = undefined;
    var p_buf: [m]usize = undefined;
    var b_buf: [m]u32 = undefined;

    for (EDGE_LENS) |n| {
        if (n == 0) {
            epfk_v2_superminhash_tokens(&doc_a, 0, 5, m, &sig_fast);
            try std.testing.expectEqual(std.math.maxInt(u64), sig_fast[0]);
            continue;
        }
        epfk_v2_superminhash_tokens(&doc_a, n, 5, m, &sig_fast);
        superMinHashCore(&doc_a, n, 5, m, &sig_ref, &q_buf, &p_buf, &b_buf, false);
        try std.testing.expectEqualSlices(u64, &sig_ref, &sig_fast);
    }

    var sig_a: [m]u64 = undefined;
    var sig_b: [m]u64 = undefined;
    var sig_c: [m]u64 = undefined;
    epfk_v2_superminhash_tokens(&doc_a, 1025, 5, m, &sig_a);
    epfk_v2_superminhash_tokens(&doc_b, 1025, 5, m, &sig_b);
    epfk_v2_superminhash_tokens(&doc_c, 1025, 5, m, &sig_c);

    var match_ab: usize = 0;
    var match_ac: usize = 0;
    for (0..m) |i| {
        if (sig_a[i] == sig_b[i]) match_ab += 1;
        if (sig_a[i] == sig_c[i]) match_ac += 1;
    }
    // True Jaccard(A, B) for ~508 shared 5-grams out of ~1534 union is ~0.331
    try std.testing.expect(match_ab >= 50 and match_ab <= 130);
    try std.testing.expect(match_ac <= 10);
}

test "v2 O(N log B) epfk_pack_bfd_segtree matches scalar reference bit-for-bit across edge lengths and u32::MAX" {
    const seq_len: u32 = 2048;
    var lens: [1025]u32 = undefined;
    var bins_fast: [1025]u32 = undefined;
    var bins_ref: [1025]u32 = undefined;
    var bins_ffd: [1025]u32 = undefined;
    var rem_fast: [1025]u32 = undefined;
    var rem_ref: [1025]u32 = undefined;
    var idx_fast: [1025]u32 = undefined;
    var idx_ref: [1025]u32 = undefined;

    for (0..1025) |i| {
        lens[i] = if (i % 41 == 0) 0 else @intCast(32 + ((i * 251 + 17) % 1500));
    }

    for (EDGE_LENS) |n| {
        const nb_fast = epfk_pack_bfd_segtree(&lens, n, seq_len, &bins_fast, &rem_fast, &idx_fast);
        // Compute linear reference using identical sort order
        for (0..n) |i| idx_ref[i] = idx_fast[i];
        const nb_ref: usize = if (n == 0) 0 else packBfdLinearFallback(&lens, n, seq_len, &bins_ref, &rem_ref, &idx_ref);

        try std.testing.expectEqual(nb_ref, nb_fast);
        try std.testing.expectEqualSlices(u32, bins_ref[0..n], bins_fast[0..n]);

        // Also verify FFD max-segment-tree has zero bin overflow
        const nb_ffd = epfk_pack_ffd_segtree(&lens, n, seq_len, &bins_ffd, &rem_fast, &idx_fast);
        var ffd_sums: [1025]u32 = @splat(0);
        for (0..n) |i| {
            try std.testing.expect(bins_ffd[i] < nb_ffd);
            ffd_sums[bins_ffd[i]] += @min(lens[i], seq_len);
        }
        for (0..nb_ffd) |b| try std.testing.expect(ffd_sums[b] <= seq_len);
    }

    // u32::MAX seq_len with zero-length docs + overflow guard
    const zeros = [_]u32{ 0, 0, 0 };
    var z_bins: [3]u32 = undefined;
    var z_rem: [3]u32 = undefined;
    var z_idx: [3]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 1), epfk_pack_bfd_segtree(&zeros, 3, std.math.maxInt(u32), &z_bins, &z_rem, &z_idx));
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 0, 0 }, &z_bins);
    const huge: usize = @as(usize, std.math.maxInt(u32)) + 1;
    try std.testing.expectEqual(@as(usize, 0), epfk_pack_bfd_segtree(&zeros, huge, 1024, &z_bins, &z_rem, &z_idx));
}

test "v2 batched 4-round Philox PRP is an exact bijection with exact inverse across edge domain sizes" {
    var indices: [1025]u64 = undefined;
    var perm: [1025]u64 = undefined;
    var perm_ep2: [1025]u64 = undefined;
    var unperm: [1025]u64 = undefined;
    var seen: [1025]bool = undefined;

    for (0..1025) |i| indices[i] = @intCast(i);

    for (EDGE_LENS) |n| {
        if (n == 0) {
            epfk_philox_permute_batch(&indices, 0, 0, 0xCAFE_BABE, 0, &perm);
            continue;
        }
        epfk_philox_permute_batch(&indices, n, @intCast(n), 0xCAFE_BABE, 1, &perm);
        epfk_philox_unpermute_batch(&perm, n, @intCast(n), 0xCAFE_BABE, 1, &unperm);
        try std.testing.expectEqualSlices(u64, indices[0..n], unperm[0..n]);

        // Verify exact bijection over [0..n)
        @memset(seen[0..n], false);
        for (0..n) |i| {
            const p = perm[i];
            try std.testing.expect(p < n);
            try std.testing.expect(!seen[@intCast(p)]);
            seen[@intCast(p)] = true;
        }

        // Verify scalar vs 4-way unrolled batch parity
        if (n >= 2) {
            const domain_n: u64 = @intCast(n);
            const raw_bits: u7 = 64 - @as(u7, @clz(domain_n - 1));
            const half_bits: u6 = @intCast((raw_bits + 1) / 2);
            const half_mask: u64 = if (half_bits == 32) 0xFFFF_FFFF else (@as(u64, 1) << half_bits) - 1;
            const key0 = philoxKey(0xCAFE_BABE, 1, domain_n);
            for (0..n) |i| {
                try std.testing.expectEqual(philoxPermuteOne(indices[i], domain_n, key0, half_bits, half_mask), perm[i]);
            }
        }

        // Different epoch changes permutation for nontrivial domains
        if (n >= 16) {
            epfk_philox_permute_batch(&indices, n, @intCast(n), 0xCAFE_BABE, 2, &perm_ep2);
            var diffs: usize = 0;
            for (0..n) |i| {
                if (perm[i] != perm_ep2[i]) diffs += 1;
            }
            try std.testing.expect(diffs > 0);
        }
    }
}
