// EpochFork v2 — Multi-SM CUDA Kernels (sm_75, sm_80, sm_89, sm_90, sm_100, sm_120 + PTX)
//
// Compiled via `nvcc --fatbin` and loaded dynamically through `cuModuleLoadDataEx` +
// `cuLaunchKernel` (zero local CUDA SDK required on Windows/Linux runtime hosts).
//
// Kernel catalog (all `extern "C"` C ABI entry points):
//   1. `epfk_v2_unpack_u16_vec4_to_i64`  - Vectorized uint4 (8x u16 -> 8x i64) unpack + scalar tail
//   2. `epfk_v2_unpack_u20_to_i64`       - Bit-packed 20-bit token stream (<= 1M vocab) -> i64
//   3. `epfk_v2_unpack_u32_to_i64`       - Vectorized uint4 (4x u32 -> 4x i64) unpack + scalar tail
//   4. `epfk_v2_build_varlen_sft_cp`     - Shared-memory cu_seqlens varlen pos/doc + SFT loss mask
//                                          bitmap + Context Parallelism zig-zag Ring-Attention slice
//   5. `epfk_v2_delta_encode_fp16_gpu`   - Ordered-float FP16 ZigZag delta + 2-byte-plane split
//   6. `epfk_v2_delta_decode_fp16_gpu`   - Inverse FP16 delta reconstruction (bit-exact)
//   7. `epfk_v2_delta_encode_fp32_gpu`   - Ordered-float FP32 ZigZag delta + 4-byte-plane split
//   8. `epfk_v2_delta_decode_fp32_gpu`   - Inverse FP32 delta reconstruction (bit-exact)
//   9. `epfk_v2_delta_encode_fp8_gpu`    - FP8 (E4M3/E5M2) ordered delta + warp ballot zero-skip
//  10. `epfk_v2_delta_decode_fp8_gpu`    - Inverse FP8 delta reconstruction (bit-exact)

#include <stdint.h>

#define EPFK_V2_SMEM_CU_SEQLENS_CAP 1024u

// ---------------------------------------------------------------------------
// Device helpers: IEEE-754 ordered-float bijections (UB-free unsigned ops)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t epfk_v2_ordered_u16(uint16_t x) {
    return (uint16_t)(x ^ ((x & 0x8000u) ? 0xFFFFu : 0x8000u));
}

__device__ __forceinline__ uint16_t epfk_v2_unorder_u16(uint16_t o) {
    return (uint16_t)(o ^ ((o & 0x8000u) ? 0x8000u : 0xFFFFu));
}

__device__ __forceinline__ uint32_t epfk_v2_ordered_u32(uint32_t x) {
    return x ^ ((x & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ uint32_t epfk_v2_unorder_u32(uint32_t o) {
    return o ^ ((o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
}

__device__ __forceinline__ uint8_t epfk_v2_ordered_u8(uint8_t x) {
    return (uint8_t)(x ^ ((x & 0x80u) ? 0xFFu : 0x80u));
}

__device__ __forceinline__ uint8_t epfk_v2_unorder_u8(uint8_t o) {
    return (uint8_t)(o ^ ((o & 0x80u) ? 0x80u : 0xFFu));
}

__device__ __forceinline__ uint32_t epfk_v2_bsearch_cu_seqlens(
    const int32_t* cu_seqlens,
    uint32_t n_docs,
    int64_t idx64
) {
    uint32_t lo = 0u;
    uint32_t hi = n_docs;
    while (lo + 1u < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if ((int64_t)cu_seqlens[mid] <= idx64) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

extern "C" {

// ---------------------------------------------------------------------------
// 1. Vectorized uint16 -> int64 token unpack (8x u16 per uint4 -> 8x i64)
// ---------------------------------------------------------------------------

/// Coalesced GPU-side `uint16_t -> int64_t` token unpack using 128-bit `uint4` loads
/// (8 x uint16_t per load) and four 128-bit `longlong2` stores (8 x int64_t), with a
/// 64-bit grid-stride loop and automatic scalar tail / unaligned fallback.
__global__ void epfk_v2_unpack_u16_vec4_to_i64(
    const uint16_t* __restrict__ src,
    int64_t* __restrict__ dst,
    uint64_t n
) {
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    bool aligned16 = ((((uintptr_t)src) & 15u) == 0u) && ((((uintptr_t)dst) & 15u) == 0u);
    if (aligned16) {
        uint64_t n_vec = n >> 3; // groups of 8 x uint16_t (16 bytes)
        const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
        longlong2* __restrict__ dst_v = reinterpret_cast<longlong2*>(dst);

        for (uint64_t v = tid; v < n_vec; v += stride) {
            uint4 packed = src_v[v];
            uint64_t out_base = v << 2; // 4 x longlong2 = 8 x int64_t
            dst_v[out_base + 0ULL] = make_longlong2(
                (long long)(packed.x & 0xFFFFu),
                (long long)(packed.x >> 16)
            );
            dst_v[out_base + 1ULL] = make_longlong2(
                (long long)(packed.y & 0xFFFFu),
                (long long)(packed.y >> 16)
            );
            dst_v[out_base + 2ULL] = make_longlong2(
                (long long)(packed.z & 0xFFFFu),
                (long long)(packed.z >> 16)
            );
            dst_v[out_base + 3ULL] = make_longlong2(
                (long long)(packed.w & 0xFFFFu),
                (long long)(packed.w >> 16)
            );
        }

        uint64_t tail_start = n_vec << 3;
        for (uint64_t i = tail_start + tid; i < n; i += stride) {
            dst[i] = (int64_t)src[i];
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            dst[i] = (int64_t)src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Bit-packed 20-bit token stream -> int64 unpack (up to 1,048,576 vocab)
// ---------------------------------------------------------------------------

/// Unpacks a tightly bit-packed little-endian 20-bit token stream into `int64_t`.
///
/// Encoding layout (2 tokens = 40 bits = 5 bytes):
///   - Even token `2p`:   `b[0] | (b[1] << 8) | ((b[2] & 0x0F) << 16)`
///   - Odd  token `2p+1`: `(b[2] >> 4) | (b[3] << 4) | (b[4] << 12)`
///
/// Required minimum `src` byte length is `(n * 5 + 1) / 2` bytes; no out-of-bounds
/// trailing byte reads are ever issued even for odd `n`.
__global__ void epfk_v2_unpack_u20_to_i64(
    const uint8_t* __restrict__ src,
    int64_t* __restrict__ dst,
    uint64_t n
) {
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t n_pairs = n >> 1;
    bool dst_aligned16 = ((((uintptr_t)dst) & 15u) == 0u);

    for (uint64_t p = tid; p < n_pairs; p += stride) {
        uint64_t base = p * 5ULL;
        uint32_t b0 = (uint32_t)src[base + 0ULL];
        uint32_t b1 = (uint32_t)src[base + 1ULL];
        uint32_t b2 = (uint32_t)src[base + 2ULL];
        uint32_t b3 = (uint32_t)src[base + 3ULL];
        uint32_t b4 = (uint32_t)src[base + 4ULL];

        uint32_t t0 = b0 | (b1 << 8) | ((b2 & 0x0Fu) << 16);
        uint32_t t1 = (b2 >> 4) | (b3 << 4) | (b4 << 12);

        if (dst_aligned16) {
            reinterpret_cast<longlong2*>(dst)[p] = make_longlong2((long long)t0, (long long)t1);
        } else {
            uint64_t out_idx = p << 1;
            dst[out_idx] = (int64_t)t0;
            dst[out_idx + 1ULL] = (int64_t)t1;
        }
    }

    if ((n & 1ULL) != 0ULL && tid == 0ULL) {
        uint64_t last_idx = n - 1ULL;
        uint64_t base = n_pairs * 5ULL;
        uint32_t b0 = (uint32_t)src[base + 0ULL];
        uint32_t b1 = (uint32_t)src[base + 1ULL];
        uint32_t b2 = (uint32_t)src[base + 2ULL];
        uint32_t t_last = b0 | (b1 << 8) | ((b2 & 0x0Fu) << 16);
        dst[last_idx] = (int64_t)t_last;
    }
}

// ---------------------------------------------------------------------------
// 3. Vectorized uint32 -> int64 token unpack (4x u32 per uint4 -> 4x i64)
// ---------------------------------------------------------------------------

/// Coalesced GPU-side `uint32_t -> int64_t` token unpack using 128-bit `uint4` loads
/// (4 x uint32_t per load) and two 128-bit `longlong2` stores (4 x int64_t), with a
/// 64-bit grid-stride loop and automatic scalar tail / unaligned fallback.
__global__ void epfk_v2_unpack_u32_to_i64(
    const uint32_t* __restrict__ src,
    int64_t* __restrict__ dst,
    uint64_t n
) {
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    bool aligned16 = ((((uintptr_t)src) & 15u) == 0u) && ((((uintptr_t)dst) & 15u) == 0u);
    if (aligned16) {
        uint64_t n_vec = n >> 2; // groups of 4 x uint32_t (16 bytes)
        const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
        longlong2* __restrict__ dst_v = reinterpret_cast<longlong2*>(dst);

        for (uint64_t v = tid; v < n_vec; v += stride) {
            uint4 packed = src_v[v];
            uint64_t out_base = v << 1; // 2 x longlong2 = 4 x int64_t
            dst_v[out_base + 0ULL] = make_longlong2((long long)packed.x, (long long)packed.y);
            dst_v[out_base + 1ULL] = make_longlong2((long long)packed.z, (long long)packed.w);
        }

        uint64_t tail_start = n_vec << 2;
        for (uint64_t i = tail_start + tid; i < n; i += stride) {
            dst[i] = (int64_t)src[i];
        }
    } else {
        for (uint64_t i = tid; i < n; i += stride) {
            dst[i] = (int64_t)src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Varlen Position/Doc + SFT Loss Mask Bitmap + CP Zig-Zag Slicing
// ---------------------------------------------------------------------------

/// Shared-memory accelerated FlashAttention varlen builder with SFT per-token loss-mask
/// bitmap application and Context Parallelism (CP) zig-zag Ring-Attention token slicing.
///
/// - When `cp_size <= 1`: processes all `local_tokens = total_tokens` with identity mapping
///   `global_idx = local_idx`.
/// - When `cp_size > 1`: splits `[0, total_tokens)` into `2 * cp_size` equal chunks of
///   `chunk_len = total_tokens / (2 * cp_size)` tokens and assigns rank `cp_rank` the
///   causal-FLOP-balanced symmetric pair:
///     * First  half `[0, chunk_len)`          -> chunk `cp_rank`
///     * Second half `[chunk_len, 2*chunk_len)` -> chunk `(2 * cp_size - 1 - cp_rank)`
/// - `cu_seqlens[0..n_docs+1]` is cooperatively cached in shared memory when
///   `n_docs + 1 <= 1024`, transparently falling back to global memory for larger batches.
/// - `loss_mask_bitmap` (optional, may be `nullptr`): bit `(global_idx & 7)` of
///   `loss_mask_bitmap[global_idx >> 3]`. If `nullptr`, all in-doc tokens get mask `1`.
/// - `in_tokens` / `out_cp_tokens` / `out_cp_labels` are optional (`nullptr` skips them).
///   When `out_cp_labels != nullptr && in_tokens != nullptr`, masked tokens receive `-100`
///   (PyTorch CrossEntropy ignore_index).
__global__ void epfk_v2_build_varlen_sft_cp(
    const int32_t* __restrict__ cu_seqlens,
    uint32_t n_docs,
    const uint8_t* __restrict__ loss_mask_bitmap,
    const int64_t* __restrict__ in_tokens,
    int64_t* __restrict__ out_pos_ids,
    int32_t* __restrict__ out_doc_slots,
    uint8_t* __restrict__ out_loss_mask,
    int64_t* __restrict__ out_cp_tokens,
    int64_t* __restrict__ out_cp_labels,
    uint32_t total_tokens,
    uint32_t cp_rank,
    uint32_t cp_size
) {
    __shared__ int32_t s_cu[EPFK_V2_SMEM_CU_SEQLENS_CAP];

    // Uniform branch: cache cu_seqlens in shared memory when it fits (overflow-safe).
    bool use_smem = (n_docs > 0u) && (n_docs < EPFK_V2_SMEM_CU_SEQLENS_CAP);
    if (use_smem) {
        uint32_t count = n_docs + 1u;
        for (uint32_t t = threadIdx.x; t < count; t += blockDim.x) {
            s_cu[t] = cu_seqlens[t];
        }
        __syncthreads();
    }

    // Compute local slice geometry for CP zig-zag Ring-Attention (64-bit overflow-safe).
    uint64_t local_tokens = (uint64_t)total_tokens;
    uint64_t chunk_len = (uint64_t)total_tokens;
    uint64_t num_chunks = 1ULL;
    bool cp_active = (cp_size > 1u);
    if (cp_active) {
        if (cp_rank >= cp_size) {
            return;
        }
        num_chunks = (uint64_t)cp_size << 1;
        chunk_len = (uint64_t)total_tokens / num_chunks;
        local_tokens = chunk_len << 1;
    }

    if (local_tokens == 0ULL) {
        return;
    }

    const int32_t* active_cu = use_smem ? s_cu : cu_seqlens;
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    for (uint64_t local_idx = tid; local_idx < local_tokens; local_idx += stride) {
        uint64_t global_idx;
        if (!cp_active) {
            global_idx = local_idx;
        } else if (local_idx < chunk_len) {
            global_idx = (uint64_t)cp_rank * chunk_len + local_idx;
        } else {
            uint64_t mirror_chunk = num_chunks - 1ULL - (uint64_t)cp_rank;
            global_idx = mirror_chunk * chunk_len + (local_idx - chunk_len);
        }

        int64_t pos_id = 0;
        int32_t doc_slot = -1;
        uint8_t mask = 0u;

        if (n_docs > 0u) {
            int64_t g64 = (int64_t)global_idx;
            uint32_t lo = epfk_v2_bsearch_cu_seqlens(active_cu, n_docs, g64);
            int64_t start = (int64_t)active_cu[lo];
            int64_t end = (int64_t)active_cu[lo + 1u];
            if (g64 >= start && g64 < end) {
                pos_id = g64 - start;
                doc_slot = (int32_t)lo;
                if (loss_mask_bitmap != nullptr) {
                    uint8_t byte_val = loss_mask_bitmap[global_idx >> 3];
                    mask = (uint8_t)((byte_val >> (uint32_t)(global_idx & 7ULL)) & 1u);
                } else {
                    mask = 1u;
                }
            }
        }

        out_pos_ids[local_idx] = pos_id;
        out_doc_slots[local_idx] = doc_slot;

        if (out_loss_mask != nullptr) {
            out_loss_mask[local_idx] = mask;
        }

        if (in_tokens != nullptr) {
            int64_t tok = in_tokens[global_idx];
            if (out_cp_tokens != nullptr) {
                out_cp_tokens[local_idx] = tok;
            }
            if (out_cp_labels != nullptr) {
                out_cp_labels[local_idx] = (mask != 0u) ? tok : (int64_t)-100;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5 & 6. IEEE-754 Ordered-Float FP16 ZigZag Delta + 2-Byte-Plane Split
// ---------------------------------------------------------------------------

/// GPU-side IEEE-754 Ordered-Float FP16 (`uint16_t`) ZigZag residual + 2-byte-plane split.
/// Produces bit-exact `out_hi[n]` (MSB) and `out_lo[n]` (LSB) byte planes.
__global__ void epfk_v2_delta_encode_fp16_gpu(
    const uint16_t* __restrict__ cur,
    const uint16_t* __restrict__ base,
    uint8_t* __restrict__ out_hi,
    uint8_t* __restrict__ out_lo,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint16_t oc = epfk_v2_ordered_u16(cur[i]);
        uint16_t ob = epfk_v2_ordered_u16(base[i]);
        uint16_t diff = (uint16_t)(oc - ob);
        uint16_t zz = (uint16_t)((uint16_t)(diff << 1) ^ ((diff & 0x8000u) ? 0xFFFFu : 0x0000u));
        out_hi[i] = (uint8_t)(zz >> 8);
        out_lo[i] = (uint8_t)(zz & 0xFFu);
    }
}

/// Inverse GPU-side Ordered-Float FP16 delta decode (bit-exact round-trip across all 65,536 values).
__global__ void epfk_v2_delta_decode_fp16_gpu(
    const uint8_t* __restrict__ in_hi,
    const uint8_t* __restrict__ in_lo,
    const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out_cur,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint16_t zz = (uint16_t)(((uint16_t)in_hi[i] << 8) | (uint16_t)in_lo[i]);
        uint16_t diff = (uint16_t)((zz >> 1) ^ (uint16_t)(0u - (zz & 1u)));
        uint16_t ob = epfk_v2_ordered_u16(base[i]);
        uint16_t oc = (uint16_t)(ob + diff);
        out_cur[i] = epfk_v2_unorder_u16(oc);
    }
}

// ---------------------------------------------------------------------------
// 7 & 8. IEEE-754 Ordered-Float FP32 ZigZag Delta + 4-Byte-Plane Split
// ---------------------------------------------------------------------------

/// GPU-side IEEE-754 Ordered-Float FP32 (`uint32_t`) ZigZag residual + 4-byte-plane split.
/// Bit-exact match with Zig's `epfk_scalar_delta_encode_fp32` (MSB-first: p3, p2, p1, p0).
__global__ void epfk_v2_delta_encode_fp32_gpu(
    const uint32_t* __restrict__ cur,
    const uint32_t* __restrict__ base,
    uint8_t* __restrict__ out_p3,
    uint8_t* __restrict__ out_p2,
    uint8_t* __restrict__ out_p1,
    uint8_t* __restrict__ out_p0,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint32_t oc = epfk_v2_ordered_u32(cur[i]);
        uint32_t ob = epfk_v2_ordered_u32(base[i]);
        uint32_t diff = oc - ob;
        uint32_t zz = (diff << 1) ^ ((diff & 0x80000000u) ? 0xFFFFFFFFu : 0u);
        out_p3[i] = (uint8_t)(zz >> 24);
        out_p2[i] = (uint8_t)((zz >> 16) & 0xFFu);
        out_p1[i] = (uint8_t)((zz >> 8) & 0xFFu);
        out_p0[i] = (uint8_t)(zz & 0xFFu);
    }
}

/// Inverse GPU-side Ordered-Float FP32 delta decode (bit-exact round-trip with CPU Zig & GPU encode).
__global__ void epfk_v2_delta_decode_fp32_gpu(
    const uint8_t* __restrict__ in_p3,
    const uint8_t* __restrict__ in_p2,
    const uint8_t* __restrict__ in_p1,
    const uint8_t* __restrict__ in_p0,
    const uint32_t* __restrict__ base,
    uint32_t* __restrict__ out_cur,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint32_t zz = ((uint32_t)in_p3[i] << 24)
                    | ((uint32_t)in_p2[i] << 16)
                    | ((uint32_t)in_p1[i] << 8)
                    | (uint32_t)in_p0[i];
        uint32_t diff = (zz >> 1) ^ (0u - (zz & 1u));
        uint32_t ob = epfk_v2_ordered_u32(base[i]);
        uint32_t oc = ob + diff;
        out_cur[i] = epfk_v2_unorder_u32(oc);
    }
}

// ---------------------------------------------------------------------------
// 9 & 10. FP8 (E4M3 / E5M2) Ordered Delta + Warp Ballot Zero-Skip Counter
// ---------------------------------------------------------------------------

/// GPU-side FP8 (E4M3 and E5M2 sign-magnitude) bytewise ordered ZigZag delta encode.
///
/// Uses intra-warp `__ballot_sync` + per-block shared reduction to count blocks containing
/// at least one non-zero delta into `*out_nonzero_blocks` (optional; pass `nullptr` to skip).
/// All-zero blocks emit zero global atomic traffic, enabling fast frozen-layer / sparse-delta
/// zero-skip detection. Caller must zero `*out_nonzero_blocks` prior to launch.
__global__ __launch_bounds__(256) void epfk_v2_delta_encode_fp8_gpu(
    const uint8_t* __restrict__ cur,
    const uint8_t* __restrict__ base,
    uint8_t* __restrict__ out_delta,
    uint64_t n,
    uint32_t* __restrict__ out_nonzero_blocks
) {
    __shared__ uint32_t s_block_nonzero;
    if (threadIdx.x == 0u) {
        s_block_nonzero = 0u;
    }
    __syncthreads();

    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    int thread_has_nonzero = 0;

    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint8_t oc = epfk_v2_ordered_u8(cur[i]);
        uint8_t ob = epfk_v2_ordered_u8(base[i]);
        uint8_t diff = (uint8_t)(oc - ob);
        uint8_t zz = (uint8_t)((uint8_t)(diff << 1) ^ ((diff & 0x80u) ? 0xFFu : 0x00u));
        out_delta[i] = zz;
        if (zz != 0u) {
            thread_has_nonzero = 1;
        }
    }

    if (out_nonzero_blocks != nullptr) {
        uint32_t active_mask = __activemask();
        uint32_t warp_nz_mask = __ballot_sync(active_mask, thread_has_nonzero);
        if ((threadIdx.x & 31u) == 0u && warp_nz_mask != 0u) {
            atomicOr(&s_block_nonzero, 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0u && s_block_nonzero != 0u) {
            atomicAdd(out_nonzero_blocks, 1u);
        }
    }
}

/// Inverse GPU-side FP8 (E4M3 / E5M2) bytewise ordered ZigZag delta decode (bit-exact).
__global__ void epfk_v2_delta_decode_fp8_gpu(
    const uint8_t* __restrict__ in_delta,
    const uint8_t* __restrict__ base,
    uint8_t* __restrict__ out_cur,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        uint8_t zz = in_delta[i];
        uint8_t diff = (uint8_t)((zz >> 1) ^ (uint8_t)(0u - (zz & 1u)));
        uint8_t ob = epfk_v2_ordered_u8(base[i]);
        uint8_t oc = (uint8_t)(ob + diff);
        out_cur[i] = epfk_v2_unorder_u8(oc);
    }
}

} // extern "C"
