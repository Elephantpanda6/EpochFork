// EpochFork Phase 6 — Multi-SM CUDA Kernels (sm_75, sm_80, sm_89, sm_90, sm_100, sm_120 + PTX)
//
// Compiled via `nvcc --fatbin` on Colab Pro+ and loaded dynamically through
// `cuModuleLoadDataEx` + `cuLaunchKernel` (zero local CUDA SDK required on Windows).

#include <stdint.h>

extern "C" {

/// Coalesced GPU-side `uint16_t -> int64_t` token unpack (4x PCIe H2D reduction).
__global__ void epfk_unpack_u16_to_i64(
    const uint16_t* __restrict__ src,
    int64_t* __restrict__ dst,
    uint64_t n
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         i < n;
         i += stride) {
        dst[i] = (int64_t)src[i];
    }
}

/// Builds FlashAttention varlen reset `position_ids` and per-token `doc_slot` IDs
/// directly from `cu_seqlens[0..n_docs+1]` on GPU via binary search.
/// Block-diagonal causal mask is simply `(doc_slot[q] == doc_slot[k]) && (q >= k)`.
__global__ void epfk_build_varlen_positions(
    const int32_t* __restrict__ cu_seqlens,
    uint32_t n_docs,
    int64_t* __restrict__ out_pos_ids,
    int32_t* __restrict__ out_doc_slots,
    uint32_t total_tokens
) {
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         idx < (uint64_t)total_tokens;
         idx += stride) {
        if (n_docs == 0) {
            out_pos_ids[idx] = 0;
            out_doc_slots[idx] = -1;
            continue;
        }
        int64_t idx64 = (int64_t)idx;
        // Binary search for largest d in [0, n_docs) such that cu_seqlens[d] <= idx64
        uint32_t lo = 0;
        uint32_t hi = n_docs;
        while (lo + 1 < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if ((int64_t)cu_seqlens[mid] <= idx64) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        int64_t start = (int64_t)cu_seqlens[lo];
        int64_t end = (int64_t)cu_seqlens[lo + 1];
        if (idx64 >= start && idx64 < end) {
            out_pos_ids[idx] = idx64 - start;
            out_doc_slots[idx] = (int32_t)lo;
        } else {
            // Leading/trailing pad region or empty/invalid doc range
            out_pos_ids[idx] = 0;
            out_doc_slots[idx] = -1;
        }
    }
}

/// Canonical, grid-independent parallel GPU 64-bit SplitMix checksum over `n_u32` `u32` words.
/// Hashes strictly elements `i < n_u32` (never idle threads) and combines via associative XOR,
/// so the final XOR over `out_block_hashes[0..gridDim.x]` is invariant to `gridDim.x` and `blockDim.x`.
__global__ __launch_bounds__(256) void epfk_tensor_checksum_u32(
    const uint32_t* __restrict__ data,
    uint64_t n_u32,
    uint64_t* __restrict__ out_block_hashes
) {
    __shared__ uint64_t sdata[8]; // Up to 256 / 32 = 8 warp partials
    uint32_t tid = threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)tid;

    uint64_t acc = 0ULL;
    for (; i < n_u32; i += stride) {
        uint64_t v = ((uint64_t)data[i] + 0x9E3779B97F4A7C15ULL) ^ (i * 0x94D049BB133111EBULL);
        v ^= v >> 30;
        v *= 0xBF58476D1CE4E5B9ULL;
        v ^= v >> 27;
        v *= 0x94D049BB133111EBULL;
        v ^= v >> 31;
        acc ^= v;
    }

    // Intra-warp reduction via __shfl_down_sync (UB-free for any blockDim.x <= 256)
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t warp_lanes = (blockDim.x > (warp_id << 5)) ? (blockDim.x - (warp_id << 5)) : 0u;
    if (warp_lanes > 32u) warp_lanes = 32u;
    uint32_t active_mask = __activemask();
    for (uint32_t offset = 16u; offset > 0u; offset >>= 1) {
        uint64_t other = __shfl_down_sync(active_mask, acc, offset);
        if (lane + offset < warp_lanes) {
            acc ^= other;
        }
    }

    if (lane == 0 && warp_id < 8u) {
        sdata[warp_id] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t n_warps = (blockDim.x + 31u) >> 5;
        if (n_warps > 8u) n_warps = 8u;
        uint64_t block_hash = 0ULL;
        for (uint32_t w = 0; w < n_warps; ++w) {
            block_hash ^= sdata[w];
        }
        out_block_hashes[blockIdx.x] = block_hash;
    }
}

/// GPU-side bit-exact match for Zig's Ordered-Float BF16 ZigZag residual + byte-plane split!
/// Produces bit-identical `out_hi[n]` and `out_lo[n]` byte planes to `tfk_delta_encode_bf16`.
__global__ void epfk_delta_encode_bf16_gpu(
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
        uint16_t c = cur[i];
        uint16_t b = base[i];
        uint16_t oc = c ^ ((c & 0x8000u) ? 0xFFFFu : 0x8000u);
        uint16_t ob = b ^ ((b & 0x8000u) ? 0xFFFFu : 0x8000u);
        int16_t diff = (int16_t)(oc - ob);
        uint16_t zz = (uint16_t)(((uint16_t)diff << 1) ^ (uint16_t)(diff >> 15));
        out_hi[i] = (uint8_t)(zz >> 8);
        out_lo[i] = (uint8_t)(zz & 0xFFu);
    }
}

/// Inverse GPU-side Ordered-Float BF16 delta decode (bit-exact round-trip with CPU Zig & GPU encode).
__global__ void epfk_delta_decode_bf16_gpu(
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
        uint16_t zz = ((uint16_t)in_hi[i] << 8) | (uint16_t)in_lo[i];
        int16_t diff = (int16_t)((zz >> 1) ^ (uint16_t)(-(int16_t)(zz & 1u)));
        uint16_t b = base[i];
        uint16_t ob = b ^ ((b & 0x8000u) ? 0xFFFFu : 0x8000u);
        uint16_t oc = (uint16_t)(ob + (uint16_t)diff);
        out_cur[i] = oc ^ ((oc & 0x8000u) ? 0x8000u : 0xFFFFu);
    }
}

} // extern "C"
