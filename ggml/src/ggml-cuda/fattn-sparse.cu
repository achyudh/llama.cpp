#include "fattn-sparse.cuh"
#include "env-settings.cuh"
#include "fattn-common.cuh"
#include "gemm-wmma.cuh"

// Two kernels and the stock split combine:
//   1. fs_mask_count / fs_mask_write: per query row, the ascending list of the mask columns that are finite (at most
//      n_kv_max) and its length. A block per 2048 columns of a row counts them, then writes them after the counts of
//      the chunks before it (a ballot per 32 columns), so the list is in column order.
//   2. fs_attend: grid (split, KV head, query row), one wave per query head of the KV head (GQA G). The block stages
//      16 rows of its split at a time, K and V dequantized to f32 in LDS, so each selected row is read and converted
//      once for the G heads. A wave scores the staged rows with a lane per row (f32 dot against Q in LDS, the mask value
//      added), does one online-softmax step over them, then accumulates P V with a lane per D/32 output dims.
//      A prefill (more than FS_MAX_Q rows) has one split per row, so that a row's output depends only on its own list,
//      and takes fs_attend_heads when G is a multiple of FS_HPW (the waves split the heads, not the rows; see there).
//   3. fs_combine merges the splits (skipped with one split).

#define FS_MAX_Q  8   // query rows per sequence of a decode step; more rows are a prefill (see fs_prefill_min_kv)

static __device__ __forceinline__ uint32_t fs_ballot(const bool p) {
#ifdef GGML_USE_HIP
    return (uint32_t) __ballot(p);
#else
    return __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, p);
#endif // GGML_USE_HIP
}

// mask columns per block of the compaction: 256 threads x 8
#define FS_CHUNK 2048

static __device__ __forceinline__ bool fs_live(const half * mask, const int i, const int n_kv) {
    return i < n_kv && isfinite(__half2float(mask[i]));
}

// flash_attn_combine_results for the splits of a sparse row, with a row that sees no K/V in any split (an empty list)
// written as 0 instead of NaN
template <int D>
__launch_bounds__(D, 1)
static __global__ void fs_combine(const float * __restrict__ parts, const float2 * __restrict__ meta_in, float * __restrict__ dst,
                                  const int n_split) {
    // the layout is permuted with [0, 2, 1, 3]
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y;
    parts   += size_t(row) * n_split * D;
    meta_in += size_t(row) * n_split;
    dst     += size_t(row) * D;
    const int tid = threadIdx.x;

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2 * n_split; i += D) {
        ((float *) meta)[i] = ((const float *) meta_in)[i];
    }
    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < n_split; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }
    if (kqmax == -INFINITY) {
        dst[tid] = 0.0f;
        return;
    }
    float num = 0.0f, den = 0.0f;
    for (int l = 0; l < n_split; ++l) {
        const float scale = expf(meta[l].x - kqmax);
        num += scale * parts[l * D + tid];
        den += scale * meta[l].y;
    }
    dst[tid] = fattn_normalize(num, den);
}

// pass 1: the number of live columns in each chunk of each row
__launch_bounds__(256, 1)
static __global__ void fs_mask_count(
        const half * mask_ptr, int32_t * chunk_cnt, const int n_kv, const int n_q, const int mask_ne3,
        const int64_t s31, const int64_t s33) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int seq   = blockIdx.z;
    const half * mask = mask_ptr + (seq % mask_ne3)*s33 + row*s31;

    int c = 0;
#pragma unroll
    for (int item = 0; item < FS_CHUNK/256; ++item) {
        c += fs_live(mask, chunk*FS_CHUNK + item*256 + threadIdx.x, n_kv);
    }
    c = warp_reduce_sum<WARP_SIZE>(c);

    __shared__ int partial[256/WARP_SIZE];
    if (threadIdx.x % WARP_SIZE == 0) {
        partial[threadIdx.x / WARP_SIZE] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int w = 0; w < 256/WARP_SIZE; ++w) {
            t += partial[w];
        }
        chunk_cnt[((int64_t) seq*n_q + row)*gridDim.x + chunk] = t;
    }
}

// pass 2: each chunk writes its live columns, in order, after those of the chunks before it (at most n_kv_max per
// row); the last chunk also writes the row's count
__launch_bounds__(256, 1)
static __global__ void fs_mask_write(
        const half * mask_ptr, const int32_t * chunk_cnt, int32_t * idx_ptr, int32_t * cnt_ptr, const int n_kv,
        const int n_q, const int mask_ne3, const int64_t s31, const int64_t s33, const int n_kv_max) {
    constexpr int per_lane = FS_CHUNK/256;
    const int tid    = threadIdx.x;
    const int warp   = tid / WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int chunk  = blockIdx.x;
    const int row    = blockIdx.y;
    const int seq    = blockIdx.z;
    const int64_t r  = (int64_t) seq*n_q + row;

    const half    * mask = mask_ptr + (seq % mask_ne3)*s33 + row*s31;
    const int32_t * cc   = chunk_cnt + r*gridDim.x;
    int32_t       * idx  = idx_ptr + r*n_kv_max;

    __shared__ int warp_offsets[256/WARP_SIZE];
    __shared__ int base;

    // the live columns before this chunk
    int before = 0;
    for (int c = tid; c < chunk; c += 256) {
        before += cc[c];
    }
    before = warp_reduce_sum<WARP_SIZE>(before);
    if (lane == 0) {
        warp_offsets[warp] = before;
    }
    __syncthreads();
    if (tid == 0) {
        int t = 0;
        for (int w = 0; w < 256/WARP_SIZE; ++w) {
            t += warp_offsets[w];
        }
        base = t;
        if (chunk == (int) gridDim.x - 1) {
            cnt_ptr[r] = min(t + cc[chunk], n_kv_max);
        }
    }
    __syncthreads();
    if (base >= n_kv_max) {
        return;
    }

    const int i0 = chunk*FS_CHUNK;
    uint32_t sel[per_lane];
    int warp_count = 0;
#pragma unroll
    for (int item = 0; item < per_lane; ++item) {
        sel[item] = fs_ballot(fs_live(mask, i0 + (warp*per_lane + item)*WARP_SIZE + lane, n_kv));
        warp_count += __popc(sel[item]);
    }
    __syncthreads();
    if (lane == 0) {
        warp_offsets[warp] = warp_count;
    }
    __syncthreads();
    if (tid == 0) {
        int offset = base;
        for (int w = 0; w < 256/WARP_SIZE; ++w) {
            const int c = warp_offsets[w];
            warp_offsets[w] = offset;
            offset += c;
        }
    }
    __syncthreads();

    const uint32_t below = (1u << lane) - 1u;
    int item_offset = warp_offsets[warp];
#pragma unroll
    for (int item = 0; item < per_lane; ++item) {
        const int dst = item_offset + __popc(sel[item] & below);
        if ((sel[item] >> lane) & 1u && dst < n_kv_max) {
            idx[dst] = i0 + (warp*per_lane + item)*WARP_SIZE + lane;
        }
        item_offset += __popc(sel[item]);
    }
}

// the length of each cell list (ggml_flash_attn_ext_set_cells): its entries up to the first -1
__launch_bounds__(256, 1)
static __global__ void fs_list_count(const int32_t * lists, int32_t * cnt_ptr, const int n_list) {
    const int32_t * list = lists + (int64_t) blockIdx.x*n_list;

    int c = 0;
    for (int i = threadIdx.x; i < n_list; i += 256) {
        c += list[i] >= 0;
    }
    c = warp_reduce_sum<WARP_SIZE>(c);

    __shared__ int partial[256/WARP_SIZE];
    if (threadIdx.x % WARP_SIZE == 0) {
        partial[threadIdx.x / WARP_SIZE] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = 0;
        for (int w = 0; w < 256/WARP_SIZE; ++w) {
            t += partial[w];
        }
        cnt_ptr[blockIdx.x] = t;
    }
}

// gfx12: K/V rows through raw buffer loads (a scalar resource and row offset, the lane's offset in a vector register)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define FS_BUFFER_LOADS 1
static __device__ __forceinline__ __amdgpu_buffer_rsrc_t fs_rsrc(const char * p, const uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *) p, (short) 0, (int) bytes, 0x31004000);
}
#endif

// a lane's EPL consecutive elements from element e0 of a row (EPL divides 32, so they lie in one quant block), raw,
// dequantized later. Q8_0 / Q4_0 blocks are only 2-byte aligned: the compiler merges the 2-byte loads into wider
// unaligned ones, as does the buffer form
template <ggml_type type, int EPL>
struct fs_frag {
    uint16_t u[type == GGML_TYPE_F16 ? EPL : EPL/2]; // Q4_0: one nibble of each of EPL bytes
    uint16_t d;
    int      shift; // Q4_0: 0 for the low nibbles, 4 for the high ones

    // the offsets of the scale and of the lane's elements within the row
    __device__ __forceinline__ uint32_t offsets(const uint32_t e0, uint32_t & off_d) {
        if constexpr (type == GGML_TYPE_F16) {
            off_d = 0;
            return 2*e0;
        } else if constexpr (type == GGML_TYPE_Q8_0) {
            off_d = (e0/QK8_0)*(uint32_t) sizeof(block_q8_0);
            return off_d + (uint32_t) sizeof(ggml_half) + e0 % QK8_0;
        } else {
            const uint32_t j = e0 % QK4_0;
            off_d = (e0/QK4_0)*(uint32_t) sizeof(block_q4_0);
            shift = j < QK4_0/2 ? 0 : 4;
            return off_d + (uint32_t) sizeof(ggml_half) + j % (QK4_0/2);
        }
    }

    __device__ __forceinline__ void load(const char * row, const int e0) {
        constexpr int n = sizeof(u)/sizeof(u[0]);
        uint32_t off_d;
        const uint32_t off = offsets(e0, off_d);
        if constexpr (type != GGML_TYPE_F16) {
            d = *(const uint16_t *) (row + off_d);
        }
        const uint16_t * p = (const uint16_t *) (row + off);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            u[i] = p[i];
        }
    }

#ifdef FS_BUFFER_LOADS
    // the same from a buffer resource: the row at byte soff (uniform), the lane's offsets in vector registers
    __device__ __forceinline__ void load(const __amdgpu_buffer_rsrc_t rsrc, const uint32_t soff, const int e0) {
        uint32_t off_d;
        const uint32_t off = offsets(e0, off_d);
        if constexpr (type != GGML_TYPE_F16) {
            d = __builtin_amdgcn_raw_buffer_load_b16(rsrc, (int) off_d, (int) soff, 0);
        }
        static_assert(sizeof(u) == 2 || sizeof(u) == 4 || sizeof(u) == 8 || sizeof(u) == 16, "one load");
        if constexpr (sizeof(u) == 2) {
            u[0] = __builtin_amdgcn_raw_buffer_load_b16(rsrc, (int) off, (int) soff, 0);
        } else if constexpr (sizeof(u) == 4) {
            const uint32_t x = __builtin_amdgcn_raw_buffer_load_b32(rsrc, (int) off, (int) soff, 0);
            memcpy(u, &x, sizeof(u));
        } else if constexpr (sizeof(u) == 8) {
            const auto x = __builtin_amdgcn_raw_buffer_load_b64(rsrc, (int) off, (int) soff, 0);
            memcpy(u, &x, sizeof(u));
        } else {
            const auto x = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) off, (int) soff, 0);
            memcpy(u, &x, sizeof(u));
        }
    }
#endif // FS_BUFFER_LOADS

    __device__ __forceinline__ void dequant(float * out) const {
        if constexpr (type == GGML_TYPE_F16) {
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                out[i] = __half2float(__ushort_as_half(u[i]));
            }
        } else if constexpr (type == GGML_TYPE_Q8_0) {
            // u = q + 128 as an unsigned byte, h = 1024 + u as an f16 (a byte permute makes two), then
            // d*h - 1152*d: both terms (22 and 15 significant bits) and the result d*q are exact in f32, so this equals
            // d*q
            static_assert(EPL % 4 == 0, "whole 32-bit words");
            const float df  = __half2float(__ushort_as_half(d));
            const float off = -1152.0f*df;
#pragma unroll
            for (int i = 0; i < EPL/4; ++i) {
                const uint32_t w = ((uint32_t) u[2*i] | ((uint32_t) u[2*i + 1] << 16)) ^ 0x80808080u;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#ifdef GGML_USE_HIP
                    // bytes 2j, 0x64, 2j + 1, 0x64
                    const uint32_t h2 = __builtin_amdgcn_perm(0x64646464u, w, 0x04000400u | (2*j + 1) << 16 | 2*j);
#else
                    const uint32_t h2 = 0x64006400u | ((w >> 16*j) & 0xFF) | ((w >> 16*j) & 0xFF00) << 8;
#endif // GGML_USE_HIP
                    const half2 h = *(const half2 *) &h2;
                    out[4*i + 2*j + 0] = fmaf(df, __low2float(h),  off);
                    out[4*i + 2*j + 1] = fmaf(df, __high2float(h), off);
                }
            }
        } else {
            const float df = __half2float(__ushort_as_half(d));
#pragma unroll
            for (int i = 0; i < EPL/2; ++i) {
                const uint32_t b0 = (u[i] & 0xFF) >> shift;
                const uint32_t b1 = (u[i] >> 8)   >> shift;
                out[2*i + 0] = df*((int) (b0 & 0xF) - 8);
                out[2*i + 1] = df*((int) (b1 & 0xF) - 8);
            }
        }
    }
};

// rows staged per step
#define FS_ROWS 16

static __device__ __forceinline__ float fs_dot2(const float2 a, const float2 b, const float acc) {
    return fmaf(a.y, b.y, fmaf(a.x, b.x, acc));
}

template <int D, int G, ggml_type type_K, ggml_type type_V>
__launch_bounds__(G*WARP_SIZE, 1)
static __global__ void fs_attend(
        const char * Q, const char * K, const char * V, const half * mask, const int32_t * idx_ptr,
        const int32_t * cnt_ptr, float * parts, float2 * meta, float * dst, const float scale,
        const int n_q, const int n_head, const int n_kv_max, const int mask_ne3,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t s31, const int64_t s33) {
    constexpr int EPL      = D/WARP_SIZE; // output dims per lane
    constexpr int NT       = G*WARP_SIZE;
    constexpr int K_STRIDE = D/2 + 1;     // float2 per staged K row
    constexpr int GROUPS   = D/8;         // 8-element groups per row

    const int split   = blockIdx.x;
    const int n_split = gridDim.x;
    const int h_kv    = blockIdx.y;
    const int qrow    = blockIdx.z % n_q;
    const int seq     = blockIdx.z / n_q;
    const int lane    = threadIdx.x % WARP_SIZE;
    const int g       = threadIdx.x / WARP_SIZE; // the wave's query head within the KV head's group

    __shared__ float2 sq[G][D/2];
    __shared__ float2 sk[FS_ROWS][K_STRIDE];
    __shared__ float sv[FS_ROWS][D];
    __shared__ float smask[FS_ROWS];

    for (int i = threadIdx.x; i < G*D/2; i += NT) {
        const int gg = i / (D/2);
        const float2 * qg = (const float2 *) (Q + qrow*nbq1 + (h_kv*G + gg)*nbq2 + seq*nbq3);
        const float2 q2 = qg[i % (D/2)];
        sq[gg][i % (D/2)] = q2;
    }

    const half    * mrow  = mask ? mask + (seq % mask_ne3)*s33 + qrow*s31 : nullptr; // none with cell lists
    const int32_t * list  = idx_ptr + ((int64_t) seq*n_q + qrow)*n_kv_max;
    const int       count = cnt_ptr[(int64_t) seq*n_q + qrow];
    const int       per   = (count + n_split - 1)/n_split;
    const int       r0    = split*per;
    const int       r1    = min(r0 + per, count);

    const char * Kh = K + h_kv*nbk2 + seq*nbk3;
    const char * Vh = V + h_kv*nbv2 + seq*nbv3;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        acc[i] = 0.0f;
    }

    for (int rb = r0; rb < r1; rb += FS_ROWS) {
        const int nr = min(FS_ROWS, r1 - rb);

        // Stage dequantized rows in FP32, one 8-element group per item.
        __syncthreads();
        for (int it = threadIdx.x; it < nr*GROUPS; it += NT) {
            const int r  = it / GROUPS;
            const int e0 = (it % GROUPS)*8;
            const int c  = list[rb + r];
            float x[8];
            fs_frag<type_K, 8> fk;
            fk.load(Kh + c*nbk1, e0);
            fk.dequant(x);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sk[r][e0/2 + i] = make_float2(x[2*i], x[2*i + 1]);
            }
            fs_frag<type_V, 8> fv;
            fv.load(Vh + c*nbv1, e0);
            fv.dequant(x);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sv[r][e0 + i] = x[i];
            }
            if (e0 == 0) {
                smask[r] = mrow ? __half2float(mrow[c]) : 0.0f;
            }
        }
        __syncthreads();

        // scores, a lane per row
        float s = -INFINITY;
        if (lane < nr) {
            float t = 0.0f;
#pragma unroll 8
            for (int d2 = 0; d2 < D/2; ++d2) {
                t = fs_dot2(sq[g][d2], sk[lane][d2], t);
            }
            s = t*scale + smask[lane];
        }

        const float mx = warp_reduce_max<WARP_SIZE>(s);
        const float mn = fmaxf(m, mx);
        if (mn == -INFINITY) {
            continue;
        }
        const float a = expf(m - mn);
        const float p = expf(s - mn);
        m = mn;
        l = fmaf(l, a, warp_reduce_sum<WARP_SIZE>(p));
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            acc[i] *= a;
        }

        // P V: a lane per EPL output dims
        for (int r = 0; r < nr; ++r) {
            const float pr = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, p, r, WARP_SIZE);
#pragma unroll
            for (int i = 0; i < EPL; ++i) {
                acc[i] = fmaf(pr, sv[r][lane*EPL + i], acc[i]);
            }
        }
    }

    const int j = (seq*n_q + qrow)*n_head + h_kv*G + g; // dst row: [D, n_head, n_q, n_seq]
    if (n_split == 1) {
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            dst[(int64_t) j*D + lane*EPL + i] = l > 0.0f ? acc[i]/l : 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            parts[((int64_t) j*n_split + split)*D + lane*EPL + i] = acc[i];
        }
        if (lane == 0) {
            meta[(int64_t) j*n_split + split] = make_float2(m, l);
        }
    }
}

// fs_attend with two staged chunks per step (decode rows only): the K of 2*FS_ROWS rows is staged
// and scored at once, the second chunk in lanes FS_ROWS.. (idle in fs_attend), and Q comes from global memory at a
// wave-uniform address instead of LDS. Every row's dot product, each chunk's online-softmax step and P V, and the order
// of the chunks are those of fs_attend, so the output is bit-identical.
template <int D, int G, ggml_type type_K, ggml_type type_V>
__launch_bounds__(G*WARP_SIZE, 1)
static __global__ void fs_attend_pair(
        const char * Q, const char * K, const char * V, const half * mask, const int32_t * idx_ptr,
        const int32_t * cnt_ptr, float * parts, float2 * meta, float * dst, const float scale,
        const int n_q, const int n_head, const int n_kv_max, const int mask_ne3,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t s31, const int64_t s33) {
    constexpr int EPL      = D/WARP_SIZE; // output dims per lane
    constexpr int NT       = G*WARP_SIZE;
    constexpr int K_STRIDE = D/2 + 1;     // float2 per staged K row
    constexpr int GROUPS   = D/8;         // 8-element groups per row
    // Q8_0 K and V are staged raw: a row's quants as words, then its scales two per word; d*q is exact in FP32, so the
    // values dequantized where they are used are those of fs_frag::dequant. K rows (a lane per row) have an odd stride,
    // V rows (a lane per element group) an even one for 8-byte reads
    constexpr bool RAW     = type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0;
    constexpr int RK       = D/4 + D/64 + 1;
    constexpr int RV       = D/4 + D/64 + 2;

    const int split   = blockIdx.x;
    const int n_split = gridDim.x;
    const int h_kv    = blockIdx.y;
    const int qrow    = blockIdx.z % n_q;
    const int seq     = blockIdx.z / n_q;
    const int lane    = threadIdx.x % WARP_SIZE;
    const int g       = threadIdx.x / WARP_SIZE; // the wave's query head within the KV head's group

    __shared__ float2 sk[RAW ? 1 : 2*FS_ROWS][K_STRIDE];
    __shared__ float sv[RAW ? 1 : FS_ROWS][D];
    __shared__ uint32_t rk[RAW ? 2*FS_ROWS : 1][RK];
    __shared__ __attribute__((aligned(8))) uint32_t rv[RAW ? FS_ROWS : 1][RV];
    __shared__ float smask[2*FS_ROWS];

    // the wave's query head at a wave-uniform address, read through the scalar cache in place of a copy in LDS
    const float2 * qw = (const float2 *) (Q + qrow*nbq1 + (h_kv*G + __builtin_amdgcn_readfirstlane(g))*nbq2 + seq*nbq3);

    const half    * mrow  = mask ? mask + (seq % mask_ne3)*s33 + qrow*s31 : nullptr; // none with cell lists
    const int32_t * list  = idx_ptr + ((int64_t) seq*n_q + qrow)*n_kv_max;
    const int       count = cnt_ptr[(int64_t) seq*n_q + qrow];
    const int       per   = (count + n_split - 1)/n_split;
    const int       r0    = split*per;
    const int       r1    = min(r0 + per, count);

    const char * Kh = K + h_kv*nbk2 + seq*nbk3;
    const char * Vh = V + h_kv*nbv2 + seq*nbv3;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        acc[i] = 0.0f;
    }

    auto stage_v = [&](const int rc, const int nr) {
        for (int it = threadIdx.x; it < nr*GROUPS; it += NT) {
            const int r  = it / GROUPS;
            const int e0 = (it % GROUPS)*8;
            const int c  = list[rc + r];
            fs_frag<type_V, 8> fv;
            fv.load(Vh + c*nbv1, e0);
            if constexpr (RAW) {
                rv[r][e0/4 + 0] = (uint32_t) fv.u[0] | (uint32_t) fv.u[1] << 16;
                rv[r][e0/4 + 1] = (uint32_t) fv.u[2] | (uint32_t) fv.u[3] << 16;
                if (e0 % QK8_0 == 0) {
                    ((uint16_t *) &rv[r][D/4])[e0/QK8_0] = fv.d;
                }
            } else {
                float x[8];
                fv.dequant(x);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sv[r][e0 + i] = x[i];
                }
            }
        }
    };
    // one online-softmax step over the scores of a chunk of nr staged rows (lane r holds row r), then P V
    auto update = [&](const float s, const int nr) {
        const float mx = warp_reduce_max<WARP_SIZE>(s);
        const float mn = fmaxf(m, mx);
        if (mn == -INFINITY) {
            return;
        }
        const float a = expf(m - mn);
        const float p = expf(s - mn);
        m = mn;
        l = fmaf(l, a, warp_reduce_sum<WARP_SIZE>(p));
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            acc[i] *= a;
        }
        for (int r = 0; r < nr; ++r) {
            const float pr = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, p, r, WARP_SIZE);
            if constexpr (RAW) {
                static_assert(EPL % 4 == 0 && QK8_0 % EPL == 0, "a lane's elements are whole words of one block");
                const float df = __half2float(__ushort_as_half(((const uint16_t *) &rv[r][D/4])[lane*EPL/QK8_0]));
                uint32_t q[EPL/4];
#pragma unroll
                for (int w = 0; w < EPL/4; ++w) {
                    q[w] = rv[r][lane*EPL/4 + w];
                }
#pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    acc[i] = fmaf(pr, df*(float) (int8_t) (q[i/4] >> 8*(i % 4)), acc[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    acc[i] = fmaf(pr, sv[r][lane*EPL + i], acc[i]);
                }
            }
        }
    };

    for (int rb = r0; rb < r1; rb += 2*FS_ROWS) {
        const int na = min(FS_ROWS, r1 - rb);
        const int nb = max(0, min(FS_ROWS, r1 - rb - FS_ROWS));

        // K of both chunks and V of the first, dequantized in FP32, one 8-element group per item
        __syncthreads();
        for (int it = threadIdx.x; it < (na + nb)*GROUPS; it += NT) {
            const int r  = it / GROUPS;
            const int e0 = (it % GROUPS)*8;
            const int c  = list[rb + r];
            fs_frag<type_K, 8> fk;
            fk.load(Kh + c*nbk1, e0);
            if constexpr (RAW) {
                rk[r][e0/4 + 0] = (uint32_t) fk.u[0] | (uint32_t) fk.u[1] << 16;
                rk[r][e0/4 + 1] = (uint32_t) fk.u[2] | (uint32_t) fk.u[3] << 16;
                if (e0 % QK8_0 == 0) {
                    ((uint16_t *) &rk[r][D/4])[e0/QK8_0] = fk.d;
                }
            } else {
                float x[8];
                fk.dequant(x);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sk[r][e0/2 + i] = make_float2(x[2*i], x[2*i + 1]);
                }
            }
            if (e0 == 0) {
                smask[r] = mrow ? __half2float(mrow[c]) : 0.0f;
            }
        }
        stage_v(rb, na);
        __syncthreads();

        // scores, a lane per row: row r of the first chunk in lane r, of the second in lane FS_ROWS + r
        const bool live = lane < FS_ROWS ? lane < na : lane - FS_ROWS < nb;
        float s = -INFINITY;
        if (live) {
            float t = 0.0f;
            if constexpr (RAW) {
                for (int b = 0; b < D/QK8_0; ++b) {
                    const float df = __half2float(__ushort_as_half(((const uint16_t *) &rk[lane][D/4])[b]));
#pragma unroll
                    for (int w = b*QK8_0/4; w < (b + 1)*QK8_0/4; ++w) {
                        const uint32_t q = rk[lane][w];
                        t = fs_dot2(qw[2*w + 0], make_float2(df*(float) (int8_t) q, df*(float) (int8_t) (q >> 8)), t);
                        t = fs_dot2(qw[2*w + 1], make_float2(df*(float) (int8_t) (q >> 16), df*(float) (int8_t) (q >> 24)), t);
                    }
                }
            } else {
#pragma unroll 8
                for (int d2 = 0; d2 < D/2; ++d2) {
                    t = fs_dot2(qw[d2], sk[lane][d2], t);
                }
            }
            s = t*scale + smask[lane];
        }
        const float s_b = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, s, (lane + FS_ROWS) % WARP_SIZE, WARP_SIZE);

        update(lane < FS_ROWS ? s : -INFINITY, na);
        if (nb > 0) {
            __syncthreads();
            stage_v(rb + FS_ROWS, nb);
            __syncthreads();
            update(lane < FS_ROWS ? s_b : -INFINITY, nb);
        }
    }

    const int j = (seq*n_q + qrow)*n_head + h_kv*G + g; // dst row: [D, n_head, n_q, n_seq]
    if (n_split == 1) {
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            dst[(int64_t) j*D + lane*EPL + i] = l > 0.0f ? acc[i]/l : 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            parts[((int64_t) j*n_split + split)*D + lane*EPL + i] = acc[i];
        }
        if (lane == 0) {
            meta[(int64_t) j*n_split + split] = make_float2(m, l);
        }
    }
}

// broadcast of lane src (uniform) to the wave
static __device__ __forceinline__ float fs_bcast(const float x, const int src) {
#ifdef GGML_USE_HIP
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), src));
#else
    return __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, x, src, WARP_SIZE);
#endif // GGML_USE_HIP
}

static __device__ __forceinline__ float fs_shfl(const float x, const int src) {
    return __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, x, src, WARP_SIZE);
}

// lane ^ w's x (w a power of 2 below 32): DPP within a row of 16 lanes, permlanex16 across the two rows
template <int w>
static __device__ __forceinline__ float fs_xor(const float x) {
#ifdef GGML_USE_HIP
    static_assert(w >= 1 && w <= 16 && (w & (w - 1)) == 0, "a lane bit");
    const int xi = __float_as_int(x);
    if constexpr (w == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(xi, xi, 0x76543210, 0xfedcba98, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, xi, 0x160 + w, 0xf, 0xf, true)); // row_xmask:w
    }
#else
    return __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, x, w, WARP_SIZE);
#endif // GGML_USE_HIP
}

static constexpr __device__ int fs_log2(const int x) {
    return x <= 1 ? 0 : 1 + fs_log2(x/2);
}

// f(std::integral_constant<int, b>) for b in [0, n)
template <int n, int b = 0, typename F>
static __device__ __forceinline__ void fs_static_for(F && f) {
    if constexpr (b < n) {
        f(std::integral_constant<int, b>{});
        fs_static_for<n, b + 1>(f);
    }
}

// query heads per wave of fs_attend_heads
#define FS_HPW 4

// The prefill form for G a multiple of FS_HPW: a wave owns FS_HPW query heads of the KV head (Q in registers, D/32
// dims per lane) and reads K/V of its rows straight into registers, 32/FS_HPW rows per step; the FS_HPW x rows
// partial dots are reduce-scattered to one score per lane (lane = head*rows + row), and each head's online softmax
// runs over its lanes. The G/FS_HPW waves of a block read the same rows (from L2) and share nothing else.
// The rows' cells are wave-uniform, so their addresses are scalar.
template <int D, int G, ggml_type type_K, ggml_type type_V>
__launch_bounds__((G/FS_HPW)*WARP_SIZE, 1)
static __global__ void fs_attend_heads(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const half * __restrict__ mask, const int32_t * __restrict__ idx_ptr, const int32_t * __restrict__ cnt_ptr,
        float * __restrict__ dst, const float scale, const int n_q, const int n_head, const int n_kv_max,
        const int mask_ne3,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3,
        const int64_t s31, const int64_t s33, const int n_kv) {
    constexpr int EPL = D/WARP_SIZE;     // dims per lane
    constexpr int HPW = FS_HPW;
    constexpr int R   = WARP_SIZE/HPW;   // rows per step
    static_assert(G % HPW == 0 && HPW*R == WARP_SIZE && (HPW & (HPW - 1)) == 0, "one partial score per lane");

    const int h_kv = blockIdx.y;
    const int qrow = blockIdx.z % n_q;
    const int seq  = blockIdx.z / n_q;
    const int lane = threadIdx.x % WARP_SIZE;
    const int h0   = h_kv*G + (threadIdx.x / WARP_SIZE)*HPW; // the wave's first query head
    const int my_h = lane / R;                                 // after the reduce-scatter: head lane / R, row lane % R
    const int my_r = lane % R;

    // q[a] is head a ^ my_h: the head steps of the reduce-scatter then keep and send fixed halves of the partials
    float q[HPW][EPL];
#pragma unroll
    for (int a = 0; a < HPW; ++a) {
        const float * qh = (const float *) (Q + qrow*nbq1 + (h0 + (a ^ my_h))*nbq2 + seq*nbq3);
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            q[a][i] = qh[lane*EPL + i];
        }
    }

    const half    * mrow  = mask ? mask + (seq % mask_ne3)*s33 + qrow*s31 : nullptr; // none with cell lists
    const int32_t * list  = idx_ptr + ((int64_t) seq*n_q + qrow)*n_kv_max;
    const int       count = cnt_ptr[(int64_t) seq*n_q + qrow];

    const char * Kh = K + h_kv*nbk2 + seq*nbk3;
    const char * Vh = V + h_kv*nbv2 + seq*nbv3;
#ifdef FS_BUFFER_LOADS
    // ggml_cuda_flash_attn_ext_sparse checked that n_kv rows fit in 32-bit offsets
    const __amdgpu_buffer_rsrc_t Kr = fs_rsrc(Kh, (uint32_t) (n_kv*nbk1));
    const __amdgpu_buffer_rsrc_t Vr = fs_rsrc(Vh, (uint32_t) (n_kv*nbv1));
#endif // FS_BUFFER_LOADS

    float m = -INFINITY; // of head my_h
    float l = 0.0f;
    float acc[HPW][EPL]; // of head hh
#pragma unroll
    for (int hh = 0; hh < HPW; ++hh) {
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            acc[hh][i] = 0.0f;
        }
    }

    for (int rb = 0; rb < count; rb += R) {
        const int nr = min(R, count - rb);

        // the rows' cells (scalar loads); missing rows repeat the last cell and are masked below
        // with a mask, lane r also fetches the mask value of row rb + r
        float mk = 0.0f;
        if (mrow) {
            mk = lane < nr ? __half2float(mrow[list[rb + lane]]) : -INFINITY;
        }

        fs_frag<type_K, EPL> fk[R];
        fs_frag<type_V, EPL> fv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int c = list[min(rb + r, count - 1)];
#ifdef FS_BUFFER_LOADS
            fk[r].load(Kr, (uint32_t) c*(uint32_t) nbk1, lane*EPL);
            fv[r].load(Vr, (uint32_t) c*(uint32_t) nbv1, lane*EPL);
#else
            fk[r].load(Kh + c*nbk1, lane*EPL);
            fv[r].load(Vh + c*nbv1, lane*EPL);
#endif // FS_BUFFER_LOADS
        }

        float v[HPW*R]; // v[a*R + r]: head a ^ my_h, row r
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float k[EPL];
            fk[r].dequant(k);
#pragma unroll
            for (int a = 0; a < HPW; ++a) {
                float t = q[a][0]*k[0];
#pragma unroll
                for (int i = 1; i < EPL; ++i) {
                    t = fmaf(q[a][i], k[i], t);
                }
                v[a*R + r] = t;
            }
        }

        // reduce-scatter over the 5 lane bits, each halving the values a lane keeps. Head bits: a lane keeps the
        // heads whose bit matches its own, which with q permuted by my_h are v[0, w). Row bits: the swap is a bit
        // select (a ternary on v makes the compiler index v at run time).
        fs_static_for<fs_log2(HPW)>([&](auto b) {
            constexpr int w = WARP_SIZE/2 >> b;
#pragma unroll
            for (int i = 0; i < w; ++i) {
                v[i] += fs_xor<w>(v[i + w]);
            }
        });
        fs_static_for<fs_log2(R)>([&](auto b) {
            constexpr int w = R/2 >> b;
            const int hi = -((lane >> fs_log2(w)) & 1);
#pragma unroll
            for (int i = 0; i < w; ++i) {
                const int lo_bits = __float_as_int(v[i]);
                const int hi_bits = __float_as_int(v[i + w]);
                const int diff    = (lo_bits ^ hi_bits) & hi;
                const float send = __int_as_float(hi_bits ^ diff);
                const float keep = __int_as_float(lo_bits ^ diff);
                v[i] = keep + fs_xor<w>(send);
            }
        });

        const float mask_r = mrow ? fs_shfl(mk, my_r) : 0.0f;
        const float s      = my_r < nr ? v[0]*scale + mask_r : -INFINITY;

        // the head's online softmax step over its R lanes
        float mx = s;
        fs_static_for<fs_log2(R)>([&](auto b) {
            mx = fmaxf(mx, fs_xor<(1 << b)>(mx));
        });
        const float mn = fmaxf(m, mx);
        const float a  = mn == -INFINITY ? 1.0f : expf(m - mn);
        const float p  = mn == -INFINITY ? 0.0f : expf(s - mn);
        float ps = p;
        fs_static_for<fs_log2(R)>([&](auto b) {
            ps += fs_xor<(1 << b)>(ps);
        });
        m = mn;
        l = fmaf(l, a, ps);

        // a is 1 unless the head's maximum rose
        if (fs_ballot(a != 1.0f)) {
#pragma unroll
            for (int hh = 0; hh < HPW; ++hh) {
                const float ah = fs_bcast(a, hh*R);
#pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    acc[hh][i] *= ah;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                float x[EPL];
                fv[r].dequant(x);
#pragma unroll
                for (int hh = 0; hh < HPW; ++hh) {
                    const float pr = fs_bcast(p, hh*R + r);
#pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        acc[hh][i] = fmaf(pr, x[i], acc[hh][i]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int hh = 0; hh < HPW; ++hh) {
        const float   lh = fs_bcast(l, hh*R);
        const int64_t j  = ((int64_t) seq*n_q + qrow)*n_head + h0 + hh; // dst row: [D, n_head, n_q, n_seq]
#pragma unroll
        for (int i = 0; i < EPL; ++i) {
            dst[j*D + lane*EPL + i] = lh > 0.0f ? acc[hh][i]/lh : 0.0f;
        }
    }
}

// query rows per tile of fs_attend_tiled and union keys per step
#define FS_TILE  4
#define FS_TKEYS 16
// cells per window of fs_union
#define FS_UWIN  4096
// loader threads of fs_attend_tiled: each stages 2 K units and 1 V pair of a step
#define FS_TLOAD 128

// The union of the cell lists of a tile of FS_TILE consecutive query rows of one sequence, ascending, and per entry a
// byte whose bit t says that row t of the tile selects the cell. A wave per row walks its list in windows of FS_UWIN
// cells into a bitmap in LDS; the OR of the bitmaps is compacted in column order. Each window starts at the smallest
// cell the rows have not consumed, so a window holds at least one entry.
__launch_bounds__(256, 1)
static __global__ void fs_union(const int32_t * __restrict__ idx_ptr, const int32_t * __restrict__ cnt_ptr,
                                int32_t * __restrict__ ucells, uint8_t * __restrict__ umask, int32_t * __restrict__ ucount,
                                const int n_q, const int n_kv_max, const int n_ulist) {
    constexpr int WORDS = FS_UWIN/32;
    static_assert(FS_TILE <= 256/WARP_SIZE && WORDS <= 256 && WORDS % WARP_SIZE == 0, "a wave per row, a thread per word");
    __shared__ uint32_t bm[FS_TILE][WORDS];
    __shared__ int      woff[256/WARP_SIZE];
    __shared__ int      next_min;

    const int tiles_per_seq = (n_q + FS_TILE - 1)/FS_TILE;
    const int tile = blockIdx.x;
    const int seq  = tile / tiles_per_seq;
    const int r0   = (tile % tiles_per_seq)*FS_TILE;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int wv   = tid / WARP_SIZE;

    const bool      rv    = wv < FS_TILE && r0 + wv < n_q;
    const int64_t   R     = (int64_t) seq*n_q + r0 + wv;
    const int32_t * list  = rv ? idx_ptr + R*n_kv_max : nullptr;
    const int       count = rv ? cnt_ptr[R] : 0;
    int32_t       * oc    = ucells + (int64_t) tile*n_ulist;
    uint8_t       * om    = umask  + (int64_t) tile*n_ulist;

    int p    = 0; // the row's consumed entries (wave-uniform)
    int base = 0; // union entries written
    while (true) {
        if (tid == 0) {
            next_min = INT_MAX;
        }
        __syncthreads();
        if (lane == 0 && p < count) {
            atomicMin(&next_min, list[p]);
        }
        for (int i = tid; i < FS_TILE*WORDS; i += 256) {
            (&bm[0][0])[i] = 0;
        }
        __syncthreads();
        const int nm = next_min;
        if (nm == INT_MAX) {
            break;
        }
        const int w = nm & ~31;
        // the window's entries are a prefix of the rest of the list
        while (p < count) {
            const int  i  = p + lane;
            const int  c  = i < count ? list[i] : INT_MAX;
            const bool in = c < w + FS_UWIN;
            if (in) {
                atomicOr(&bm[wv][(c - w) >> 5], 1u << ((c - w) & 31));
            }
            const int n_in = __popc(fs_ballot(in));
            p += n_in;
            if (n_in < WARP_SIZE) {
                break;
            }
        }
        __syncthreads();

        uint32_t u = 0;
        if (tid < WORDS) {
#pragma unroll
            for (int r = 0; r < FS_TILE; ++r) {
                u |= bm[r][tid];
            }
        }
        const int cw = __popc(u);
        int incl = cw;
#pragma unroll
        for (int o = 1; o < WARP_SIZE; o <<= 1) {
            const int y = __shfl_up(incl, o, WARP_SIZE);
            if (lane >= o) {
                incl += y;
            }
        }
        if (lane == WARP_SIZE - 1) {
            woff[wv] = incl;
        }
        __syncthreads();
        int before = 0, total = 0;
#pragma unroll
        for (int x = 0; x < WORDS/WARP_SIZE; ++x) {
            before += x < wv ? woff[x] : 0;
            total  += woff[x];
        }
        if (tid < WORDS) {
            int pos = base + before + incl - cw;
            while (u) {
                const int b = __ffs(u) - 1;
                u &= u - 1;
                uint32_t mk = 0;
#pragma unroll
                for (int r = 0; r < FS_TILE; ++r) {
                    mk |= ((bm[r][tid] >> b) & 1u) << r;
                }
                oc[pos] = w + 32*tid + b;
                om[pos] = (uint8_t) mk;
                ++pos;
            }
        }
        base += total;
        __syncthreads();
    }
    if (tid == 0) {
        ucount[tile] = base;
    }
}

// The prefill form for tiles of FS_TILE rows (fs_union): a block per (tile, KV head) walks the union FS_TKEYS keys per
// step. Its first FS_TILE*G/16 waves do the math, a wave per 16 of the query rows q = t*G + h (row t of the tile, head h
// of the group), and FS_TLOAD loader threads stage the next step's keys meanwhile: K [key][dim] and V^T [dim][key]
// dequantized to FP16 in the other of two LDS stages, Q in FP16 beside them. A math wave computes S^T = K Q^T and
// O^T += V^T P^T with WMMA. In S^T a lane holds 8 keys of one query row (the row of lane % 16), so the row's maximum
// and sum need one exchange with lane ^ 16, its rescale is a per-lane factor, and its P^T fragment is the lane's own
// eight values. A key that row t did not select scores -inf. Q, K, V and P are rounded to FP16; scores, maxima, sums
// and O are FP32.
template <int D, int G, ggml_type type_K, ggml_type type_V>
__launch_bounds__((FS_TILE*G/16)*WARP_SIZE + FS_TLOAD, 1)
static __global__ void fs_attend_tiled(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const int32_t * __restrict__ ucells, const uint8_t * __restrict__ umask, const int32_t * __restrict__ ucount,
        float * __restrict__ dst, const float scale, const int n_q, const int n_head, const int n_ulist,
        const int64_t nbq1, const int64_t nbq2, const int64_t nbq3,
        const int64_t nbk1, const int64_t nbk2, const int64_t nbk3,
        const int64_t nbv1, const int64_t nbv2, const int64_t nbv3) {
#ifdef GGML_CUDA_GEMM_WMMA
    constexpr int QR  = FS_TILE*G;
    constexpr int NM  = (QR/16)*WARP_SIZE; // math threads, then FS_TLOAD loader threads
    constexpr int NT  = NM + FS_TLOAD;
    constexpr int KS  = D/16;              // 16-dim steps of S^T
    constexpr int LDK = D + 8;             // halves per row of Q and of staged K
    constexpr int LDV = FS_TKEYS;          // halves per staged V^T row
    constexpr int GR  = D/16;              // 16-element groups per row
    // V^T row r is staged at row r + 2*(r/16): the 16-row groups of one store instruction (fs_attend_tiled's loader)
    // start on different banks
    constexpr int VR  = D + 2*(D/16);
    static_assert(QR % 16 == 0 && FS_TILE <= 8 && FS_TKEYS == 16, "whole waves, a mask byte, one key fragment");

    __shared__ __attribute__((aligned(16))) _Float16 sq[QR*LDK];
    __shared__ __attribute__((aligned(16))) _Float16 sk[2][FS_TKEYS*LDK];
    __shared__ __attribute__((aligned(16))) _Float16 svt[2][VR*LDV];
    __shared__ uint8_t sm[2][FS_TKEYS];

    const int tiles_per_seq = (n_q + FS_TILE - 1)/FS_TILE;
    const int tile = blockIdx.x;
    const int h_kv = blockIdx.y;
    const int seq  = tile / tiles_per_seq;
    const int r0   = (tile % tiles_per_seq)*FS_TILE;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;

    const int       n_u = ucount[tile];
    const int       n_c = (n_u + FS_TKEYS - 1)/FS_TKEYS;
    const int32_t * uc  = ucells + (int64_t) tile*n_ulist;
    const uint8_t * um  = umask  + (int64_t) tile*n_ulist;
    const char    * Kh  = K + h_kv*nbk2 + seq*nbk3;
    const char    * Vh  = V + h_kv*nbv2 + seq*nbv3;

    // step c into stage st by threads lt of nl: K rows by 16-element groups, V^T by pairs of keys and 16-element groups;
    // keys past the union repeat its last cell with an empty mask
    auto stage = [&](const int c, const int st, const int lt, const int nl) {
        const int c0 = c*FS_TKEYS;
        const int nk = min(FS_TKEYS, n_u - c0);
        if (lt < FS_TKEYS) {
            sm[st][lt] = lt < nk ? um[c0 + lt] : 0;
        }
        for (int it = lt; it < FS_TKEYS*GR + (FS_TKEYS/2)*GR; it += nl) {
            if (it < FS_TKEYS*GR) {
                const int key = it / GR;
                const int e0  = (it % GR)*16;
                float x[16];
                fs_frag<type_K, 16> fk;
                fk.load(Kh + (int64_t) uc[c0 + min(key, nk - 1)]*nbk1, e0);
                fk.dequant(x);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    gemm_wmma_half8 h8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        h8[i] = (_Float16) x[8*h + i];
                    }
                    *(gemm_wmma_half8 *) (sk[st] + key*LDK + e0 + 8*h) = h8;
                }
            } else {
                const int jt = it - FS_TKEYS*GR;
                const int kp = jt / GR;
                const int e0 = (jt % GR)*16;
                float x0[16], x1[16];
                fs_frag<type_V, 16> f0, f1;
                f0.load(Vh + (int64_t) uc[c0 + min(2*kp + 0, nk - 1)]*nbv1, e0);
                f1.load(Vh + (int64_t) uc[c0 + min(2*kp + 1, nk - 1)]*nbv1, e0);
                f0.dequant(x0);
                f1.dequant(x1);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    *(half2 *) (svt[st] + (e0 + i + 2*(e0/16))*LDV + 2*kp) = make_half2(x0[i], x1[i]);
                }
            }
        }
    };

    // Q in FP16 and the first step, by all threads
    for (int it = tid; it < QR*(D/8); it += NT) {
        const int qq = it / (D/8);
        const int e0 = (it % (D/8))*8;
        const float * qp = (const float *) (Q + (int64_t) min(r0 + qq/G, n_q - 1)*nbq1 + (int64_t) (h_kv*G + qq % G)*nbq2 + (int64_t) seq*nbq3);
        gemm_wmma_half8 h8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h8[i] = (_Float16) qp[e0 + i];
        }
        *(gemm_wmma_half8 *) (sq + qq*LDK + e0) = h8;
    }
    if (n_c > 0) {
        stage(0, 0, tid, NT);
    }
    gemm_wmma_lds_barrier();

    // steps in pairs: an odd count gets a last step of the union's last cell with an empty mask (it adds nothing)
    const int n_s = (n_c + 1) & ~1;

    if (tid >= NM) {
        // loader, two steps deep: while the math waves take step c, it stores step c + 1 from rows (and mask bytes) it
        // loaded during step c - 1, and loads the rows of step c + 2, whose cells it read during step c - 1, so a row
        // load has a whole step to arrive. A thread has stage()'s K units lt and lt + FS_TLOAD and V pair lt of each
        // step, so the code has no branches on the unit kind (rows loaded under a branch were sunk to their use and
        // waited for there); steps past the union repeat its last step.
        static_assert(type_K == type_V, "one fragment type for K and V");
        static_assert(FS_TKEYS*GR == 2*FS_TLOAD && (FS_TKEYS/2)*GR == FS_TLOAD, "2 K units and a V pair per thread");
        if (n_c == 0) {
            return;
        }
        const int lt  = tid - NM;
        const int e0  = (lt % GR)*16;               // the dims of the K units
        const int kk0 = lt / GR;                    // their keys: kk0 and kk0 + FS_TKEYS/2
        const int ev0 = (lt / (FS_TKEYS/2))*16;     // the dims of the V pair: a store instruction spans 8 key pairs
        const int kv0 = 2*(lt % (FS_TKEYS/2));      // its keys: kv0 and kv0 + 1
        // a lane reads the cell of key lane % FS_TKEYS of a step; the units take theirs by shuffles
        int cl_a, cl_b;
        fs_frag<type_K, 16> fa[4], fb[4]; // K kk0, K kk0 + 8, V kv0, V kv0 + 1
        uint8_t ma = 0, mb = 0;
#define FS_LD_CELLS(C, CL)                                                                                              \
        {                                                                                                            \
            const int c0_ = min((C), n_c - 1)*FS_TKEYS, nk_ = min(FS_TKEYS, n_u - c0_);                              \
            CL = uc[c0_ + min(lane % FS_TKEYS, nk_ - 1)];                                                            \
        }
#define FS_LD_ROWS(C, CL, F, MK)                                                                                        \
        {                                                                                                            \
            const int c0_ = min((C), n_c - 1)*FS_TKEYS, nk_ = min(FS_TKEYS, n_u - c0_);                              \
            F[0].load(Kh + (int64_t) __shfl(CL, kk0,              WARP_SIZE)*nbk1, e0);                              \
            F[1].load(Kh + (int64_t) __shfl(CL, kk0 + FS_TKEYS/2, WARP_SIZE)*nbk1, e0);                              \
            F[2].load(Vh + (int64_t) __shfl(CL, kv0,              WARP_SIZE)*nbv1, ev0);                             \
            F[3].load(Vh + (int64_t) __shfl(CL, kv0 + 1,          WARP_SIZE)*nbv1, ev0);                             \
            MK = (C) < n_c && lt < nk_ ? um[c0_ + lt] : 0;                                                           \
        }
#define FS_LD_STORE(ST, F, MK)                                                                                          \
        {                                                                                                            \
            if (lt < FS_TKEYS) {                                                                                     \
                sm[ST][lt] = MK;                                                                                     \
            }                                                                                                        \
            _Pragma("unroll") for (int u = 0; u < 2; ++u) {                                                          \
                float x[16];                                                                                         \
                F[u].dequant(x);                                                                                     \
                _Pragma("unroll") for (int h = 0; h < 2; ++h) {                                                      \
                    gemm_wmma_half8 h8;                                                                              \
                    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                  \
                        h8[i] = (_Float16) x[8*h + i];                                                               \
                    }                                                                                                \
                    *(gemm_wmma_half8 *) (sk[ST] + (kk0 + u*(FS_TKEYS/2))*LDK + e0 + 8*h) = h8;                      \
                }                                                                                                    \
            }                                                                                                        \
            {                                                                                                        \
                float x0[16], x1[16];                                                                                \
                F[2].dequant(x0);                                                                                    \
                F[3].dequant(x1);                                                                                    \
                _Pragma("unroll") for (int i = 0; i < 16; ++i) {                                                     \
                    *(half2 *) (svt[ST] + (ev0 + i + 2*(ev0/16))*LDV + kv0) = make_half2(x0[i], x1[i]);              \
                }                                                                                                    \
            }                                                                                                        \
        }
        FS_LD_CELLS(1, cl_a);
        FS_LD_ROWS(1, cl_a, fa, ma);
        FS_LD_CELLS(2, cl_a);
        // two steps per iteration, so that the fragment sets alternate without copies
        for (int c = 0; c < n_s; c += 2) {
            FS_LD_ROWS(c + 2, cl_a, fb, mb);
            FS_LD_CELLS(c + 3, cl_b);
            FS_LD_STORE(1, fa, ma);
            gemm_wmma_lds_barrier();
            FS_LD_ROWS(c + 3, cl_b, fa, ma);
            FS_LD_CELLS(c + 4, cl_a);
            FS_LD_STORE(0, fb, mb);
            gemm_wmma_lds_barrier();
        }
#undef FS_LD_STORE
#undef FS_LD_ROWS
#undef FS_LD_CELLS
        return;
    }

    const int  q    = (tid / WARP_SIZE)*16 + lane % 16;
    const int  t    = q / G;
    const int  qrow = r0 + t;
    const bool qv   = qrow < n_q;
    const int  hi   = 8*(lane / 16); // the lane's half of a fragment's K (or M) dimension

    gemm_wmma_float8 o[D/16];
#pragma unroll
    for (int i = 0; i < D/16; ++i) {
        o[i] = gemm_wmma_float8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m = -INFINITY;
    float l = 0.0f; // the lane's share of the row's sum

    for (int c = 0; c < n_s; ++c) {
        const int st = c & 1;
        // S^T: keys hi + v of row q, in SP partial sums over the dim steps so the matrix instructions do not wait on each
        // other
        constexpr int SP = 4;
        gemm_wmma_float8 sp[SP];
#pragma unroll
        for (int i = 0; i < SP; ++i) {
            sp[i] = gemm_wmma_float8{0, 0, 0, 0, 0, 0, 0, 0};
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const gemm_wmma_half8 b = *(const gemm_wmma_half8 *) (sq + q*LDK + ks*16 + hi);
            const gemm_wmma_half8 a = *(const gemm_wmma_half8 *) (sk[st] + (lane % 16)*LDK + ks*16 + hi);
            sp[ks % SP] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sp[ks % SP]);
        }
        gemm_wmma_float8 s = (sp[0] + sp[1]) + (sp[2] + sp[3]);

        float mx = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const bool live = qv && ((sm[st][hi + v] >> t) & 1);
            s[v] = live ? s[v]*scale : -INFINITY;
            mx = fmaxf(mx, s[v]);
        }
        mx = fmaxf(mx, fs_xor<16>(mx));
        const float mn = fmaxf(m, mx);
        const float a  = mn == -INFINITY ? 1.0f : expf(m - mn);
        gemm_wmma_half8 pf;
        float ps = 0.0f;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float p = mn == -INFINITY ? 0.0f : expf(s[v] - mn);
            ps += p;
            pf[v] = (_Float16) p;
        }
        m = mn;
        l = fmaf(l, a, ps);
        if (a != 1.0f) {
#pragma unroll
            for (int i = 0; i < D/16; ++i) {
                o[i] *= a;
            }
        }

        // O^T += V^T P^T: dims mf*16 + hi + v of row q
#pragma unroll
        for (int mf = 0; mf < D/16; ++mf) {
            const gemm_wmma_half8 av = *(const gemm_wmma_half8 *) (svt[st] + (mf*18 + lane % 16)*LDV + hi);
            o[mf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, pf, o[mf]);
        }
        gemm_wmma_lds_barrier();
    }

    l += fs_xor<16>(l);
    if (qv) {
        const int64_t j = ((int64_t) seq*n_q + qrow)*n_head + h_kv*G + q % G; // dst row: [D, n_head, n_q, n_seq]
#pragma unroll
        for (int mf = 0; mf < D/16; ++mf) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                dst[j*D + mf*16 + hi + v] = l > 0.0f ? o[mf][v]/l : 0.0f;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, ucells, umask, ucount, dst, scale, n_q, n_head, n_ulist, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3,
                     nbv1, nbv2, nbv3);
    NO_DEVICE_CODE;
#endif // GGML_CUDA_GEMM_WMMA
}

// fs_attend_tiled takes the prefill rows of the instantiated shape when GGML_CUDA_FATTN_TILED is set: cell lists (no mask
// values to add), D 256 and G 12, K and V both Q8_0 or both F16
static bool fs_tiled_ok(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return ggml_cuda_get_env_settings().fattn_tiled && Q->ne[1] > FS_MAX_Q && dst->src[3] == nullptr &&
        dst->src[GGML_FA_SRC_CELLS] != nullptr && Q->ne[0] == 256 && Q->ne[2] == 12*K->ne[2] && K->type == V->type &&
        (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_F16);
}

// the GQA ratios and type pairs that are instantiated
static bool fs_gqa_ok(const int D, const int G) {
    switch (G) {
        case 1: case 2: case 4: case 6: case 8: case 12:
            return true;
        case 16:
            return D <= 128;
        default:
            return false;
    }
}

static bool fs_types_ok(const ggml_type tk, const ggml_type tv) {
    return (tk == GGML_TYPE_F16  && tv == GGML_TYPE_F16)  ||
           (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q8_0) ||
           (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q4_0);
}

// A prefill (more than FS_MAX_Q rows) takes the sparse kernel from a K/V length on (env-settings.cuh)
static int64_t fs_prefill_min_kv() {
    return ggml_cuda_get_env_settings().fattn_sparse_min_kv;
}

bool ggml_cuda_fattn_sparse_supported(int device, const ggml_tensor * dst) {
#ifndef GGML_USE_HIP
    GGML_UNUSED_VARS(device, dst);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * cells = dst->src[GGML_FA_SRC_CELLS];

    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ggml_cuda_get_env_settings().fattn_sparse || !GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 4) <= 0 || !(mask || cells) || dst->src[4] || dst->src[5]) {
        return false;
    }
    float params[3];
    memcpy(params, dst->op_params, sizeof(params)); // scale, max_bias, logit_softcap
    if (params[1] != 0.0f || params[2] != 0.0f) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || Q->nb[0] != sizeof(float)) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[2] != 1 || mask->ne[3] <= 0 ||
            Q->ne[3] % mask->ne[3] != 0 || mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    // ggml_flash_attn_ext_set_cells checked the shape: a list per query, n_kv_max long
    if (cells && (mask || ggml_get_op_params_i32(dst, 4) != cells->ne[0])) {
        return false;
    }
    if (K->ne[1] <= 0 || K->ne[1] > INT32_MAX - FS_CHUNK || Q->ne[1] <= 0 || Q->ne[2] <= 0 || Q->ne[3] <= 0 ||
            Q->ne[2] > INT32_MAX / Q->ne[3] / Q->ne[1]) {
        return false;
    }
    const int64_t D = Q->ne[0];
    if ((D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    // a row per block in the grid's z; the K/V rows of a head at 32-bit offsets (fs_attend_heads' buffer loads)
    if (Q->ne[1] > FS_MAX_Q && (K->ne[1] < fs_prefill_min_kv() || Q->ne[1]*Q->ne[3] > 65535 ||
            K->ne[1]*K->nb[1] > UINT32_MAX || V->ne[1]*V->nb[1] > UINT32_MAX)) {
        return false;
    }
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0 || V->ne[1] != K->ne[1] || V->ne[2] != K->ne[2] || K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3]) {
        return false;
    }
    if (!fs_gqa_ok(D, Q->ne[2]/K->ne[2]) || !fs_types_ok(K->type, V->type)) {
        return false;
    }
    return K->nb[0] == ggml_type_size(K->type) && V->nb[0] == ggml_type_size(V->type);
#endif // GGML_USE_HIP
}

template <int D, int G, ggml_type type_K, ggml_type type_V>
static void fs_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int32_t * idx, const int32_t * cnt,
                      const int n_kv_max, const int n_split, float * parts, float2 * meta) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));

    // no mask with cell lists
    const half *  mask_d   = mask ? (const half *) mask->data : nullptr;
    const int     mask_ne3 = mask ? mask->ne[3] : 1;
    const int64_t s31      = mask ? mask->nb[1]/sizeof(half) : 0;
    const int64_t s33      = mask ? mask->nb[3]/sizeof(half) : 0;

    if constexpr (D == 256 && G == 12 && type_K == type_V && (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_F16)) {
        if (fs_tiled_ok(dst)) {
            GGML_ASSERT(n_split == 1);
            const int tiles   = (int) (((Q->ne[1] + FS_TILE - 1)/FS_TILE)*Q->ne[3]);
            const int n_ulist = FS_TILE*n_kv_max;
            ggml_cuda_pool_alloc<int32_t> ucells(ctx.pool(), (size_t) tiles*n_ulist);
            ggml_cuda_pool_alloc<uint8_t> umask(ctx.pool(), (size_t) tiles*n_ulist);
            ggml_cuda_pool_alloc<int32_t> ucount(ctx.pool(), tiles);
            fs_union<<<tiles, 256, 0, ctx.stream()>>>(idx, cnt, ucells.ptr, umask.ptr, ucount.ptr, Q->ne[1], n_kv_max, n_ulist);
            fs_attend_tiled<D, G, type_K, type_V><<<dim3(tiles, K->ne[2]), (FS_TILE*G/16)*WARP_SIZE + FS_TLOAD, 0, ctx.stream()>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data, ucells.ptr, umask.ptr, ucount.ptr,
                (float *) dst->data, scale, Q->ne[1], Q->ne[2], n_ulist,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3]);
            return;
        }
    }
    const dim3 grid(n_split, K->ne[2], Q->ne[1]*Q->ne[3]);
    if constexpr (G % FS_HPW == 0) {
        if (Q->ne[1] > FS_MAX_Q) {
            GGML_ASSERT(n_split == 1);
            fs_attend_heads<D, G, type_K, type_V><<<grid, (G/FS_HPW)*WARP_SIZE, 0, ctx.stream()>>>(
                (const char *) Q->data, (const char *) K->data, (const char *) V->data, mask_d, idx, cnt,
                (float *) dst->data, scale, Q->ne[1], Q->ne[2], n_kv_max, mask_ne3,
                Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], s31, s33,
                K->ne[1]);
            return;
        }
    }
    if (Q->ne[1] <= FS_MAX_Q) {
        fs_attend_pair<D, G, type_K, type_V><<<grid, G*WARP_SIZE, 0, ctx.stream()>>>(
            (const char *) Q->data, (const char *) K->data, (const char *) V->data, mask_d, idx, cnt,
            parts, meta, (float *) dst->data, scale, Q->ne[1], Q->ne[2], n_kv_max, mask_ne3,
            Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], s31, s33);
        return;
    }
    // a prefill whose heads per group are not a multiple of FS_HPW
    fs_attend<D, G, type_K, type_V><<<grid, G*WARP_SIZE, 0, ctx.stream()>>>(
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, mask_d, idx, cnt,
        parts, meta, (float *) dst->data, scale, Q->ne[1], Q->ne[2], n_kv_max, mask_ne3,
        Q->nb[1], Q->nb[2], Q->nb[3], K->nb[1], K->nb[2], K->nb[3], V->nb[1], V->nb[2], V->nb[3], s31, s33);
}

template <int D, ggml_type type_K, ggml_type type_V>
static void fs_launch_G(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int G, const int32_t * idx,
                        const int32_t * cnt, const int n_kv_max, const int n_split, float * parts, float2 * meta) {
    switch (G) {
        case  1: fs_launch<D,  1, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case  2: fs_launch<D,  2, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case  4: fs_launch<D,  4, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case  6: fs_launch<D,  6, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case  8: fs_launch<D,  8, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case 12: fs_launch<D, 12, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta); break;
        case 16:
            if constexpr (D <= 128) {
                fs_launch<D, 16, type_K, type_V>(ctx, dst, idx, cnt, n_kv_max, n_split, parts, meta);
                break;
            }
            GGML_ABORT("fatal error");
        default: GGML_ABORT("fatal error");
    }
}

template <int D>
static void fs_launch_D(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int G, const int32_t * idx,
                        const int32_t * cnt, const int n_kv_max, const int n_split, float * parts, float2 * meta) {
    const ggml_type tk = dst->src[1]->type;
    const ggml_type tv = dst->src[2]->type;
    if (tk == GGML_TYPE_F16) {
        fs_launch_G<D, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst, G, idx, cnt, n_kv_max, n_split, parts, meta);
    } else if (tv == GGML_TYPE_Q8_0) {
        fs_launch_G<D, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst, G, idx, cnt, n_kv_max, n_split, parts, meta);
    } else {
        fs_launch_G<D, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0>(ctx, dst, G, idx, cnt, n_kv_max, n_split, parts, meta);
    }
}

void ggml_cuda_flash_attn_ext_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * cells = dst->src[GGML_FA_SRC_CELLS];

    const int D        = Q->ne[0];
    const int n_q      = Q->ne[1];
    const int n_head   = Q->ne[2];
    const int n_seq    = Q->ne[3];
    const int n_rows   = n_q*n_seq;
    // the lists' row stride: the compacted mask rows are at most K/V long
    const int n_kv_max = cells ? cells->ne[0] : std::min<int64_t>(ggml_get_op_params_i32(dst, 4), K->ne[1]);
    const int G        = n_head/K->ne[2];

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> idx_alloc(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> cnt(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> chunk_cnt(ctx.pool());
    const int32_t * idx_ptr;
    if (cells) {
        idx_ptr = (const int32_t *) cells->data;
        fs_list_count<<<n_rows, 256, 0, stream>>>(idx_ptr, cnt.ptr, n_kv_max);
    } else {
        const int n_chunks = (mask->ne[0] + FS_CHUNK - 1)/FS_CHUNK;
        idx_alloc.alloc((size_t) n_rows*n_kv_max);
        chunk_cnt.alloc((size_t) n_rows*n_chunks);
        idx_ptr = idx_alloc.ptr;

        int32_t * idx = idx_alloc.ptr;
        const dim3 grid(n_chunks, n_q, n_seq);
        const int64_t s31 = mask->nb[1]/sizeof(half);
        const int64_t s33 = mask->nb[3]/sizeof(half);
        fs_mask_count<<<grid, 256, 0, stream>>>((const half *) mask->data, chunk_cnt.ptr, mask->ne[0], n_q, mask->ne[3], s31, s33);
        fs_mask_write<<<grid, 256, 0, stream>>>((const half *) mask->data, chunk_cnt.ptr, idx, cnt.ptr, mask->ne[0], n_q,
            mask->ne[3], s31, s33, n_kv_max);
    }

    // about 2 blocks per CU, at least two staging steps per split
    const int nsm     = ggml_cuda_info().devices[ctx.device].nsm;
    const int blocks  = K->ne[2]*n_rows;
    const int n_kv_split = std::min<int64_t>(n_kv_max, K->ne[1]);
    // a prefill has a row per block: one split, so that each row's sum order is fixed
    const int n_split = n_q > FS_MAX_Q ? 1 :
        std::max(1, std::min((2*nsm + blocks - 1)/blocks, (n_kv_split + 2*FS_ROWS - 1)/(2*FS_ROWS)));

    ggml_cuda_pool_alloc<float>  parts(ctx.pool());
    ggml_cuda_pool_alloc<float2> meta(ctx.pool());
    if (n_split > 1) {
        parts.alloc((size_t) n_rows*n_head*n_split*D);
        meta.alloc((size_t) n_rows*n_head*n_split);
    }

    switch (D) {
        case 128: fs_launch_D<128>(ctx, dst, G, idx_ptr, cnt.ptr, n_kv_max, n_split, parts.ptr, meta.ptr); break;
        case 256: fs_launch_D<256>(ctx, dst, G, idx_ptr, cnt.ptr, n_kv_max, n_split, parts.ptr, meta.ptr); break;
        default: GGML_ABORT("fatal error");
    }

    if (n_split > 1) {
        const dim3 grid(n_q, n_head, n_seq);
        const size_t shared = 2*n_split*sizeof(float);
        if (D == 128) {
            fs_combine<128><<<grid, 128, shared, stream>>>(parts.ptr, meta.ptr, (float *) dst->data, n_split);
        } else {
            fs_combine<256><<<grid, 256, shared, stream>>>(parts.ptr, meta.ptr, (float *) dst->data, n_split);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
