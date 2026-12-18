#pragma once

// RDNA4 FP16 WMMA GEMM shared by the EXL3 projections (with their output rotation) and F16 matrix multiplication.

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"

#ifdef GGML_USE_HIP
// 128-point Hadamard transform of v[j] = element j * 32 + lane, without normalization.
static __device__ __forceinline__ void ggml_cuda_hadamard128(float v[4], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor(v[j], h, 32);
            v[j] = (lane & h) ? other - v[j] : v[j] + other;
        }
    }
#pragma unroll
    for (int h = 1; h < 4; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; j += 2 * h) {
#pragma unroll
            for (int z = 0; z < h; ++z) {
                const float x = v[j + z], y = v[j + z + h];
                v[j + z] = x + y;
                v[j + z + h] = x - y;
            }
        }
    }
}

// Y = X W^T for FP16 X [m][k] and FP16 W [n_cols][k], k contiguous, with FP32 accumulation on RDNA4 WMMA. With
// rotate (EXL3: X holds rotated rows, W a decoded column chunk) the epilogue applies the output rotation and svh scale
// of each 128-column group: dst[row][n0 + col]; without it, it stores dst[row][col] for col < n. A block computes
// BM x 128 in 4 waves of BM / 2 x 64; both operands go through double-buffered LDS, the next K step loaded into
// registers during the current step's math, one barrier per step of 32.
// On gfx1201 this runs at about 100 TFLOPS for 4096 x 12288 x 2560, hipBLASLt's FP16 GEMM at about 145. Thread traces
// put the difference in instruction scheduling (LDS fragment and global load waits), not in tiling or occupancy.
// The routed EXL3 GEMM (exl3.cu) shares the tiling and epilogue but decodes its W tiles itself.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define GGML_CUDA_GEMM_WMMA 1
#endif
typedef _Float16 gemm_wmma_half8 __attribute__((ext_vector_type(8)));
typedef float gemm_wmma_float8 __attribute__((ext_vector_type(8)));
typedef float gemm_wmma_float4 __attribute__((ext_vector_type(4)));

#ifdef GGML_CUDA_GEMM_WMMA
// Raw buffer loads take a scalar base and a 32-bit per-lane offset, so a fragment address costs one VGPR.
static __device__ __forceinline__ __amdgpu_buffer_rsrc_t gemm_wmma_rsrc(const void * p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *) p, (short) 0, (int) bytes, 0x31004000);
}
// Orders LDS only: a full __syncthreads also invalidates the vector caches on every K step.
static __device__ __forceinline__ void gemm_wmma_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
static __device__ __forceinline__ gemm_wmma_half8 gemm_wmma_load16(__amdgpu_buffer_rsrc_t r, uint32_t voffset, uint32_t soffset) {
    return __builtin_bit_cast(gemm_wmma_half8, __builtin_amdgcn_raw_buffer_load_b128(r, (int) voffset, (int) soffset, 0));
}
static __device__ __forceinline__ gemm_wmma_float8 gemm_wmma_load32(__amdgpu_buffer_rsrc_t r, uint32_t voffset, uint32_t soffset) {
    const gemm_wmma_float4 lo = __builtin_bit_cast(gemm_wmma_float4, __builtin_amdgcn_raw_buffer_load_b128(r, (int) voffset, (int) soffset, 0));
    const gemm_wmma_float4 hi = __builtin_bit_cast(gemm_wmma_float4, __builtin_amdgcn_raw_buffer_load_b128(r, (int) voffset + 16, (int) soffset, 0));
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}
#endif

namespace gemm_wmma {
constexpr int BN = 128, BK = 32, LDK = BK + 8, LDY = BN + 4, THREADS = 128;
constexpr int WN = 64, WAVES_N = BN / WN;
constexpr int B_PIECES = BN * BK / 8 / THREADS; // 8-half pieces of W per thread and K step
constexpr int YROWS = 32; // output rows rotated per epilogue phase
constexpr int GROUP_M = 8; // row blocks per launch-order group
static_assert(BN == 128, "the epilogue rotates one 128-column group per block");
}

// Modes of gemm_f16_wmma_tile for the hyper-connection mix of qwen4exp (hc = 4 streams of n_embd; fusion-rdna4.cuh):
//   HC_MIX: the up projection of the mix fused with dsv4_hc_pre (gated): column block cb holds features
//           s * n_embd + cb * 32 + 0..31 of the 4 streams s, and the epilogue writes the mixed row
//           mixed[row][i] = mix_scale * sum_s xn[row][s * n_embd + i] * sigmoid(gate[row][s * n_embd + i]) in place of
//           the gate
enum { GEMM_WMMA_PLAIN, GEMM_WMMA_HC_MIX };

struct gemm_wmma_hc_args {
    const float * xn    = nullptr;
    float * mixed       = nullptr;
    int64_t mixed_nb1   = 0; // floats per mixed row
    float mix_scale     = 1.0f;
    int n_embd          = 0;
};

#ifdef GGML_CUDA_GEMM_WMMA
// two X stages during the K loop, then one wave row of the output tile at a time for the rotation
template<int BM>
constexpr int gemm_wmma_smem() {
    using namespace gemm_wmma;
    return std::max(2 * (BM + BN) * LDK * 2, YROWS * LDY * 4);
}

// Stores the accumulators of a BM x 128 tile: rows row0.. (of m) of columns col0.. With rotate, applies the output
// rotation and svh scale of the 128-column group and stores dst[row][n0 + col]; routed rows go to dst row perm[row].
// With NT threads of 4 or 8 waves, a wave holds WM = BM / (NT / 32 / WAVES_N) rows.
// With half_out (routed only) dst holds FP16 rows, clamped to the FP16 range.
template<int BM, bool routed, bool rotate, int NT = gemm_wmma::THREADS, bool half_out = false>
static __device__ __forceinline__ void gemm_wmma_epilogue(char * smem,
                                                          gemm_wmma_float8 (&acc)[BM / (NT / 32 / gemm_wmma::WAVES_N) / 16][gemm_wmma::WN / 16],
                                                          const half * __restrict__ svh, float * __restrict__ dst,
                                                          const int32_t * __restrict__ perm, int m, int n, int n0, int row0,
                                                          int col0) {
    using namespace gemm_wmma;
    constexpr int WM = BM / (NT / 32 / WAVES_N);
    float * ys = (float *) smem;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WAVES_N, wn = warp % WAVES_N;
    // a lane holds column wn * WN + j * 16 + lane % 16 of rows wm * WM + i * 16 + 8 * (lane / 16) + 0..7
    if constexpr (!rotate) {
#pragma unroll
        for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
            for (int j = 0; j < WN / 16; ++j) {
                const int col = col0 + wn * WN + j * 16 + lane % 16;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = row0 + wm * WM + i * 16 + 8 * (lane / 16) + v;
                    if (row < m && col < n) {
                        dst[size_t(routed ? perm[row] : row) * n + col] = acc[i][j][v];
                    }
                }
            }
        }
        return;
    }
    // each phase stages the 32 rows of fragments i = 2 * ih, 2 * ih + 1 of one wave row and rotates them; phases past
    // the last row are skipped
    for (int part = 0; part < BM / YROWS && row0 + part * YROWS < m; ++part) {
        const int pwm = part / (WM / YROWS), ih = part % (WM / YROWS);
        if (wm == pwm) {
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
                if (i / (YROWS / 16) != ih) { continue; }
#pragma unroll
                for (int j = 0; j < WN / 16; ++j) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        ys[((i % (YROWS / 16)) * 16 + 8 * (lane / 16) + v) * LDY + wn * WN + j * 16 + lane % 16] = acc[i][j][v];
                    }
                }
            }
        }
        gemm_wmma_lds_barrier();
        for (int r = warp; r < YROWS; r += NT / 32) {
            const int row = row0 + part * YROWS + r;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { v[j] = ys[r * LDY + j * 32 + lane]; }
            ggml_cuda_hadamard128(v, lane);
            if (row < m) {
                const size_t out = routed ? perm[row] : row;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = n0 + col0 + j * 32 + lane;
                    const float value = v[j] * 0.08838834764831844f * __half2float(svh[col]);
                    if constexpr (half_out) {
                        ((half *) dst)[out * n + col] = __float2half(fminf(fmaxf(value, -65504.0f), 65504.0f));
                    } else {
                        dst[out * n + col] = value;
                    }
                }
            }
        }
        gemm_wmma_lds_barrier();
    }
}

// The HC_MIX epilogue of a BM x 128 tile of gates (column block cb): stages 32 rows at a time in LDS, then a lane per
// output column sums the 4 streams in dsv4_hc_pre's order and with its expressions, so the mixed row is bit-identical.
template<int BM, int NT = gemm_wmma::THREADS>
static __device__ __forceinline__ void gemm_wmma_epilogue_hc_mix(char * smem,
                                                                 gemm_wmma_float8 (&acc)[BM / (NT / 32 / gemm_wmma::WAVES_N) / 16][gemm_wmma::WN / 16],
                                                                 const gemm_wmma_hc_args & hc, int m, int row0, int cb) {
    using namespace gemm_wmma;
    constexpr int WM = BM / (NT / 32 / WAVES_N);
    float * ys = (float *) smem;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WAVES_N, wn = warp % WAVES_N;
    const int i0 = cb * 32 + lane;
    for (int part = 0; part < BM / YROWS && row0 + part * YROWS < m; ++part) {
        const int pwm = part / (WM / YROWS), ih = part % (WM / YROWS);
        if (wm == pwm) {
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
                if (i / (YROWS / 16) != ih) { continue; }
#pragma unroll
                for (int j = 0; j < WN / 16; ++j) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        ys[((i % (YROWS / 16)) * 16 + 8 * (lane / 16) + v) * LDY + wn * WN + j * 16 + lane % 16] = acc[i][j][v];
                    }
                }
            }
        }
        gemm_wmma_lds_barrier();
        for (int r = warp; r < YROWS; r += NT / 32) {
            const int row = row0 + part * YROWS + r;
            if (row >= m) { continue; }
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int64_t f = (int64_t(row) * 4 + s) * hc.n_embd + i0;
                const float xv = hc.xn[f];
                const float wv = 1.0f / (1.0f + expf(-ys[r * LDY + s * 32 + lane]));
                sum += xv * wv;
            }
            hc.mixed[int64_t(row) * hc.mixed_nb1 + i0] = hc.mix_scale * sum;
        }
        gemm_wmma_lds_barrier();
    }
}

// One output tile, rows row0.. (of m) and columns col0.. (of n_cb blocks); vb staggers its K order.
template<int BM, bool rotate, typename TX, int MODE = GEMM_WMMA_PLAIN>
static __device__ __forceinline__ void gemm_f16_wmma_tile(char * smem, const TX * __restrict__ x, const half * __restrict__ w,
                                                          const half * __restrict__ svh, float * __restrict__ dst, int m,
                                                          int n, int k, int n0, int row0, int col0, int n_cb, int vb,
                                                          const gemm_wmma_hc_args & hc = {}) {
    using namespace gemm_wmma;
    constexpr int WM = BM / (THREADS / 32 / WAVES_N);
    constexpr int A_PIECES = BM * BK / 8 / THREADS; // and of X
    constexpr int STAGE = (BM + BN) * LDK;          // halves per LDS stage
    static_assert(WM % YROWS == 0, "an epilogue phase covers part of one wave row");
    static_assert(MODE == GEMM_WMMA_PLAIN || (!rotate && sizeof(TX) == 4), "the hyper-connection modes take FP32 X");
    _Float16 * stages = (_Float16 *) smem;

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WAVES_N, wn = warp % WAVES_N;

    gemm_wmma_float8 acc[WM / 16][WN / 16];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
        for (int j = 0; j < WN / 16; ++j) { acc[i][j] = gemm_wmma_float8{0, 0, 0, 0, 0, 0, 0, 0}; }
    }

    // byte offsets: per lane and piece fixed for the whole loop, the K position goes in the scalar offset
    // without rotate, W rows from n up to the last column block are out of bounds and read as zeros
    constexpr int XS = sizeof(TX); // bytes per X element
    const __amdgpu_buffer_rsrc_t xr = gemm_wmma_rsrc(x, uint32_t(m) * k * XS);
    const __amdgpu_buffer_rsrc_t wr = gemm_wmma_rsrc(w, uint32_t(rotate ? n_cb * BN : n) * k * 2);
    uint32_t xo[A_PIECES], wo[B_PIECES];
#pragma unroll
    for (int p = 0; p < A_PIECES; ++p) {
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;
        // rows past m read row m - 1: an output row depends only on its own input row and is not written
        xo[p] = (uint32_t(min(row0 + r, m - 1)) * k + c) * XS;
    }
#pragma unroll
    for (int p = 0; p < B_PIECES; ++p) {
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;
        // HC_MIX: tile row r is feature r % 32 of the column block's 32 in stream r / 32
        const int col = MODE == GEMM_WMMA_HC_MIX ? (r / 32) * hc.n_embd + (col0 / BN) * 32 + r % 32 : col0 + r;
        wo[p] = (uint32_t(col) * k + c) * 2;
    }

    gemm_wmma_half8 ra[A_PIECES], rb[B_PIECES];
    gemm_wmma_float8 raf[A_PIECES]; // FP32 X, converted when stored
    const int kstart = (vb % 32) * 128 % k;


// staggered K: tile vb runs k from (vb % 32) * 128 and wraps, so blocks with different vb do not read the same
// addresses (and memory channels) in lockstep; only the accumulation order changes
#define GW_KP(K0) ((K0) + kstart < k ? (K0) + kstart : (K0) + kstart - k)
#define GW_LOAD(K0)                                                                                      \
    {                                                                                                      \
        const int kp = GW_KP(K0);                                                                        \
        _Pragma("unroll") for (int p = 0; p < A_PIECES; ++p) {                                             \
            if constexpr (XS == 4) { raf[p] = gemm_wmma_load32(xr, xo[p], kp * 4); }                       \
            else { ra[p] = gemm_wmma_load16(xr, xo[p], kp * 2); }                                          \
        }                                                                                                  \
        _Pragma("unroll") for (int p = 0; p < B_PIECES; ++p) { rb[p] = gemm_wmma_load16(wr, wo[p], kp * 2); }   \
    }
#define GW_STORE(STAGE_PTR)                                                                              \
    _Pragma("unroll") for (int p = 0; p < A_PIECES; ++p) {                                                 \
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;                   \
        if constexpr (XS == 4) { ra[p] = __builtin_convertvector(raf[p], gemm_wmma_half8); }               \
        *(gemm_wmma_half8 *) ((STAGE_PTR) + r * LDK + c) = ra[p];                                               \
    }                                                                                                      \
    _Pragma("unroll") for (int p = 0; p < B_PIECES; ++p) {                                                 \
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;                   \
        *(gemm_wmma_half8 *) ((STAGE_PTR) + (BM + r) * LDK + c) = rb[p];                                        \
    }
// one K step on stage CUR, prefetching the next step into registers and then into the other stage, which was last
// read before the previous barrier. The prefetch is unconditional: past the end, buffer loads return zeros and the
// stage written is not read again.
#define GW_STEP(K0, CUR)                                                                                 \
    {                                                                                                      \
        GW_LOAD((K0) + BK);                                                                              \
        const _Float16 * as = stages + (CUR) * STAGE + (wm * WM + lane % 16) * LDK + 8 * (lane / 16);      \
        const _Float16 * bs = stages + (CUR) * STAGE + (BM + wn * WN + lane % 16) * LDK + 8 * (lane / 16); \
        _Pragma("unroll") for (int kk = 0; kk < BK / 16; ++kk) {                                           \
            gemm_wmma_half8 b[WN / 16];                                                                         \
            _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) { b[j] = *(const gemm_wmma_half8 *) (bs + j * 16 * LDK + kk * 16); } \
            _Pragma("unroll") for (int i = 0; i < WM / 16; ++i) {                                          \
                const gemm_wmma_half8 a = *(const gemm_wmma_half8 *) (as + i * 16 * LDK + kk * 16);                  \
                _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) {                                      \
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[j], acc[i][j]);      \
                }                                                                                          \
            }                                                                                              \
        }                                                                                                  \
        /* keep the math between the prefetch loads and their stores: the compiler would otherwise wait for */ \
        /* the loads at once and sink the register-only WMMAs past the barrier */                           \
        __builtin_amdgcn_sched_barrier(0);                                                                 \
        GW_STORE(stages + ((CUR) ^ 1) * STAGE);                                                          \
        gemm_wmma_lds_barrier();                                                                                \
    }

    GW_LOAD(0);
    GW_STORE(stages);
    gemm_wmma_lds_barrier();
    // k is a multiple of 128, so the steps come in pairs
    for (int k0 = 0; k0 < k; k0 += 2 * BK) {
        GW_STEP(k0, 0);
        GW_STEP(k0 + BK, 1);
    }
#undef GW_STEP
#undef GW_STORE
#undef GW_LOAD
#undef GW_KP

    if constexpr (MODE == GEMM_WMMA_HC_MIX) {
        gemm_wmma_epilogue_hc_mix<BM>(smem, acc, hc, m, row0, col0 / BN);
    } else {
        gemm_wmma_epilogue<BM, false, rotate>(smem, acc, svh, dst, nullptr, m, n, n0, row0, col0);
    }
}
#endif // GGML_CUDA_GEMM_WMMA

#ifdef GGML_CUDA_GEMM_WMMA
// gemm_f16_wmma_tile with FP16 X loaded from global memory straight into registers in the matrix instructions' layout
// (hipBLASLt's direct-to-VGPR operand); only W goes through LDS. A wave loads its own 64 rows, so the two waves of a row
// block both read them (the second from the caches). X is loaded one step ahead into the other register set, W into
// registers and then the other LDS stage, as in gemm_f16_wmma_tile.
template<int BM>
static __device__ __forceinline__ void gemm_f16_wmma_dtv_tile(char * smem, const half * __restrict__ x, const half * __restrict__ w,
                                                              const half * __restrict__ svh, float * __restrict__ dst, int m,
                                                              int n, int k, int n0, int row0, int col0, int n_cb, int vb) {
    using namespace gemm_wmma;
    constexpr int WM = BM / (THREADS / 32 / WAVES_N);
    constexpr int STAGE = BN * LDK; // halves per LDS stage (W only)
    _Float16 * stages = (_Float16 *) smem;

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WAVES_N, wn = warp % WAVES_N;

    gemm_wmma_float8 acc[WM / 16][WN / 16];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
        for (int j = 0; j < WN / 16; ++j) { acc[i][j] = gemm_wmma_float8{0, 0, 0, 0, 0, 0, 0, 0}; }
    }

    const __amdgpu_buffer_rsrc_t xr = gemm_wmma_rsrc(x, uint32_t(m) * k * 2);
    const __amdgpu_buffer_rsrc_t wr = gemm_wmma_rsrc(w, uint32_t(n_cb * BN) * k * 2);
    // a lane holds row lane % 16 of each 16-row fragment, K 8 * (lane / 16).. of each 16-K half step; rows past m read
    // row m - 1
    uint32_t xo[WM / 16], wo[B_PIECES];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
        xo[i] = (uint32_t(min(row0 + wm * WM + i * 16 + lane % 16, m - 1)) * k + 8 * (lane / 16)) * 2;
    }
#pragma unroll
    for (int p = 0; p < B_PIECES; ++p) {
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;
        wo[p] = (uint32_t(col0 + r) * k + c) * 2;
    }
    gemm_wmma_half8 xa[2][WM / 16][BK / 16], rb[B_PIECES];
    const int kstart = (vb % 32) * 128 % k;

#define GD_KP(K0) ((K0) + kstart < k ? (K0) + kstart : (K0) + kstart - k)
#define GD_LOAD_X(K0, BUF)                                                                                                  \
    {                                                                                                                       \
        const int kp = GD_KP(K0);                                                                                           \
        _Pragma("unroll") for (int i = 0; i < WM / 16; ++i) {                                                               \
            _Pragma("unroll") for (int kk = 0; kk < BK / 16; ++kk) { xa[BUF][i][kk] = gemm_wmma_load16(xr, xo[i], (kp + kk * 16) * 2); } \
        }                                                                                                                   \
    }
#define GD_LOAD_W(K0)                                                                                                       \
    {                                                                                                                       \
        const int kp = GD_KP(K0);                                                                                           \
        _Pragma("unroll") for (int p = 0; p < B_PIECES; ++p) { rb[p] = gemm_wmma_load16(wr, wo[p], kp * 2); }               \
    }
#define GD_STORE_W(STAGE_PTR)                                                                                               \
    _Pragma("unroll") for (int p = 0; p < B_PIECES; ++p) {                                                                  \
        const int idx = tid + p * THREADS, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;                                    \
        *(gemm_wmma_half8 *) ((STAGE_PTR) + r * LDK + c) = rb[p];                                                           \
    }
#define GD_STEP(K0, CUR)                                                                                                    \
    {                                                                                                                       \
        GD_LOAD_X((K0) + BK, (CUR) ^ 1);                                                                                    \
        GD_LOAD_W((K0) + BK);                                                                                               \
        const _Float16 * bs = stages + (CUR) * STAGE + (wn * WN + lane % 16) * LDK + 8 * (lane / 16);                       \
        _Pragma("unroll") for (int kk = 0; kk < BK / 16; ++kk) {                                                            \
            gemm_wmma_half8 b[WN / 16];                                                                                     \
            _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) { b[j] = *(const gemm_wmma_half8 *) (bs + j * 16 * LDK + kk * 16); } \
            _Pragma("unroll") for (int i = 0; i < WM / 16; ++i) {                                                           \
                _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) {                                                       \
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa[CUR][i][kk], b[j], acc[i][j]);          \
                }                                                                                                           \
            }                                                                                                               \
        }                                                                                                                   \
        __builtin_amdgcn_sched_barrier(0);                                                                                  \
        GD_STORE_W(stages + ((CUR) ^ 1) * STAGE);                                                                           \
        gemm_wmma_lds_barrier();                                                                                            \
    }

    GD_LOAD_X(0, 0);
    GD_LOAD_W(0);
    GD_STORE_W(stages);
    gemm_wmma_lds_barrier();
    for (int k0 = 0; k0 < k; k0 += 2 * BK) {
        GD_STEP(k0, 0);
        GD_STEP(k0 + BK, 1);
    }
#undef GD_STEP
#undef GD_STORE_W
#undef GD_LOAD_W
#undef GD_LOAD_X
#undef GD_KP

    gemm_wmma_epilogue<BM, false, true>(smem, acc, svh, dst, nullptr, m, n, n0, row0, col0);
}
#endif // GGML_CUDA_GEMM_WMMA

// gemm_f16_wmma (rotate, FP16 X) on gemm_f16_wmma_dtv_tile
template<int BM>
__launch_bounds__(gemm_wmma::THREADS)
static __global__ void gemm_f16_wmma_dtv(const half * __restrict__ x, const half * __restrict__ w, const half * __restrict__ svh,
                                         float * __restrict__ dst, int m, int n, int k, int n0) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[std::max(2 * BN * LDK * 2, YROWS * LDY * 4)];
    const int n_rb = (m + BM - 1) / BM, n_cb = gridDim.x / n_rb;
    const int group = blockIdx.x / (GROUP_M * n_cb), first = group * GROUP_M, size = min(n_rb - first, GROUP_M);
    const int row_block = first + (blockIdx.x % (GROUP_M * n_cb)) % size, col_block = (blockIdx.x % (GROUP_M * n_cb)) / size;
    gemm_f16_wmma_dtv_tile<BM>(smem, x, w, svh, dst, m, n, k, n0, row_block * BM, col_block * BN, n_cb, row_block);
#else
    GGML_UNUSED_VARS(x, w, svh, dst, m, n, k, n0);
    NO_DEVICE_CODE;
#endif
}

// gemm_f16_wmma for FP32 X in a hyper-connection mode (GEMM_WMMA_HC_MIX), same block order
template<int BM, int MODE>
__launch_bounds__(gemm_wmma::THREADS)
static __global__ void gemm_f16_wmma_hc(const float * __restrict__ x, const half * __restrict__ w, float * __restrict__ dst,
                                        int m, int n, int k, const gemm_wmma_hc_args hc) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[gemm_wmma_smem<BM>()];
    const int n_rb = (m + BM - 1) / BM, n_cb = gridDim.x / n_rb;
    const int group = blockIdx.x / (GROUP_M * n_cb), first = group * GROUP_M, size = min(n_rb - first, GROUP_M);
    const int row_block = first + (blockIdx.x % (GROUP_M * n_cb)) % size, col_block = (blockIdx.x % (GROUP_M * n_cb)) / size;
    gemm_f16_wmma_tile<BM, false, float, MODE>(smem, x, w, nullptr, dst, m, n, k, 0, row_block * BM, col_block * BN, n_cb,
                                               row_block, hc);
#else
    GGML_UNUSED_VARS(x, w, dst, m, n, k, hc);
    NO_DEVICE_CODE;
#endif
}

// X is FP16, or FP32 (TX = float) converted to FP16 on its way to LDS.
template<int BM, bool rotate, typename TX = half>
__launch_bounds__(gemm_wmma::THREADS)
static __global__ void gemm_f16_wmma(const TX * __restrict__ x, const half * __restrict__ w, const half * __restrict__ svh,
                                     float * __restrict__ dst, int m, int n, int k, int n0) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[gemm_wmma_smem<BM>()];
    // grouped order: consecutive blocks walk GROUP_M row blocks down one column strip, so the blocks in flight share
    // a few W strips and X row blocks in L2 instead of sweeping every W strip for each row block
    const int n_rb = (m + BM - 1) / BM, n_cb = gridDim.x / n_rb;
    const int group = blockIdx.x / (GROUP_M * n_cb), first = group * GROUP_M, size = min(n_rb - first, GROUP_M);
    const int row_block = first + (blockIdx.x % (GROUP_M * n_cb)) % size, col_block = (blockIdx.x % (GROUP_M * n_cb)) / size;
    // staggered by row block: the column blocks of a row block read its X rows in step and share them in the caches,
    // which matters for narrow outputs of long K (hyper-connection 10240 -> 320 of 4096 rows: 656 -> 458 us)
    gemm_f16_wmma_tile<BM, rotate, TX>(smem, x, w, svh, dst, m, n, k, n0, row_block * BM, col_block * BN, n_cb, row_block);
#else
    GGML_UNUSED_VARS(x, w, svh, dst, m, n, k, n0);
    NO_DEVICE_CODE;
#endif
}
#endif // GGML_USE_HIP
