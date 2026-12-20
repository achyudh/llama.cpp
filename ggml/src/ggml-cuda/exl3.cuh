#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "ggml-exl3.h"

bool ggml_cuda_supports_exl3(const ggml_tensor * op, int cc);
void ggml_cuda_op_mul_mat_exl3(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// two dense 1-5 row projections of the same input in one grouped launch sequence; false (nothing done) if they do not
// qualify
bool ggml_cuda_op_exl3_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);
// two dense EXL3 projections above 8 rows of one input with one input pass (false: they do not qualify, nothing done)
bool ggml_cuda_op_exl3_dense_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);
// an EXL3 projection above 8 rows whose input is the SwiGLU glu (split, or the two halves of one tensor), computed in
// its input transform; false (nothing done) if they do not qualify
bool ggml_cuda_op_mul_mat_exl3_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * glu);
// a dense EXL3 projection above 8 rows whose input is mul = x * sigmoid(unary->src[0]), computed in its input transform
bool ggml_cuda_op_mul_mat_exl3_sigmoid_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * unary,
                                            const ggml_tensor * mul);

#ifdef GGML_USE_HIP
void ggml_cuda_exl3_stream_copy(ggml_backend_cuda_context & ctx, const ggml_tensor * table,
        const ggml_exl3_stream_group & group, int blocks);

// GGML_EXL3_F32_ROWS decodes a dense bank once for all rows; routed banks use GGML_EXL3_F32_FRAGMENT.
enum ggml_cuda_exl3_mode { GGML_EXL3_F32, GGML_EXL3_F16_DOT, GGML_EXL3_F32_FRAGMENT, GGML_EXL3_F32_ROWS };
enum ggml_cuda_exl3_stage { GGML_EXL3_INPUT, GGML_EXL3_MATRIX, GGML_EXL3_OUTPUT, GGML_EXL3_ALL };

struct ggml_cuda_exl3_args {
    const uint32_t * packed;
    const half * suh;
    const half * svh;
    const float * x;
    const int32_t * ids;
    float * dst;
    void * xh;
    float * yh;
    int k, n, experts, assignments, used, input_slots, bits_x2;
    const int32_t * perm; // input transform only: row i of xh takes assignment perm[i]
    // cache slots: expert e reads its packed weights, suh and svh at the addresses slots[e*slot_stride + 0..2]
    const int64_t * slots = nullptr;
    int slot_stride = 0;
    const int64_t * fills = nullptr;
    int fill_stride = 0;
    // SwiGLU input transforms only: the elements between the rows of x and of the up input (0: k)
    int64_t x_stride = 0;
};

// Internal launch interface shared with the projection benchmark. Scratch is supplied by the caller.
GGML_BACKEND_API void ggml_cuda_exl3_launch(const ggml_cuda_exl3_args & args, ggml_cuda_exl3_mode mode,
                                           ggml_cuda_exl3_stage stage, cudaStream_t stream);
GGML_BACKEND_API void ggml_cuda_exl3_pair_launch(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b,
                                               ggml_cuda_exl3_stage stage, cudaStream_t stream);

// 1024 + the byte sum of the hashed state is below 2048, so its FP16 bits are 0x6400 | sum; the FP32 FMA of the
// reference is exact for these operands, so one FP16 FMA rounds to the same value.
static __device__ __forceinline__ uint32_t ggml_cuda_exl3_mul1_bits(uint16_t state) {
    const uint32_t p = uint32_t(state) * 0x83dcd12du;
    return __builtin_amdgcn_udot4(p, 0x01010101u, 0x6400u, false);
}

static __device__ __forceinline__ half ggml_cuda_exl3_mul1(uint16_t state) {
    return __hfma(__ushort_as_half(uint16_t(ggml_cuda_exl3_mul1_bits(state))), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

static __device__ __forceinline__ half2 ggml_cuda_exl3_mul1x2(uint16_t s0, uint16_t s1) {
    const uint32_t bits = ggml_cuda_exl3_mul1_bits(s0) | (ggml_cuda_exl3_mul1_bits(s1) << 16);
    const half2 scale = __half2half2(__ushort_as_half(0x1eee)), bias = __half2half2(__ushort_as_half(0xc931));
    return __hfma2(*(const half2 *) &bits, scale, bias);
}

template<int bits_x2>
static __device__ __forceinline__ half ggml_cuda_exl3_weight(const uint32_t * tile, int i) {
    constexpr int words = 4 * bits_x2;
    constexpr int ring = words * 32;
    const int start = (((i + 1) * bits_x2 / 2) + ring - 16) % ring;
    const int word = start / 32;
    const uint64_t pair = (uint64_t(tile[word]) << 32) | tile[(word + 1) % words];
    return ggml_cuda_exl3_mul1(uint16_t(pair >> (48 - (start & 31))));
}

// Four adjacent K3.5/K4 state windows fit in 32 bits. Adapted from ExLlamaV3 dq8_half/dq8.
// Copyright (c) 2025 Turboderp. See licenses/LICENSE-exllamav3.
// The lane's eight weights as pairs w[j] = (2j, 2j + 1). With shuffle, tile points to this lane's packed word.
template<int bits_x2, bool pair = false, bool shuffle = false>
static __device__ __forceinline__ void ggml_cuda_exl3_fragment2(const uint32_t * tile, int lane, half2 w[4]) {
    static_assert(!shuffle || bits_x2 == 7 || bits_x2 == 8, "wave words require K3.5/K4");
    if constexpr (bits_x2 == 7 || bits_x2 == 8) {
        constexpr int words = 4 * bits_x2;
        constexpr int span = bits_x2 == 7 ? 27 : 28;
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            const int end = (lane * 8 + group * 4 + 4) * bits_x2 / 2;
            const int start = end - span;
            const int lo = (start < 0 ? start + words * 32 : start) / 32;
            const int hi = (end - 1) / 32;
            const int shift = (hi + 1) * 32 - end;
            uint32_t lower, upper;
            if constexpr (shuffle) {
                lower = __shfl(tile[0], lo, 32);
                upper = __shfl(tile[0], hi, 32);
            } else {
                lower = tile[lo];
                upper = tile[hi];
            }
            const uint32_t window = uint32_t(((uint64_t(lower) << 32) | upper) >> shift);
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const int d0 = (4 * bits_x2 / 2) - ((j + 1) * bits_x2 / 2), d1 = (4 * bits_x2 / 2) - ((j + 2) * bits_x2 / 2);
                w[group * 2 + j / 2] = ggml_cuda_exl3_mul1x2(uint16_t(window >> d0), uint16_t(window >> d1));
            }
        }
    } else if constexpr ((bits_x2 == 10 || bits_x2 == 12 || bits_x2 == 14 || bits_x2 == 16) && pair) {
        // Two adjacent K5/K6/K7/K8 windows span 21/22/23/24 bits, so one word pair supplies both states.
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            constexpr int words = 4*bits_x2, step = bits_x2/2;
            const int end = (lane*8 + j + 2)*step;
            const int start = end - (16 + step);
            const int lo = (start < 0 ? start + words*32 : start)/32;
            const int hi = (end - 1)/32;
            const int shift = (hi + 1)*32 - end;
            const uint32_t window = uint32_t(((uint64_t(tile[lo]) << 32) | tile[hi]) >> shift);
            w[j/2] = ggml_cuda_exl3_mul1x2(uint16_t(window >> step), uint16_t(window));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            w[j / 2] = __halves2half2(ggml_cuda_exl3_weight<bits_x2>(tile, lane * 8 + j), ggml_cuda_exl3_weight<bits_x2>(tile, lane * 8 + j + 1));
        }
    }
}

template<int bits_x2, bool pair = false>
static __device__ __forceinline__ void ggml_cuda_exl3_fragment(const uint32_t * tile, int lane, half w[8]) {
    half2 w2[4];
    ggml_cuda_exl3_fragment2<bits_x2, pair>(tile, lane, w2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        w[2 * j] = __low2half(w2[j]);
        w[2 * j + 1] = __high2half(w2[j]);
    }
}

template<int bits_x2>
static __device__ __forceinline__ void ggml_cuda_exl3_fragment_fill(const uint32_t * tile, int lane, half w[8], uint32_t * dst) {
    static_assert(bits_x2 == 7 || bits_x2 == 8 || bits_x2 == 10 || bits_x2 == 12 || bits_x2 == 14 || bits_x2 == 16,
                  "read-through supports K3.5/K4/K5/K6/K7/K8");
    if constexpr (bits_x2 > 8) {
        // a K5..K8 tile is more words than a wave has lanes: each lane copies every 32nd word, and the weights are
        // decoded from the source tile with the paired decoder
        if (dst) {
            for (int i = lane; i < 4*bits_x2; i += 32) { dst[i] = tile[i]; }
        }
        ggml_cuda_exl3_fragment<bits_x2, true>(tile, lane, w);
        return;
    }
    constexpr int words = 4*bits_x2, span = bits_x2 == 7 ? 27 : 28;
    const uint32_t word = lane < words ? tile[lane] : 0;
    if (dst && lane < words) { dst[lane] = word; }
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int end = (lane*8 + group*4 + 4)*bits_x2/2, start = end - span;
        const int lo = (start < 0 ? start + words*32 : start)/32, hi = (end - 1)/32, shift = (hi + 1)*32 - end;
        const uint32_t lower = __shfl(word, lo, 32), upper = __shfl(word, hi, 32);
        const uint32_t window = uint32_t(((uint64_t(lower) << 32) | upper) >> shift);
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int d0 = 4*bits_x2/2 - (j + 1)*bits_x2/2, d1 = 4*bits_x2/2 - (j + 2)*bits_x2/2;
            const half2 pair = ggml_cuda_exl3_mul1x2(uint16_t(window >> d0), uint16_t(window >> d1));
            w[group*4 + j] = __low2half(pair);
            w[group*4 + j + 1] = __high2half(pair);
        }
    }
}
#endif
