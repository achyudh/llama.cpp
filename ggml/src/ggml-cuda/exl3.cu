#include "exl3.cuh"
#include "gemm-wmma.cuh"
#include "ggml-exl3.h"
#include "unary.cuh"
#include <atomic>

#ifdef GGML_USE_HIP
// copies of an expert stream group (ggml_backend_exl3_stream_upload): the packed experts, each from its cache slot or
// registered host memory, then the two scale vectors
static __global__ void exl3_stream_copy_kernel(const ggml_exl3_stream_copy * plan, uint32_t count, uint32_t vectors,
        const uint4 * aux0_src, uint4 * aux0_dst, uint32_t aux0_vectors,
        const uint4 * aux1_src, uint4 * aux1_dst, uint32_t aux1_vectors) {
    const uint32_t packed = count*vectors;
    const uint32_t total = packed + aux0_vectors + aux1_vectors;
    for (uint32_t i = blockIdx.x*blockDim.x + threadIdx.x; i < total; i += gridDim.x*blockDim.x) {
        if (i < packed) {
            const uint32_t row = i/vectors;
            const auto item = plan[row];
            ((uint4 *) item.dst)[i - row*vectors] = ((const uint4 *) item.src)[i - row*vectors];
        } else if (i - packed < aux0_vectors) {
            aux0_dst[i - packed] = aux0_src[i - packed];
        } else {
            aux1_dst[i - packed - aux0_vectors] = aux1_src[i - packed - aux0_vectors];
        }
    }
}

void ggml_cuda_exl3_stream_copy(ggml_backend_cuda_context & ctx, const ggml_tensor * table,
        const ggml_exl3_stream_group & group, int blocks) {
    static_assert(sizeof(ggml_exl3_stream_copy) == 24, "stream copy descriptor layout");
    exl3_stream_copy_kernel<<<blocks, 256, 0, ctx.stream()>>>(
        (const ggml_exl3_stream_copy *) table->data + group.first, group.count, group.vectors,
        (const uint4 *) group.aux_src[0], (uint4 *) group.aux_dst[0]->data, ggml_nbytes(group.aux_dst[0])/16,
        (const uint4 *) group.aux_src[1], (uint4 *) group.aux_dst[1]->data, ggml_nbytes(group.aux_dst[1])/16);
    CUDA_CHECK(cudaGetLastError());
}
#endif

#define EXL3_ROUTE_BLOCK       256 // assignments per block of the routing sort
#define EXL3_ROUTE_MAX_EXPERTS 16384 // the histogram's LDS: a routed op on a MoE cache bank has one per slot
#define EXL3_ROUTE_THREADS     1024
#define EXL3_ROUTE_ORDER_CHUNKS 64 // chunks the routing plan sorts by tile size (more: tile order)

// a chunk of the routed GEMM: its rows in the expert-sorted order and its tiles in the tile list
struct ggml_cuda_routed_chunk {
    int32_t row0, rows, tile0, tiles;
};

bool ggml_cuda_supports_exl3(const ggml_tensor * op, int cc) {
#ifdef GGML_USE_HIP
    if (cc < GGML_CUDA_CC_RDNA4 || cc >= GGML_CUDA_CC_OFFSET_AMD + 0x1300 || !ggml_exl3_op_supported(op)) {
        return false;
    }
    const int bits = ggml_get_op_params_i32(op, 0);
    const int64_t rows = op->src[4] ? op->ne[2] : op->ne[1];
    // a pair (ggml_mul_mat_exl3_pair) runs on the routed GEMM path only
    if (ggml_exl3_is_pair(op) && rows <= 8) {
        return false;
    }
    const int64_t assignments = op->ne[1] * op->ne[2];
    const int64_t k = op->src[2]->ne[0], n = op->ne[0];
    // Widths cover the 248320-column vocabulary head with int column indices.
    if (!(bits == 7 || bits == 8 || bits == 10 || bits == 12 || bits == 14 || bits == 16) || k > 262144 || n > 262144 ||
            (op->src[5] && op->src[5]->ne[1] > INT_MAX)) {
        return false;
    }
    // Banks above 8 rows go through an FP16 GEMM (a transform block row per 4 rows). A dense one copies its whole input,
    // so the copy is bounded; a routed one rotates its input in 32 MiB chunks and counts its experts in LDS.
    if (rows > 8) {
        return assignments <= 4 * 65535 && (op->src[4] ?
            (op->src[5] ? op->src[5]->ne[1] : op->src[0]->ne[2]) <= EXL3_ROUTE_MAX_EXPERTS :
            assignments * k <= 256 * 1024 * 1024);
    }
    // Bound the decode workspace and grid.
    return rows <= 8 && assignments <= 512 && assignments * (k + n) <= 16 * 1024 * 1024;
#else
    GGML_UNUSED(op); GGML_UNUSED(cc);
    return false;
#endif
}

#ifdef GGML_USE_HIP
static __device__ __forceinline__ int exl3_expert(const ggml_cuda_exl3_args & a, int assignment) {
    return a.ids ? a.ids[assignment] : 0;
}

static __device__ __forceinline__ ggml_cuda_exl3_args exl3_bank(ggml_cuda_exl3_args a, int & expert) {
    if (a.slots && expert >= 0 && expert < a.experts) {
        const int64_t * slot = a.slots + size_t(expert)*a.slot_stride;
        a.packed = (const uint32_t *) slot[0];
        a.suh = (const half *) slot[1];
        a.svh = (const half *) slot[2];
        expert = 0;
    }
    return a;
}

// Each wave owns one assignment; only its first occurrence can write the expert's reservation.
static __device__ __forceinline__ const int64_t * exl3_fill(const ggml_cuda_exl3_args & a, int assignment) {
    if (!a.fills || !a.ids) { return nullptr; }
    const int expert = a.ids[assignment];
    if (expert < 0 || expert >= a.experts) { return nullptr; }
    const int64_t * dst = a.fills + size_t(expert)*a.fill_stride;
    if (!dst[0]) { return nullptr; }
    const int lane = threadIdx.x % 32;
    for (int base = 0; base < assignment; base += 32) {
        const int i = base + lane;
        if (__ballot_sync(0xffffffffULL, i < assignment && a.ids[i] == expert)) { return nullptr; }
    }
    return dst;
}

#define EXL3_TRANSFORM_ROWS 4 // the supports check bounds the grid rows

// The format uses groups of 32 lanes. Dispatch is restricted to RDNA4 wave32 devices. A wave rotates one row: the
// input of assignment into row of xh, or row assignment of yh into dst.
// gate 1: the input is silu(x) * up (SwiGLU), 2: sigmoid(x) * up (a sigmoid gate), as the separate passes compute them
template<typename T, bool input, bool fill = false, int gate = 0>
static __device__ __forceinline__ void exl3_transform_row(const ggml_cuda_exl3_args & a, int row, int assignment, int column_tile,
                                                       const float * up = nullptr) {
    static_assert(!gate || (input && !fill), "gates are input transforms without fills");
    int expert = exl3_expert(a, assignment);
    const bool valid = expert >= 0 && expert < a.experts;
    const auto bank = exl3_bank(a, expert);
    const int width = input ? a.k : a.n;
    const int lane = threadIdx.x % 32;
    const int base = column_tile * 128;
    const int xrow = a.ids ? (assignment / a.used) * a.input_slots + (assignment % a.used) % a.input_slots : assignment;
    float v[4];
    half factors[4];
    const int64_t * destination = nullptr;
    if constexpr (fill) { destination = exl3_fill(a, assignment); }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        if constexpr (fill) {
            factors[j] = !valid ? __float2half(1.0f) : input ? bank.suh[size_t(expert)*width + col] : bank.svh[size_t(expert)*width + col];
            v[j] = !valid ? NAN : input ? a.x[size_t(xrow)*width + col]*__half2float(factors[j]) : a.yh[size_t(assignment)*width + col];
            if (destination) { ((half *) (intptr_t) destination[input ? 1 : 2])[col] = factors[j]; }
        } else {
            if constexpr (gate != 0) {
                const size_t index = size_t(xrow) * (a.x_stride ? a.x_stride : width) + col;
                const float g = a.x[index];
                const float activated = valid ? ggml_cuda_fmul_rn(gate == 1 ? ggml_cuda_op_silu_single(g) : 1.0f / (1.0f + expf(-g)), up[index]) : NAN;
                v[j] = valid ? activated * __half2float(bank.suh[size_t(expert) * width + col]) : NAN;
            } else {
                v[j] = !valid ? NAN : input ? a.x[size_t(xrow) * width + col] * __half2float(bank.suh[size_t(expert) * width + col])
                                          : a.yh[size_t(assignment) * width + col];
            }
        }
    }
    ggml_cuda_hadamard128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        const float value = v[j] * 0.08838834764831844f;
        if (input) {
            ((T *) a.xh)[size_t(row) * width + col] = (T) value;
        } else {
            if constexpr (fill) {
                a.dst[size_t(assignment)*width + col] = valid ? value*__half2float(factors[j]) : NAN;
            } else {
                a.dst[size_t(assignment) * width + col] = valid ? value * __half2float(bank.svh[size_t(expert) * width + col]) : NAN;
            }
        }
    }
}

template<typename T, bool input, bool fill = false>
static __global__ void exl3_transform(ggml_cuda_exl3_args a) {
    const int row = blockIdx.y * EXL3_TRANSFORM_ROWS + threadIdx.x / 32;
    if (row >= a.assignments) {
        return;
    }
    exl3_transform_row<T, input, fill>(a, row, input && a.perm ? a.perm[row] : row, blockIdx.x);
}

// The dense input transform with a gate of x and up computed on the way in (exl3_transform_row).
template<int gate>
static __global__ void exl3_transform_gated(ggml_cuda_exl3_args a, const float * up) {
    const int row = blockIdx.y * EXL3_TRANSFORM_ROWS + threadIdx.x / 32;
    if (row >= a.assignments) {
        return;
    }
    exl3_transform_row<half, true, false, gate>(a, row, row, blockIdx.x, up);
}

// The input rows of one chunk of the routed GEMM: row i of xh takes assignment perm[chunk.row0 + i]. A block's R
// waves rotate R rows at a time, each wave G consecutive 128-column groups of its row.
template<int R, int G>
static __global__ void exl3_routed_input(ggml_cuda_exl3_args a, const ggml_cuda_routed_chunk * chunk) {
    const int rows = chunk->rows;
    const int32_t * perm = a.perm + chunk->row0;
    for (int row = blockIdx.y * R + threadIdx.x / 32; row < rows; row += gridDim.y * R) {
#pragma unroll
        for (int g = 0; g < G; ++g) { exl3_transform_row<half, true>(a, row, perm[row], blockIdx.x * G + g); }
    }
}

// exl3_routed_input for a routed pair of one input and routing (ggml_cuda_op_exl3_routed_pair): each input element is
// read once for both rotations, which repeat exl3_transform_row's expressions, into rows of a.xh and b.xh.
static __device__ __forceinline__ void exl3_input_row_pair(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b, int row,
                                                           int assignment, int column_tile) {
    int ea = exl3_expert(a, assignment), eb = ea;
    const bool valid = ea >= 0 && ea < a.experts;
    const auto ba = exl3_bank(a, ea);
    const auto bb = exl3_bank(b, eb);
    const int width = a.k;
    const int lane = threadIdx.x % 32;
    const int base = column_tile * 128;
    const int xrow = (assignment / a.used) * a.input_slots + (assignment % a.used) % a.input_slots;
    float va[4], vb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        const float x = a.x[size_t(xrow) * width + col];
        va[j] = !valid ? NAN : x * __half2float(ba.suh[size_t(ea) * width + col]);
        vb[j] = !valid ? NAN : x * __half2float(bb.suh[size_t(eb) * width + col]);
    }
    ggml_cuda_hadamard128(va, lane);
    ggml_cuda_hadamard128(vb, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        ((half *) a.xh)[size_t(row) * width + col] = (half) (va[j] * 0.08838834764831844f);
        ((half *) b.xh)[size_t(row) * width + col] = (half) (vb[j] * 0.08838834764831844f);
    }
}

template<int R, int G>
static __global__ void exl3_routed_input_pair(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b, const ggml_cuda_routed_chunk * chunk) {
    const int rows = chunk->rows;
    const int32_t * perm = a.perm + chunk->row0;
    for (int row = blockIdx.y * R + threadIdx.x / 32; row < rows; row += gridDim.y * R) {
#pragma unroll
        for (int g = 0; g < G; ++g) { exl3_input_row_pair(a, b, row, perm[row], blockIdx.x * G + g); }
    }
}

static __global__ void exl3_routed_input_swiglu(ggml_cuda_exl3_args a, const ggml_cuda_routed_chunk * chunk, const float * up) {
    const int rows = chunk->rows;
    const int32_t * perm = a.perm + chunk->row0;
    for (int row = blockIdx.y * EXL3_TRANSFORM_ROWS + threadIdx.x / 32; row < rows; row += gridDim.y * EXL3_TRANSFORM_ROWS) {
        exl3_transform_row<half, true, false, 1>(a, row, perm[row], blockIdx.x, up);
    }
}

// The input transforms of two dense banks of one input above 8 rows (ggml_cuda_op_exl3_dense_pair): each input element
// is read once for both rotations, which repeat exl3_transform_row's expressions, into rows of a.xh and b.xh.
static __global__ void exl3_transform_dense_pair(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b) {
    const int row = blockIdx.y * EXL3_TRANSFORM_ROWS + threadIdx.x / 32;
    if (row >= a.assignments) {
        return;
    }
    const int width = a.k;
    const int lane = threadIdx.x % 32;
    const int base = blockIdx.x * 128;
    float va[4], vb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        const float x = a.x[size_t(row) * width + col];
        va[j] = x * __half2float(a.suh[col]);
        vb[j] = x * __half2float(b.suh[col]);
    }
    ggml_cuda_hadamard128(va, lane);
    ggml_cuda_hadamard128(vb, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = base + j * 32 + lane;
        ((half *) a.xh)[size_t(row) * width + col] = (half) (va[j] * 0.08838834764831844f);
        ((half *) b.xh)[size_t(row) * width + col] = (half) (vb[j] * 0.08838834764831844f);
    }
}

template<int bits_x2>
static __global__ void exl3_matrix_f32(ggml_cuda_exl3_args a) {
    __shared__ float partial[8][16];
    const int col = threadIdx.x % 16, part = threadIdx.x / 16;
    const int assignment = blockIdx.y;
    int expert = exl3_expert(a, assignment);
    const bool valid = expert >= 0 && expert < a.experts;
    const auto bank = exl3_bank(a, expert);
    float sum = 0;
    if (valid) {
        const size_t bank_words = size_t(a.k / 16) * (a.n / 16) * (4 * bits_x2);
        for (int kt = part; kt < a.k / 16; kt += 8) {
            const uint32_t * tile = bank.packed + expert * bank_words + (size_t(kt) * (a.n / 16) + blockIdx.x) * (4 * bits_x2);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int lane = (col & 7) * 4 + ((r & 7) / 2);
                const int j = (r & 1) | ((r >> 3) << 1) | ((col >> 3) << 2);
                const float w = __half2float(ggml_cuda_exl3_weight<bits_x2>(tile, lane * 8 + j));
                sum = fmaf(((const float *) a.xh)[size_t(assignment) * a.k + kt * 16 + r], w, sum);
            }
        }
    }
    partial[part][col] = sum;
    __syncthreads();
    if (part == 0) {
        for (int j = 1; j < 8; ++j) { sum += partial[j][col]; }
        a.yh[size_t(assignment) * a.n + blockIdx.x * 16 + col] = sum;
    }
}

// The fragment layout and quad reduction follow ExLlamaV3's MIT-licensed RDNA direct GEMV core.
// Copyright (c) 2025 Turboderp. See licenses/LICENSE-exllamav3.
template<int bits_x2, bool fp16, bool pair = false, bool fill = false>
static __device__ __forceinline__ void exl3_matrix_fragment_body(ggml_cuda_exl3_args a, int assignment) {
    __shared__ float partial[4][16];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int expert = exl3_expert(a, assignment);
    const bool valid = expert >= 0 && expert < a.experts;
    const auto bank = exl3_bank(a, expert);
    const int64_t * destination = nullptr;
    if constexpr (fill) { destination = exl3_fill(a, assignment); }
    float lo = 0, hi = 0;
    if (valid) {
        const size_t bank_words = size_t(a.k / 16) * (a.n / 16) * (4 * bits_x2);
        for (int kt = warp; kt < a.k / 16; kt += 4) {
            const uint32_t * tile = bank.packed + expert * bank_words + (size_t(kt) * (a.n / 16) + blockIdx.x) * (4 * bits_x2);
            half w[8];
            if constexpr (fill) {
                auto * target = destination ? (uint32_t *) (intptr_t) destination[0] + (size_t(kt)*(a.n/16) + blockIdx.x)*(4*bits_x2) : nullptr;
                ggml_cuda_exl3_fragment_fill<bits_x2>(tile, lane, w, target);
            } else {
                ggml_cuda_exl3_fragment<bits_x2, pair>(tile, lane, w);
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
            if constexpr (fp16) {
                const half2 * x = (const half2 *) ((const half *) a.xh + size_t(assignment) * a.k + kt * 16);
                const half2 x01 = x[lane & 3], x89 = x[(lane & 3) + 4];
                typedef _Float16 half_pair __attribute__((ext_vector_type(2)));
                lo = __builtin_amdgcn_fdot2(__builtin_bit_cast(half_pair, x01),
                                          __builtin_bit_cast(half_pair, __halves2half2(w[0], w[1])), lo, false);
                lo = __builtin_amdgcn_fdot2(__builtin_bit_cast(half_pair, x89),
                                          __builtin_bit_cast(half_pair, __halves2half2(w[2], w[3])), lo, false);
                hi = __builtin_amdgcn_fdot2(__builtin_bit_cast(half_pair, x01),
                                          __builtin_bit_cast(half_pair, __halves2half2(w[4], w[5])), hi, false);
                hi = __builtin_amdgcn_fdot2(__builtin_bit_cast(half_pair, x89),
                                          __builtin_bit_cast(half_pair, __halves2half2(w[6], w[7])), hi, false);
            } else
#endif
            {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t offset = size_t(assignment) * a.k + kt * 16 + (lane & 3) * 2 + (j & 1) + (j / 2) * 8;
                    const float v = fp16 ? __half2float(((const half *) a.xh)[offset]) : ((const float *) a.xh)[offset];
                    lo = fmaf(v, __half2float(w[j]), lo);
                    hi = fmaf(v, __half2float(w[j + 4]), hi);
                }
            }
        }
    }
    lo += __shfl_xor(lo, 1, 32); lo += __shfl_xor(lo, 2, 32);
    hi += __shfl_xor(hi, 1, 32); hi += __shfl_xor(hi, 2, 32);
    const float vlo = __shfl(lo, (lane & 7) * 4, 32), vhi = __shfl(hi, (lane & 7) * 4, 32);
    if (lane < 16) { partial[warp][lane] = (lane & 8) ? vhi : vlo; }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        float sum = partial[0][lane];
        for (int w = 1; w < 4; ++w) { sum += partial[w][lane]; }
        a.yh[size_t(assignment) * a.n + blockIdx.x * 16 + lane] = sum;
    }
}

template<int bits_x2, bool fp16, bool pair = false, bool fill = false>
static __global__ void exl3_matrix_fragment(ggml_cuda_exl3_args a) {
    exl3_matrix_fragment_body<bits_x2, fp16, pair, fill>(a, blockIdx.y);
}

// Matching assignments share fragment decoding, with each row keeping the original FMA and reduction order.
template<int bits_x2, int rows, bool fill = false, bool pair = false>
static __global__ void exl3_matrix_routed_rows(ggml_cuda_exl3_args a) {
    __shared__ float partial[4][rows][16];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int assignment = blockIdx.y;
    int expert = a.ids[assignment];
    const uint64_t low = __ballot_sync(0xffffffffULL, lane < a.assignments && a.ids[lane] == expert);
    const uint64_t high = __ballot_sync(0xffffffffULL, lane + 32 < a.assignments && a.ids[lane + 32] == expert);
    uint64_t matches = low | (high << 32);
    const uint64_t before = (uint64_t(1) << assignment) - 1;
    if (__popcll(matches & before) % rows) { return; }
    matches &= ~before;
    int assignments[rows];
    int count = 0;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        assignments[r] = matches ? __ffsll((unsigned long long) matches) - 1 : assignment;
        count += matches != 0;
        matches &= matches - 1;
    }
    if (count == 1) {
        exl3_matrix_fragment_body<bits_x2, false, pair, fill>(a, assignment);
        return;
    }
    const bool valid = expert >= 0 && expert < a.experts;
    const auto bank = exl3_bank(a, expert);
    const int64_t * destination = nullptr;
    if constexpr (fill) { destination = exl3_fill(a, assignment); }
    float lo[rows], hi[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) { lo[r] = 0; hi[r] = 0; }
    if (valid) {
        const size_t bank_words = size_t(a.k / 16) * (a.n / 16) * (4 * bits_x2);
        for (int kt = warp; kt < a.k / 16; kt += 4) {
            const uint32_t * tile = bank.packed + expert * bank_words + (size_t(kt) * (a.n / 16) + blockIdx.x) * (4 * bits_x2);
            half w[8];
            if constexpr (fill) {
                auto * target = destination ? (uint32_t *) (intptr_t) destination[0] + (size_t(kt)*(a.n/16) + blockIdx.x)*(4*bits_x2) : nullptr;
                ggml_cuda_exl3_fragment_fill<bits_x2>(tile, lane, w, target);
            } else {
                ggml_cuda_exl3_fragment<bits_x2, pair>(tile, lane, w);
            }
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                if (r < count) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const size_t offset = size_t(assignments[r]) * a.k + kt * 16 + (lane & 3) * 2 + (j & 1) + (j / 2) * 8;
                        const float v = ((const float *) a.xh)[offset];
                        lo[r] = fmaf(v, __half2float(w[j]), lo[r]);
                        hi[r] = fmaf(v, __half2float(w[j + 4]), hi[r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        lo[r] += __shfl_xor(lo[r], 1, 32); lo[r] += __shfl_xor(lo[r], 2, 32);
        hi[r] += __shfl_xor(hi[r], 1, 32); hi[r] += __shfl_xor(hi[r], 2, 32);
        const float vlo = __shfl(lo[r], (lane & 7) * 4, 32), vhi = __shfl(hi[r], (lane & 7) * 4, 32);
        if (lane < 16) { partial[warp][r][lane] = (lane & 8) ? vhi : vlo; }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if (r < count) {
                float sum = partial[0][r][lane];
                for (int w = 1; w < 4; ++w) { sum += partial[w][r][lane]; }
                a.yh[size_t(assignments[r]) * a.n + blockIdx.x * 16 + lane] = sum;
            }
        }
    }
}

// A dense bank is shared by every row, so decode each fragment once and apply it to all rows. Per-row accumulation
// and reduction follow exl3_matrix_fragment<bits_x2, false> exactly, so each row's result is bit-identical to it.
template<int bits_x2, int rows, bool pair = false>
static __device__ __forceinline__ void exl3_matrix_rows_body(ggml_cuda_exl3_args a, int column_tile) {
    __shared__ float partial[4][rows][16];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float * xh = (const float *) a.xh;
    float lo[rows], hi[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) { lo[r] = 0; hi[r] = 0; }
    for (int kt = warp; kt < a.k / 16; kt += 4) {
        const uint32_t * tile = a.packed + (size_t(kt) * (a.n / 16) + column_tile) * (4 * bits_x2);
        half w[8];
        ggml_cuda_exl3_fragment<bits_x2, pair>(tile, lane, w);
#pragma unroll
        for (int r = 0; r < rows; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = xh[size_t(r) * a.k + kt * 16 + (lane & 3) * 2 + (j & 1) + (j / 2) * 8];
                lo[r] = fmaf(v, __half2float(w[j]), lo[r]);
                hi[r] = fmaf(v, __half2float(w[j + 4]), hi[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        lo[r] += __shfl_xor(lo[r], 1, 32); lo[r] += __shfl_xor(lo[r], 2, 32);
        hi[r] += __shfl_xor(hi[r], 1, 32); hi[r] += __shfl_xor(hi[r], 2, 32);
        const float vlo = __shfl(lo[r], (lane & 7) * 4, 32), vhi = __shfl(hi[r], (lane & 7) * 4, 32);
        if (lane < 16) { partial[warp][r][lane] = (lane & 8) ? vhi : vlo; }
    }
    __syncthreads();
    if (warp == 0 && lane < 16) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            float sum = partial[0][r][lane];
            for (int w = 1; w < 4; ++w) { sum += partial[w][r][lane]; }
            a.yh[size_t(r) * a.n + column_tile * 16 + lane] = sum;
        }
    }
}

template<int bits_x2, int rows, bool pair = false>
static __global__ void exl3_matrix_rows(ggml_cuda_exl3_args a) {
    exl3_matrix_rows_body<bits_x2, rows, pair>(a, blockIdx.x);
}

// Each block keeps the single-projection arithmetic. Unequal widths pack both column ranges into grid.x.
template<int bits_x2, int rows, bool pair, bool unequal = false>
static __global__ void exl3_matrix_pair(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b) {
    if constexpr (unequal) {
        const int tiles_a = a.n / 16;
        const bool second = blockIdx.x >= tiles_a;
        exl3_matrix_rows_body<bits_x2, rows, pair>(second ? b : a, blockIdx.x - (second ? tiles_a : 0));
    } else {
        exl3_matrix_rows_body<bits_x2, rows, pair>(blockIdx.y ? b : a, blockIdx.x);
    }
}

template<bool input, bool unequal = false>
static __global__ void exl3_transform_pair(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b) {
    int column_tile = blockIdx.x;
    if constexpr (unequal) {
        const int tiles_a = a.n / 128;
        if (column_tile >= tiles_a) { a = b; column_tile -= tiles_a; }
    } else {
        if (blockIdx.z) { a = b; }
    }
    const int row = blockIdx.y * EXL3_TRANSFORM_ROWS + threadIdx.x / 32;
    if (row < a.assignments) { exl3_transform_row<float, input>(a, row, row, column_tile); }
}

// Dense projections of 1-8 rows with the output transform folded into the last block of each 128-column group.
// Counters come from a ring and are reset by that block; assumes no concurrent replay of the same graph on another stream.
#define EXL3_FUSED_TICKETS 65536
#define EXL3_FUSED_GROUPS  64 // counters per launch: up to 8192 output columns
static __device__ uint32_t exl3_fused_tickets[EXL3_FUSED_TICKETS];

static uint32_t exl3_fused_ticket_base() {
    static std::atomic<uint32_t> next{0};
    return (next.fetch_add(1, std::memory_order_relaxed) % (EXL3_FUSED_TICKETS / EXL3_FUSED_GROUPS)) * EXL3_FUSED_GROUPS;
}

// blocks [0, tiles_a) are a's column tiles, the rest b's (a single projection passes b = a and tiles_a = a.n / 16)
template<int bits_x2, int rows, bool pair>
static __global__ void exl3_matrix_fused(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b, int tiles_a, uint32_t tickets) {
    __shared__ bool last;
    const bool second = blockIdx.x >= tiles_a;
    const ggml_cuda_exl3_args & p = second ? b : a;
    const int column_tile = blockIdx.x - (second ? tiles_a : 0);
    const int warp = threadIdx.x / 32;
    exl3_matrix_rows_body<bits_x2, rows, pair>(p, column_tile);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t * counter = exl3_fused_tickets + tickets + blockIdx.x / 8;
        last = atomicAdd(counter, 1u) == 7;
        if (last) { atomicExch(counter, 0u); }
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    for (int r = warp; r < rows; r += 4) { exl3_transform_row<float, false>(p, r, r, column_tile / 8); }
}

template<int bits_x2, bool pair>
static void exl3_matrix_fused_launch(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b, bool two, cudaStream_t stream) {
    const int tiles_a = a.n / 16, blocks = tiles_a + (two ? b.n / 16 : 0);
    const uint32_t tickets = exl3_fused_ticket_base();
    switch (a.assignments) {
        case 1: exl3_matrix_fused<bits_x2, 1, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 2: exl3_matrix_fused<bits_x2, 2, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 3: exl3_matrix_fused<bits_x2, 3, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 4: exl3_matrix_fused<bits_x2, 4, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 5: exl3_matrix_fused<bits_x2, 5, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 6: exl3_matrix_fused<bits_x2, 6, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 7: exl3_matrix_fused<bits_x2, 7, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        case 8: exl3_matrix_fused<bits_x2, 8, pair><<<blocks, 128, 0, stream>>>(a, b, tiles_a, tickets); break;
        default: GGML_ABORT("EXL3 fused projections require 1-8 rows");
    }
}

static bool exl3_fused_ok(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args * b) {
    const int groups = (a.n + (b ? b->n : 0)) / 128;
    return !a.ids && !a.slots && !a.fills && !a.perm && a.experts >= 1 && a.assignments >= 1 && a.assignments <= 8 &&
        !(a.k % 128) && !(a.n % 128) && (!b || !(b->n % 128)) && groups <= EXL3_FUSED_GROUPS;
}

static void exl3_matrix_fused_dispatch(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b, bool two, cudaStream_t stream) {
    switch (a.bits_x2) {
        case 7:  exl3_matrix_fused_launch<7,  false>(a, b, two, stream); break;
        case 8:  exl3_matrix_fused_launch<8,  false>(a, b, two, stream); break;
        case 10: exl3_matrix_fused_launch<10, true >(a, b, two, stream); break;
        case 12: exl3_matrix_fused_launch<12, true >(a, b, two, stream); break;
        case 14: exl3_matrix_fused_launch<14, true >(a, b, two, stream); break;
        case 16: exl3_matrix_fused_launch<16, true >(a, b, two, stream); break;
        default: GGML_ABORT("Unsupported EXL3 rate");
    }
    CUDA_CHECK(cudaGetLastError());
}

template<int bits, bool paired, bool unequal = false>
static void exl3_matrix_pair_launch(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b, cudaStream_t stream) {
    const dim3 grid(unequal ? a.n / 16 + b.n / 16 : a.n / 16, unequal ? 1 : 2);
    switch (a.assignments) {
        case 1: exl3_matrix_pair<bits, 1, paired, unequal><<<grid, 128, 0, stream>>>(a, b); break;
        case 2: exl3_matrix_pair<bits, 2, paired, unequal><<<grid, 128, 0, stream>>>(a, b); break;
        case 3: exl3_matrix_pair<bits, 3, paired, unequal><<<grid, 128, 0, stream>>>(a, b); break;
        case 4: exl3_matrix_pair<bits, 4, paired, unequal><<<grid, 128, 0, stream>>>(a, b); break;
        case 5: exl3_matrix_pair<bits, 5, paired, unequal><<<grid, 128, 0, stream>>>(a, b); break;
        default: GGML_ABORT("EXL3 paired projections require 1-5 rows");
    }
}

void ggml_cuda_exl3_pair_launch(const ggml_cuda_exl3_args & a, const ggml_cuda_exl3_args & b,
                              ggml_cuda_exl3_stage stage, cudaStream_t stream) {
    GGML_ASSERT(a.k == b.k && a.bits_x2 == b.bits_x2 && a.assignments == b.assignments);
    GGML_ASSERT(a.assignments >= 1 && a.assignments <= 5 && a.k > 0 && a.k % 128 == 0 &&
                a.n > 0 && b.n > 0 && a.n % 128 == 0 && b.n % 128 == 0);
    GGML_ASSERT(!a.ids && !b.ids && !a.slots && !b.slots && !a.fills && !b.fills && !a.perm && !b.perm);
    if (stage == GGML_EXL3_ALL && exl3_fused_ok(a, &b)) {
        const dim3 grid(a.k / 128, (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS, 2);
        exl3_transform_pair<true><<<grid, 128, 0, stream>>>(a, b);
        exl3_matrix_fused_dispatch(a, b, true, stream);
        return;
    }
    if (stage == GGML_EXL3_INPUT || stage == GGML_EXL3_ALL) {
        const dim3 grid(a.k / 128, (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS, 2);
        exl3_transform_pair<true><<<grid, 128, 0, stream>>>(a, b);
    }
    if (stage == GGML_EXL3_MATRIX || stage == GGML_EXL3_ALL) {
        switch (a.bits_x2) {
#define EXL3_PAIR_CASE(bits, paired) case bits: \
            if (a.n != b.n) { exl3_matrix_pair_launch<bits, paired, true>(a, b, stream); } \
            else { exl3_matrix_pair_launch<bits, paired>(a, b, stream); } break
            EXL3_PAIR_CASE(7, false);
            EXL3_PAIR_CASE(8, false);
            EXL3_PAIR_CASE(10, true);
            EXL3_PAIR_CASE(12, true);
            EXL3_PAIR_CASE(14, true);
            EXL3_PAIR_CASE(16, true);
#undef EXL3_PAIR_CASE
            default: GGML_ABORT("Unsupported EXL3 rate");
        }
    }
    if (stage == GGML_EXL3_OUTPUT || stage == GGML_EXL3_ALL) {
        const int rows = (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS;
        if (a.n != b.n) {
            exl3_transform_pair<false, true><<<dim3(a.n / 128 + b.n / 128, rows), 128, 0, stream>>>(a, b);
        } else {
            exl3_transform_pair<false><<<dim3(a.n / 128, rows, 2), 128, 0, stream>>>(a, b);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// gemm_f16_wmma_dtv over two problems of one row count and K in one launch (ggml_cuda_op_exl3_dense_pair): blocks
// [0, blocks0) are the first problem's, in its own launch order, the rest the second's.
template<int BM>
__launch_bounds__(gemm_wmma::THREADS)
static __global__ void exl3_dense_pair_gemm(const half * __restrict__ x0, const half * __restrict__ w0, const half * __restrict__ svh0,
                                            float * __restrict__ dst0, int n0, int blocks0,
                                            const half * __restrict__ x1, const half * __restrict__ w1, const half * __restrict__ svh1,
                                            float * __restrict__ dst1, int n1, int m, int k) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[std::max(2 * BN * LDK * 2, YROWS * LDY * 4)];
    const bool second = blockIdx.x >= blocks0;
    const int b = second ? blockIdx.x - blocks0 : blockIdx.x, blocks = second ? gridDim.x - blocks0 : blocks0;
    const int n_rb = (m + BM - 1) / BM, n_cb = blocks / n_rb;
    const int group = b / (GROUP_M * n_cb), first = group * GROUP_M, size = min(n_rb - first, GROUP_M);
    const int row_block = first + (b % (GROUP_M * n_cb)) % size, col_block = (b % (GROUP_M * n_cb)) / size;
    gemm_f16_wmma_dtv_tile<BM>(smem, second ? x1 : x0, second ? w1 : w0, second ? svh1 : svh0, second ? dst1 : dst0, m,
                               second ? n1 : n0, k, 0, row_block * BM, col_block * BN, n_cb, row_block);
#else
    GGML_UNUSED_VARS(x0, w0, svh0, dst0, n0, blocks0, x1, w1, svh1, dst1, n1, m, k);
    NO_DEVICE_CODE;
#endif
}

// Decode columns [n0, n0 + gridDim.x * 16) of a dense bank into FP16 w[col - n0][k], k contiguous, for a GEMM.
// A block decodes eight 16 x 16 tiles of one column strip and writes each column's 128 values contiguously.
template<int bits_x2>
static __global__ void exl3_decode_f16(const uint32_t * packed, half * w, int k, int n, int n0) {
    __shared__ half strip[16][128 + 8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int nt = n0 / 16 + blockIdx.x;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int kt = blockIdx.y * 8 + warp * 2 + t;
        const uint32_t * tile = packed + (size_t(kt) * (n / 16) + nt) * (4 * bits_x2);
        half v[8];
        ggml_cuda_exl3_fragment<bits_x2>(tile, lane, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (lane & 3) * 2 + (j & 1) + ((j >> 1) & 1) * 8;
            const int c = (lane >> 2) + 8 * (j >> 2);
            strip[c][(warp * 2 + t) * 16 + r] = v[j];
        }
    }
    __syncthreads();
    const int c = threadIdx.x / 8, part = threadIdx.x % 8;
    const uint4 * src = (const uint4 *) &strip[c][part * 16];
    uint4 * dst = (uint4 *) (w + size_t(blockIdx.x * 16 + c) * k + blockIdx.y * 128 + part * 16);
    dst[0] = src[0];
    dst[1] = src[1];
}

static void exl3_decode_f16_launch(const ggml_cuda_exl3_args & a, half * w, int n0, int n_cols, cudaStream_t stream) {
    const dim3 grid(n_cols / 16, a.k / 128);
    switch (a.bits_x2) {
        case 7:  exl3_decode_f16<7 ><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        case 8:  exl3_decode_f16<8 ><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        case 10: exl3_decode_f16<10><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        case 12: exl3_decode_f16<12><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        case 14: exl3_decode_f16<14><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        case 16: exl3_decode_f16<16><<<grid, 128, 0, stream>>>(a.packed, w, a.k, a.n, n0); break;
        default: GGML_ABORT("Unsupported EXL3 rate");
    }
}

template<int bits_x2, bool pair = false, bool fill = false>
static void exl3_matrix_launch(const ggml_cuda_exl3_args & a, ggml_cuda_exl3_mode mode, cudaStream_t stream) {
    if (mode == GGML_EXL3_F32_ROWS && !a.ids && a.experts >= 1 && a.assignments <= 8) {
        switch (a.assignments) {
            case 1: exl3_matrix_rows<bits_x2, 1, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 2: exl3_matrix_rows<bits_x2, 2, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 3: exl3_matrix_rows<bits_x2, 3, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 4: exl3_matrix_rows<bits_x2, 4, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 5: exl3_matrix_rows<bits_x2, 5, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 6: exl3_matrix_rows<bits_x2, 6, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 7: exl3_matrix_rows<bits_x2, 7, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            case 8: exl3_matrix_rows<bits_x2, 8, pair><<<a.n / 16, 128, 0, stream>>>(a); return;
            default: break;
        }
    }
    const dim3 grid(a.n / 16, a.assignments);
    if (a.ids && a.assignments > a.used && a.assignments <= 64 &&
            (mode == GGML_EXL3_F32_FRAGMENT || mode == GGML_EXL3_F32_ROWS)) {
        exl3_matrix_routed_rows<bits_x2, 4, fill, pair><<<grid, 128, 0, stream>>>(a);
        return;
    }
    if (mode == GGML_EXL3_F16_DOT) { exl3_matrix_fragment<bits_x2, true, pair, fill><<<grid, 128, 0, stream>>>(a); }
    else if (mode == GGML_EXL3_F32_FRAGMENT || mode == GGML_EXL3_F32_ROWS) { exl3_matrix_fragment<bits_x2, false, pair, fill><<<grid, 128, 0, stream>>>(a); }
    else { exl3_matrix_f32<bits_x2><<<grid, 128, 0, stream>>>(a); }
}

void ggml_cuda_exl3_launch(const ggml_cuda_exl3_args & a, ggml_cuda_exl3_mode mode,
                          ggml_cuda_exl3_stage stage, cudaStream_t stream) {
    if (stage == GGML_EXL3_ALL && mode == GGML_EXL3_F32_ROWS && exl3_fused_ok(a, nullptr)) {
        const dim3 grid(a.k / 128, (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS);
        exl3_transform<float, true><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a);
        exl3_matrix_fused_dispatch(a, a, false, stream);
        return;
    }
    if (stage == GGML_EXL3_INPUT || stage == GGML_EXL3_ALL) {
        const dim3 grid(a.k / 128, (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS);
        if (mode == GGML_EXL3_F16_DOT) { exl3_transform<half, true><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a); }
        else if (a.fills) { exl3_transform<float, true, true><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a); }
        else { exl3_transform<float, true><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a); }
    }
    if (stage == GGML_EXL3_MATRIX || stage == GGML_EXL3_ALL) {
        switch (a.bits_x2) {
            case 7:  if (a.fills) { exl3_matrix_launch<7, false, true>(a, mode, stream); } else { exl3_matrix_launch<7>(a, mode, stream); } break;
            case 8:  if (a.fills) { exl3_matrix_launch<8, false, true>(a, mode, stream); } else { exl3_matrix_launch<8>(a, mode, stream); } break;
            // K5..K8 decode two adjacent weights from one word-pair window, with the same arithmetic per weight; their
            // fills copy the tile's words and decode them the same way
#define EXL3_MATRIX_CASE(bits) case bits: \
            if (a.fills) { exl3_matrix_launch<bits, true, true>(a, mode, stream); } \
            else { exl3_matrix_launch<bits, true>(a, mode, stream); } break
            EXL3_MATRIX_CASE(10);
            EXL3_MATRIX_CASE(12);
            EXL3_MATRIX_CASE(14);
            EXL3_MATRIX_CASE(16);
#undef EXL3_MATRIX_CASE
            default: GGML_ABORT("Unsupported EXL3 rate");
        }
    }
    if (stage == GGML_EXL3_OUTPUT || stage == GGML_EXL3_ALL) {
        const dim3 grid(a.n / 128, (a.assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS);
        if (a.fills) { exl3_transform<float, false, true><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a); }
        else { exl3_transform<float, false><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(a); }
    }
    CUDA_CHECK(cudaGetLastError());
}

// Routing of the routed GEMM, on the device so that the op never waits for it: Radiance's stable counting sort in
// three passes, without an atomic deciding the order. hist counts each block of EXL3_ROUTE_BLOCK assignments per
// expert; plan scans those counts per expert (an expert's rows in earlier blocks), takes the offsets of the experts'
// runs and plans the tiles and chunks; place puts each assignment at its expert's offset plus the expert's rows in
// earlier blocks plus its rank in its block.

static __global__ void exl3_route_hist(const int32_t * ids, int32_t * block_count, uint32_t * dst, uint32_t * dst2,
                                       int assignments, int experts, int n, bool half_out) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        hist[e] = 0;
    }
    __syncthreads();
    const int i = blockIdx.x * EXL3_ROUTE_BLOCK + threadIdx.x;
    if (i < assignments) {
        const int e = ids[i];
        if (e >= 0 && e < experts) {
            atomicAdd(&hist[e], 1);
        } else {
            // rows of out-of-range experts are not computed and read NaN, like the other paths (dst2: the second
            // output of a routed pair, F32)
            for (int c = 0; c < n; ++c) {
                if (half_out) {
                    ((uint16_t *) dst)[size_t(i) * n + c] = 0xffffu;
                } else {
                    dst[size_t(i) * n + c] = 0xffffffffu;
                }
                if (dst2) {
                    dst2[size_t(i) * n + c] = 0xffffffffu;
                }
            }
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        block_count[size_t(blockIdx.x) * experts + e] = hist[e];
    }
}

// exclusive prefix sum over the block (a multiple of 32 threads, at most 1024) and the total
static __device__ int exl3_block_scan(int v, int * tmp, int & total) {
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, n_waves = blockDim.x / 32;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
        const int y = __shfl_up(x, o, 32);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        tmp[wave] = x;
    }
    __syncthreads();
    if (wave == 0) {
        int t = lane < n_waves ? tmp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o *= 2) {
            const int y = __shfl_up(t, o, 32);
            t += lane >= o ? y : 0;
        }
        tmp[lane] = t;
    }
    __syncthreads();
    const int below = wave > 0 ? tmp[wave - 1] : 0;
    total = tmp[n_waves - 1];
    __syncthreads();
    return below + x - v;
}

// One block; each thread takes a contiguous range of the experts (a MoE cache bank has thousands of slots). The tiles
// are {first row in the expert-sorted order, rows (at most BM), 0, expert} for each expert's rows; chunk c takes the
// tiles whose first row is in [c * chunk_rows, (c + 1) * chunk_rows), so a chunk's rows span fewer than
// chunk_rows + BM. The chunks after the last are empty, so that the host can launch a bound of them.
template<int BM>
__launch_bounds__(EXL3_ROUTE_THREADS)
static __global__ void exl3_route_plan(int32_t * block_count, int n_blocks, int32_t * offset, int32_t * chunk_tile0,
                                       ggml_cuda_routed_chunk * chunks, int4 * tiles, int32_t * order, int32_t * counters,
                                       int experts, int chunk_rows, int max_chunks) {
    __shared__ int tmp[32];
    const int per = (experts + blockDim.x - 1) / blockDim.x;
    const int e0 = min(experts, int(threadIdx.x) * per), e1 = min(experts, e0 + per);

    // the expert's rows in the blocks before each block, a batch of loads at a time; its total in offset for now
    int rows_sum = 0, tiles_sum = 0;
    for (int e = e0; e < e1; ++e) {
        constexpr int BATCH = 16;
        int rows = 0;
        for (int b0 = 0; b0 < n_blocks; b0 += BATCH) {
            int v[BATCH];
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                v[j] = block_count[size_t(min(b0 + j, n_blocks - 1)) * experts + e];
            }
#pragma unroll
            for (int j = 0; j < BATCH; ++j) {
                if (b0 + j < n_blocks) {
                    block_count[size_t(b0 + j) * experts + e] = rows;
                    rows += v[j];
                }
            }
        }
        offset[e] = rows;
        rows_sum  += rows;
        tiles_sum += (rows + BM - 1) / BM;
    }
    int total_rows, total_tiles;
    const int row_base  = exl3_block_scan(rows_sum, tmp, total_rows);
    const int tile_base = exl3_block_scan(tiles_sum, tmp, total_tiles);
    for (int e = e0, row = row_base, tile = tile_base; e < e1; ++e) {
        const int rows = offset[e];
        offset[e] = row;
        for (int j = 0; j < (rows + BM - 1) / BM; ++j) {
            tiles[tile++] = make_int4(row + j * BM, min(BM, rows - j * BM), 0, e);
        }
        row += rows;
    }
    if (threadIdx.x == 0) {
        offset[experts] = total_rows;
    }
    __syncthreads();

    // a tile starts the chunks from the one after its predecessor's to its own (consecutive tiles start fewer than
    // BM <= chunk_rows rows apart, so at most one)
    const int n_chunks = total_tiles > 0 ? tiles[total_tiles - 1].x / chunk_rows + 1 : 0;
    if (n_chunks > max_chunks) {
        __builtin_trap();
    }
    for (int t = threadIdx.x; t < total_tiles; t += blockDim.x) {
        const int c = tiles[t].x / chunk_rows, prev = t > 0 ? tiles[t - 1].x / chunk_rows : -1;
        for (int cc = prev + 1; cc <= c; ++cc) {
            chunk_tile0[cc] = t;
        }
    }
    if (threadIdx.x == 0) {
        chunk_tile0[n_chunks] = total_tiles;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < max_chunks; c += blockDim.x) {
        if (c < n_chunks) {
            const int t0 = chunk_tile0[c], t1 = chunk_tile0[c + 1];
            const int4 last = tiles[t1 - 1];
            const int row0 = tiles[t0].x;
            chunks[c] = { row0, last.x + last.y - row0, t0, t1 - t0 };
        } else {
            chunks[c] = {};
        }
        counters[c] = 0;
    }
    // The GEMM blocks fetch a chunk's tiles largest first (in 16-row fragments): a counting sort per chunk. The order
    // within a size is the LDS atomics' and does not matter: each tile keeps its own K order.
    __shared__ int sizes[EXL3_ROUTE_ORDER_CHUNKS][BM / 16 + 1];
    if (max_chunks > EXL3_ROUTE_ORDER_CHUNKS) {
        for (int t = threadIdx.x; t < total_tiles; t += blockDim.x) {
            order[t] = t - chunk_tile0[tiles[t].x / chunk_rows];
        }
        return;
    }
    for (int i = threadIdx.x; i < max_chunks * (BM / 16 + 1); i += blockDim.x) {
        sizes[i / (BM / 16 + 1)][i % (BM / 16 + 1)] = 0;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < total_tiles; t += blockDim.x) {
        atomicAdd(&sizes[tiles[t].x / chunk_rows][BM / 16 - (tiles[t].y + 15) / 16], 1);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < n_chunks; c += blockDim.x) {
        for (int b = 0, first = chunk_tile0[c]; b <= BM / 16; ++b) {
            const int count = sizes[c][b];
            sizes[c][b] = first;
            first += count;
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < total_tiles; t += blockDim.x) {
        const int c = tiles[t].x / chunk_rows;
        order[atomicAdd(&sizes[c][BM / 16 - (tiles[t].y + 15) / 16], 1)] = t - chunk_tile0[c];
    }
}

static __global__ void exl3_route_place(const int32_t * ids, const int32_t * block_count, const int32_t * offset,
                                        int32_t * perm, int assignments, int experts) {
    __shared__ int32_t s_e[EXL3_ROUTE_BLOCK];
    const int i = blockIdx.x * EXL3_ROUTE_BLOCK + threadIdx.x;
    const int e = i < assignments ? ids[i] : -1;
    const bool valid = e >= 0 && e < experts;
    s_e[threadIdx.x] = valid ? e : -1;
    __syncthreads();
    if (!valid) {
        return;
    }
    // the rank within the block: its earlier assignments to the same expert
    int rank = 0;
    for (int j = 0; j < int(threadIdx.x); ++j) {
        rank += s_e[j] == e;
    }
    perm[offset[e] + block_count[size_t(blockIdx.x) * experts + e] + rank] = i;
}

#ifdef GGML_CUDA_GEMM_WMMA
template<int bits_x2, int BM>
constexpr int exl3_gemm_smem() {
    using namespace gemm_wmma;
    return std::max(2 * (BM + BN) * LDK * 2 + (bits_x2 <= 8 ? 0 : 2 * 2 * (BN / 16) * (4 * bits_x2) * 4), YROWS * LDY * 4);
}

// One routed tile of the GEMM that decodes the bank in its W load, as gemm_f16_wmma_tile otherwise: rows x (m of them,
// rotated) times the columns col0.. of one expert's packed bank, in NT threads (a wave computes 32 x 64). Each K step
// of 32 is two K by eight N trellis tiles of the column block. K3.5/K4 exchange register-held words within each wave;
// other rates stage packed words in LDS. Both decode into the W stage one step ahead.
// Waves whose rows are all past m skip their X loads and math, and 16-row fragments past m their matrix instructions.
template<int bits_x2, int BM, int NT, bool half_out = false>
static __device__ __forceinline__ void exl3_gemm_tile(char * smem, const half * __restrict__ x, const uint32_t * __restrict__ packed,
                                                      const half * __restrict__ svh, float * __restrict__ dst,
                                                      const int32_t * __restrict__ perm, int m, int n, int k, int col0, int vb) {
    using namespace gemm_wmma;
    constexpr int WM = BM / (NT / 32 / WAVES_N);
    constexpr int A_PIECES = BM * BK / 8 / NT;
    constexpr int STAGE = (BM + BN) * LDK;
    constexpr int TW = 4 * bits_x2;   // words per 16 x 16 trellis tile
    constexpr int SEG = BN / 16 * TW; // words of the column block's tiles in one K tile row
    constexpr int PW = 2 * SEG;       // and in one K step
    constexpr int P_PIECES = (PW + NT - 1) / NT;
    constexpr int TPW = 2 * (BN / 16) / (NT / 32); // trellis tiles decoded per wave and step
    static_assert(WM == 32 && A_PIECES >= 1, "a wave computes 32 rows");
    _Float16 * stages = (_Float16 *) smem;
    uint32_t * pk = (uint32_t *) (smem + 2 * STAGE * 2);

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / WAVES_N, wn = warp % WAVES_N;

    gemm_wmma_float8 acc[WM / 16][WN / 16];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
        for (int j = 0; j < WN / 16; ++j) { acc[i][j] = gemm_wmma_float8{0, 0, 0, 0, 0, 0, 0, 0}; }
    }

    const int n_tiles = n / 16;
    const __amdgpu_buffer_rsrc_t xr = gemm_wmma_rsrc(x, uint32_t(m) * k * 2);
    const __amdgpu_buffer_rsrc_t pr = gemm_wmma_rsrc(packed, uint32_t(k / 16) * n_tiles * TW * 4);
    uint32_t xo[A_PIECES], po[P_PIECES], reg_po[TPW];
#pragma unroll
    for (int h = 0; h < TPW; ++h) {
        const int kt = (warp * TPW + h) / (BN / 16), nt = (warp * TPW + h) % (BN / 16);
        reg_po[h] = (kt * n_tiles * TW + col0 / 16 * TW + nt * TW + min(lane, TW - 1)) * 4;
    }
    bool xlive[A_PIECES];
#pragma unroll
    for (int p = 0; p < A_PIECES; ++p) {
        const int idx = tid + p * NT, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;
        // rows past m are not loaded: an output row depends only on its own input row and is not written
        xo[p] = (uint32_t(min(r, m - 1)) * k + c) * 2;
        xlive[p] = r < m;
    }
    const bool live = wm * WM < m;
#pragma unroll
    for (int p = 0; p < P_PIECES; ++p) {
        const int idx = min(tid + p * NT, PW - 1);
        po[p] = ((idx / SEG) * n_tiles * TW + col0 / 16 * TW + idx % SEG) * 4;
    }
    gemm_wmma_half8 ra[A_PIECES] = {};
    uint32_t rp[P_PIECES], preg[2][TPW];
    const int kstart = (vb % 32) * 128 % k;

#define EG_KP(K0) ((K0) + kstart < k ? (K0) + kstart : (K0) + kstart - k)
#define EG_LOAD_X(K0)                                                                                    \
    {                                                                                                      \
        const int kp = EG_KP(K0);                                                                        \
        _Pragma("unroll") for (int p = 0; p < A_PIECES; ++p) { if (xlive[p]) { ra[p] = gemm_wmma_load16(xr, xo[p], kp * 2); } } \
    }
#define EG_LOAD_P(K0, CUR)                                                                                                  \
    {                                                                                                                       \
        const int kp = EG_KP(K0);                                                                                           \
        if constexpr (bits_x2 <= 8) {                                                                                       \
            _Pragma("unroll") for (int h = 0; h < TPW; ++h) {                                                               \
                preg[CUR][h] = __builtin_amdgcn_raw_buffer_load_b32(pr, (int) reg_po[h], (int) (kp / 16 * n_tiles * TW * 4), 0);\
            }                                                                                                               \
        } else {                                                                                                            \
            _Pragma("unroll") for (int p = 0; p < P_PIECES; ++p) {                                                          \
                rp[p] = __builtin_amdgcn_raw_buffer_load_b32(pr, (int) po[p], (int) (kp / 16 * n_tiles * TW * 4), 0);       \
            }                                                                                                               \
        }                                                                                                                   \
    }
#define EG_STORE_X(STAGE_PTR)                                                                                               \
    _Pragma("unroll") for (int p = 0; p < A_PIECES; ++p) {                                                                  \
        const int idx = tid + p * NT, r = idx / (BK / 8), c = (idx % (BK / 8)) * 8;                                         \
        *(gemm_wmma_half8 *) ((STAGE_PTR) + r * LDK + c) = ra[p];                                                           \
    }
#define EG_STORE_P(PK)                                                                                                      \
    _Pragma("unroll") for (int p = 0; p < P_PIECES; ++p) {                                                                  \
        if constexpr (bits_x2 > 8) { if (PW % NT == 0 || tid + p * NT < PW) { (PK)[tid + p * NT] = rp[p]; } }               \
    }
// lane holds k = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1) and n = lane / 4 + 8 * (j >> 2) of its tile
#define EG_DECODE(PK, CUR, STAGE_PTR)                                                                                       \
    _Pragma("unroll") for (int h = 0; h < TPW; ++h) {                                                                       \
        const int kt = (warp * TPW + h) / (BN / 16), nt = (warp * TPW + h) % (BN / 16);                                     \
        half2 v[4];                                                                                                         \
        if constexpr (bits_x2 <= 8) { ggml_cuda_exl3_fragment2<bits_x2, false, true>(&preg[CUR][h], lane, v); }             \
        else { ggml_cuda_exl3_fragment2<bits_x2>((PK) + kt * SEG + nt * TW, lane, v); }                                     \
        _Pragma("unroll") for (int j = 0; j < 4; ++j) {                                                                     \
            const int r = (lane & 3) * 2 + 8 * (j & 1), c = lane / 4 + 8 * (j >> 1);                                        \
            *(half2 *) ((STAGE_PTR) + (BM + nt * 16 + c) * LDK + kt * 16 + r) = v[j];                                       \
        }                                                                                                                   \
    }
// Step K0 consumes stage CUR and decodes the other packed buffer. CUR's packed words were already decoded,
// so their registers can take the load two steps ahead before the matrix instructions consume stage CUR.
#define EG_STEP(K0, CUR)                                                                                                    \
    {                                                                                                                       \
        EG_LOAD_X((K0) + BK);                                                                                               \
        EG_LOAD_P((K0) + 2 * BK, CUR);                                                                                      \
        EG_DECODE(pk + ((CUR) ^ 1) * PW, (CUR) ^ 1, stages + ((CUR) ^ 1) * STAGE);                                          \
        const _Float16 * as = stages + (CUR) * STAGE + (wm * WM + lane % 16) * LDK + 8 * (lane / 16);                       \
        const _Float16 * bs = stages + (CUR) * STAGE + (BM + wn * WN + lane % 16) * LDK + 8 * (lane / 16);                  \
        if (live) _Pragma("unroll") for (int kk = 0; kk < BK / 16; ++kk) {                                                  \
            gemm_wmma_half8 b[WN / 16];                                                                                     \
            _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) { b[j] = *(const gemm_wmma_half8 *) (bs + j * 16 * LDK + kk * 16); }\
            _Pragma("unroll") for (int i = 0; i < WM / 16; ++i) {                                                           \
                if (wm * WM + i * 16 >= m) { continue; }                                                                    \
                const gemm_wmma_half8 a = *(const gemm_wmma_half8 *) (as + i * 16 * LDK + kk * 16);                         \
                _Pragma("unroll") for (int j = 0; j < WN / 16; ++j) {                                                       \
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[j], acc[i][j]);                       \
                }                                                                                                           \
            }                                                                                                               \
        }                                                                                                                   \
        __builtin_amdgcn_sched_barrier(0);                                                                                  \
        EG_STORE_X(stages + ((CUR) ^ 1) * STAGE);                                                                           \
        EG_STORE_P(pk + (CUR) * PW);                                                                                        \
        gemm_wmma_lds_barrier();                                                                                            \
    }

    EG_LOAD_P(0, 0);
    EG_STORE_P(pk);
    EG_LOAD_P(BK, 1);
    EG_STORE_P(pk + PW);
    EG_LOAD_X(0);
    EG_STORE_X(stages);
    gemm_wmma_lds_barrier();
    EG_DECODE(pk, 0, stages);
    gemm_wmma_lds_barrier();
    for (int k0 = 0; k0 < k; k0 += 2 * BK) {
        EG_STEP(k0, 0);
        EG_STEP(k0 + BK, 1);
    }
#undef EG_STEP
#undef EG_DECODE
#undef EG_STORE_P
#undef EG_STORE_X
#undef EG_LOAD_P
#undef EG_LOAD_X
#undef EG_KP

    gemm_wmma_epilogue<BM, true, true, NT, half_out>(smem, acc, svh, dst, perm, m, n, 0, 0, col0);
}
#endif // GGML_CUDA_GEMM_WMMA

// a value every lane loaded from the same address: the tile fetch's atomic keeps the compiler from proving the tables
// unchanged, so it would otherwise treat their loads, and the buffer descriptors made from them, as divergent
static __device__ __forceinline__ int exl3_uniform(int v) { return __builtin_amdgcn_readfirstlane(v); }
template<typename T>
static __device__ __forceinline__ T * exl3_uniform(T * p) {
    const uint64_t v = (uint64_t) p;
    return (T *) (((uint64_t) (uint32_t) __builtin_amdgcn_readfirstlane(uint32_t(v >> 32)) << 32) |
                  (uint32_t) __builtin_amdgcn_readfirstlane(uint32_t(v)));
}

// The routed GEMM over one chunk of rows: the blocks fetch units (a tile in the plan's order, a column block) from the
// chunk's counter until none are left, so blocks that drew small tiles take more; x holds the chunk's rotated rows.
template<int bits_x2, int BM, int NT, bool half_out = false>
__launch_bounds__(NT)
static __global__ void exl3_routed_gemm_decode(const half * __restrict__ xh, const uint32_t * __restrict__ packed,
                                               const half * __restrict__ svh, float * __restrict__ dst,
                                               const int4 * __restrict__ tiles, const int32_t * __restrict__ perm,
                                               const ggml_cuda_routed_chunk * __restrict__ chunk, int n, int k,
                                               const int64_t * slots, int slot_stride, bool cache_order,
                                               const int32_t * __restrict__ order, int32_t * counter) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[exl3_gemm_smem<bits_x2, BM>()];
    __shared__ int s_unit;
    const int n_cb = n / BN;
    const int tile0 = exl3_uniform(chunk->tile0), n_tiles = exl3_uniform(chunk->tiles), row0 = exl3_uniform(chunk->row0);
    const size_t bank_words = size_t(k / 16) * (n / 16) * (4 * bits_x2);
    for (;;) {
        if (threadIdx.x == 0) { s_unit = atomicAdd(counter, 1); }
        __syncthreads();
        const int unit = exl3_uniform(s_unit);
        if (unit >= n_tiles * n_cb) { break; }
        const int t = exl3_uniform(order[tile0 + unit / n_cb]), cb = unit % n_cb;
        int4 tile = tiles[tile0 + t];
        tile = make_int4(exl3_uniform(tile.x), exl3_uniform(tile.y), 0, exl3_uniform(tile.w));
        const int64_t * slot = slots ? slots + size_t(tile.w)*slot_stride : nullptr;
        const uint32_t * bank = exl3_uniform(slot ? (const uint32_t *) slot[0] : packed + size_t(tile.w) * bank_words);
        const half * scales = exl3_uniform(slot ? (const half *) slot[2] : svh + size_t(tile.w) * n);
        // Cache slots must not change the K accumulation order.
        exl3_gemm_tile<bits_x2, BM, NT, half_out>(smem, xh + size_t(tile.x - row0) * k, bank, scales, dst, perm + tile.x, tile.y, n, k, cb * BN,
                                        cache_order ? cb : (tile0 + t) * n_cb + cb);
        gemm_wmma_lds_barrier();
    }
#else
    GGML_UNUSED_VARS(xh, packed, svh, dst, tiles, perm, chunk, n, k, slots, slot_stride, cache_order, order, counter);
    NO_DEVICE_CODE;
#endif
}

// exl3_routed_gemm_decode for a routed pair (ggml_cuda_op_exl3_routed_pair): unit u is column block u % (n / BN) of bank
// u / (n / BN) % 2 for tile u / (2n / BN) in the plan's order; each tile keeps the K order (vb) it has alone.
template<int bits_x2, int BM, int NT>
__launch_bounds__(NT)
static __global__ void exl3_routed_gemm_decode_pair(ggml_cuda_exl3_args a, ggml_cuda_exl3_args b, const int4 * __restrict__ tiles,
                                                    const ggml_cuda_routed_chunk * __restrict__ chunk, bool cache_order,
                                                    const int32_t * __restrict__ order, int32_t * counter) {
#ifdef GGML_CUDA_GEMM_WMMA
    using namespace gemm_wmma;
    __shared__ __attribute__((aligned(16))) char smem[exl3_gemm_smem<bits_x2, BM>()];
    __shared__ int s_unit;
    const int n = a.n, k = a.k;
    const int n_cb = n / BN;
    const int tile0 = exl3_uniform(chunk->tile0), n_tiles = exl3_uniform(chunk->tiles), row0 = exl3_uniform(chunk->row0);
    const size_t bank_words = size_t(k / 16) * (n / 16) * (4 * bits_x2);
    for (;;) {
        if (threadIdx.x == 0) { s_unit = atomicAdd(counter, 1); }
        __syncthreads();
        const int unit = exl3_uniform(s_unit);
        if (unit >= n_tiles * 2 * n_cb) { break; }
        const int t = exl3_uniform(order[tile0 + unit / (2 * n_cb)]), cb = unit % n_cb;
        const bool second = unit / n_cb % 2;
        const half * xh = (const half *) (second ? b.xh : a.xh);
        const uint32_t * packed = second ? b.packed : a.packed;
        const half * svh = second ? b.svh : a.svh;
        float * dst = second ? b.dst : a.dst;
        const int64_t * slots = second ? b.slots : a.slots;
        const int slot_stride = second ? b.slot_stride : a.slot_stride;
        int4 tile = tiles[tile0 + t];
        tile = make_int4(exl3_uniform(tile.x), exl3_uniform(tile.y), 0, exl3_uniform(tile.w));
        const int64_t * slot = slots ? slots + size_t(tile.w)*slot_stride : nullptr;
        const uint32_t * bank = exl3_uniform(slot ? (const uint32_t *) slot[0] : packed + size_t(tile.w) * bank_words);
        const half * scales = exl3_uniform(slot ? (const half *) slot[2] : svh + size_t(tile.w) * n);
        exl3_gemm_tile<bits_x2, BM, NT>(smem, xh + size_t(tile.x - row0) * k, bank, scales, dst, a.perm + tile.x, tile.y, n, k, cb * BN,
                                        cache_order ? cb : (tile0 + t) * n_cb + cb);
        gemm_wmma_lds_barrier();
    }
#else
    GGML_UNUSED_VARS(a, b, tiles, chunk, cache_order, order, counter);
    NO_DEVICE_CODE;
#endif
}

static void exl3_slot_args(ggml_cuda_exl3_args & a, const ggml_tensor * dst) {
    if (dst->src[5]) {
        a.slots = (const int64_t *) dst->src[5]->data;
        a.slot_stride = int(dst->src[5]->nb[1]/sizeof(int64_t));
        a.experts = int(dst->src[5]->ne[1]);
    }
    if (dst->src[6]) {
        a.fills = (const int64_t *) dst->src[6]->data;
        a.fill_stride = int(dst->src[6]->nb[1]/sizeof(int64_t));
    }
}

// Routed banks above 8 rows, decoding the banks in the GEMM: sort the assignments by expert on the device, then per
// chunk of rows rotate them to FP16 and run the GEMM over the chunk's tiles of up to BM rows of one expert each. The
// host launches the chunks of all assignments; with invalid experts the last ones can be empty.
// With up, the input is the SwiGLU of gate and up (rows x_stride apart, 0: k). With second, a projection of the same
// input, routing and shape (ggml_cuda_op_exl3_routed_pair) runs along: one routing, one input pass and one GEMM launch
// per chunk for both.
static void exl3_routed_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * gate = nullptr,
                             const float * up = nullptr, int64_t x_stride = 0, ggml_tensor * second = nullptr) {
    using gemm_wmma::BN;
    constexpr int BM = 128, NT = 256;
    const int k = dst->src[2]->ne[0], n = dst->ne[0], used = dst->ne[1], assignments = dst->ne[1] * dst->ne[2];
    const int experts = dst->src[5] ? dst->src[5]->ne[1] : dst->src[0]->ne[2];
    cudaStream_t stream = ctx.stream();

    // a chunk's rotated rows take at most 32 MiB, so they stay in the Infinity Cache for its column blocks
    // (a pair keeps two; half-size chunks for it were 2% slower)
    const int chunk_rows = std::max<int>(BM, (32ll << 20) / (2ll * k));
    const int max_chunks = (assignments + chunk_rows - 1) / chunk_rows;
    const int max_tiles  = std::min(experts, assignments) + (assignments + BM - 1) / BM;
    const int n_blocks   = (assignments + EXL3_ROUTE_BLOCK - 1) / EXL3_ROUTE_BLOCK;

    // workspace: block counts, offsets, sorted assignments, chunk starts, then 16-byte aligned chunks and tiles
    const size_t o_offset = size_t(n_blocks) * experts, o_perm = o_offset + experts + 1;
    const size_t o_tile0 = o_perm + assignments, o_chunks = (o_tile0 + max_chunks + 1 + 3) / 4 * 4;
    const size_t o_tiles = o_chunks + size_t(max_chunks) * sizeof(ggml_cuda_routed_chunk) / sizeof(int32_t);
    const size_t o_order = o_tiles + size_t(max_tiles) * 4, o_counters = o_order + max_tiles;
    ggml_cuda_pool_alloc<int32_t> ws(ctx.pool(), o_counters + max_chunks);
    const int32_t * ids = (const int32_t *) dst->src[4]->data;
    ggml_cuda_routed_chunk * chunks = (ggml_cuda_routed_chunk *) (ws.get() + o_chunks);
    int4 * tiles = (int4 *) (ws.get() + o_tiles);

    // the fused MoE reduction after it reads FP16 (ggml_cuda_mark_exl3_f16_experts)
    const bool half_out = ctx.rdna4.exl3_f16_out.count(dst) != 0;
    exl3_route_hist<<<n_blocks, EXL3_ROUTE_BLOCK, experts * sizeof(int32_t), stream>>>(ids, ws.get(), (uint32_t *) dst->data,
        second ? (uint32_t *) second->data : nullptr, assignments, experts, n, half_out);
    exl3_route_plan<BM><<<1, EXL3_ROUTE_THREADS, 0, stream>>>(ws.get(), n_blocks, ws.get() + o_offset, ws.get() + o_tile0,
                                                              chunks, tiles, ws.get() + o_order, ws.get() + o_counters,
                                                              experts, chunk_rows, max_chunks);
    exl3_route_place<<<n_blocks, EXL3_ROUTE_BLOCK, 0, stream>>>(ids, ws.get(), ws.get() + o_offset, ws.get() + o_perm,
                                                                 assignments, experts);

    const int xh_rows = std::min(chunk_rows + BM, assignments);
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), size_t(xh_rows) * k);
    ggml_cuda_exl3_args args = {
        (const uint32_t *) dst->src[0]->data, (const half *) dst->src[2]->data, (const half *) dst->src[3]->data,
        (const float *) dst->src[1]->data, ids, (float *) dst->data, xh.get(), nullptr,
        k, n, experts, assignments, used, int(dst->src[1]->ne[1]), ggml_get_op_params_i32(dst, 0), ws.get() + o_perm};
    exl3_slot_args(args, dst);
    if (up) {
        args.x = gate;
        args.x_stride = x_stride;
    }
    ggml_cuda_pool_alloc<half> xh2(ctx.pool());
    ggml_cuda_exl3_args args2 = args;
    if (second) {
        args2.packed = (const uint32_t *) second->src[0]->data;
        args2.suh = (const half *) second->src[2]->data;
        args2.svh = (const half *) second->src[3]->data;
        args2.dst = (float *) second->data;
        args2.xh = xh2.alloc(size_t(xh_rows) * k);
        exl3_slot_args(args2, second);
    }
    const int input_blocks = (xh_rows + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS;
    // about 16 GEMM blocks per WGP (nsm counts WGPs); the ones past the resident blocks find no units left
    const int n_cb = n / BN;
    const int blocks = n_cb * std::max(1, std::min(max_tiles, 16 * ggml_cuda_info().devices[ctx.device].nsm / n_cb));
    const bool cache_order = ggml_get_op_params_i32(dst, 1) != 0;
    if (second) {
        const int blocks2 = 2 * n_cb * std::max(1, std::min(max_tiles, 16 * ggml_cuda_info().devices[ctx.device].nsm / (2 * n_cb)));
        for (int c = 0; c < max_chunks; ++c) {
            if ((k / 128) % 5 == 0) {
                exl3_routed_input_pair<8, 5><<<dim3(k / 640, (xh_rows + 7) / 8), 256, 0, stream>>>(args, args2, chunks + c);
            } else {
                exl3_routed_input_pair<EXL3_TRANSFORM_ROWS, 1><<<dim3(k / 128, input_blocks), 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(
                    args, args2, chunks + c);
            }
            switch (args.bits_x2) {
#define EXL3_ROUTED_CASE(B) case B: \
                exl3_routed_gemm_decode_pair<B, BM, NT><<<blocks2, NT, 0, stream>>>(args, args2, tiles, chunks + c, cache_order, ws.get() + o_order, ws.get() + o_counters + c); break;
                EXL3_ROUTED_CASE(7) EXL3_ROUTED_CASE(8) EXL3_ROUTED_CASE(10) EXL3_ROUTED_CASE(12) EXL3_ROUTED_CASE(14) EXL3_ROUTED_CASE(16)
#undef EXL3_ROUTED_CASE
                default: GGML_ABORT("Unsupported EXL3 rate");
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (int c = 0; c < max_chunks; ++c) {
        if (up) {
            exl3_routed_input_swiglu<<<dim3(k / 128, input_blocks), 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(args, chunks + c, up);
        } else if ((k / 128) % 5 == 0) {
            // five column groups per wave and eight rows per block: 0-2% faster routed GEMMs at 520 and 4096 rows
            exl3_routed_input<8, 5><<<dim3(k / 640, (xh_rows + 7) / 8), 256, 0, stream>>>(args, chunks + c);
        } else {
            exl3_routed_input<EXL3_TRANSFORM_ROWS, 1><<<dim3(k / 128, input_blocks), 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(args, chunks + c);
        }
        switch (args.bits_x2) {
#define EXL3_ROUTED_CASE(B) case B: \
            if (half_out) { exl3_routed_gemm_decode<B, BM, NT, true><<<blocks, NT, 0, stream>>>(xh.get(), args.packed, args.svh, args.dst, tiles, args.perm, chunks + c, n, k, args.slots, args.slot_stride, cache_order, ws.get() + o_order, ws.get() + o_counters + c); } \
            else { exl3_routed_gemm_decode<B, BM, NT><<<blocks, NT, 0, stream>>>(xh.get(), args.packed, args.svh, args.dst, tiles, args.perm, chunks + c, n, k, args.slots, args.slot_stride, cache_order, ws.get() + o_order, ws.get() + o_counters + c); } break;
            EXL3_ROUTED_CASE(7) EXL3_ROUTED_CASE(8) EXL3_ROUTED_CASE(10) EXL3_ROUTED_CASE(12) EXL3_ROUTED_CASE(14) EXL3_ROUTED_CASE(16)
#undef EXL3_ROUTED_CASE
            default: GGML_ABORT("Unsupported EXL3 rate");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

// Runs two dense 1-5 row projections that read the same input (e.g. a shared expert's gate and up, or a GDN layer's
// input and z) as one grouped launch sequence. Returns false, having done nothing, when the pair does not qualify; the
// caller then runs them separately.
bool ggml_cuda_op_exl3_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
#ifdef GGML_USE_HIP
    if (a->src[1]->data != b->src[1]->data || !ggml_are_same_shape(a->src[1], b->src[1]) ||
            a->ne[1] != b->ne[1] || a->src[2]->ne[0] != b->src[2]->ne[0] ||
            ggml_get_op_params_i32(a, 0) != ggml_get_op_params_i32(b, 0)) {
        return false;
    }
    for (const auto * t : {a, b}) {
        if (t->src[4] || t->src[5] || t->src[6] || !ggml_is_contiguous(t) ||
                t->ne[1] < 1 || t->ne[1] > 5 || t->ne[2] != 1 || t->ne[3] != 1 ||
                !ggml_cuda_supports_exl3(t, ggml_cuda_info().devices[ctx.device].cc)) {
            return false;
        }
    }
    const int bits = ggml_get_op_params_i32(a, 0);
    const int k = a->src[2]->ne[0], rows = a->ne[1];
    ggml_cuda_pool_alloc<float> x0(ctx.pool(), size_t(rows)*k), x1(ctx.pool(), size_t(rows)*k);
    ggml_cuda_pool_alloc<float> y0(ctx.pool(), size_t(rows)*a->ne[0]), y1(ctx.pool(), size_t(rows)*b->ne[0]);
    auto args = [&](ggml_tensor * t, float * xh, float * yh) {
        return ggml_cuda_exl3_args {
            (const uint32_t *) t->src[0]->data, (const half *) t->src[2]->data, (const half *) t->src[3]->data,
            (const float *) t->src[1]->data, nullptr, (float *) t->data, xh, yh, k, int(t->ne[0]), 1, rows, 1,
            int(t->src[1]->ne[1]), bits, nullptr};
    };
    ggml_cuda_exl3_pair_launch(args(a, x0.get(), y0.get()), args(b, x1.get(), y1.get()), GGML_EXL3_ALL, ctx.stream());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(a); GGML_UNUSED(b);
    return false;
#endif
}

#ifdef GGML_USE_HIP
// Dense banks above 8 rows: rotate the rows to FP16, decode the bank to FP16 in column chunks and multiply with FP32
// accumulation; the GEMM applies the output rotation and scale. With up, the input is a gate (1: SwiGLU, 2: sigmoid) of
// gate and up (rows x_stride apart, 0: k).
// With rotated, the rows are already rotated (exl3_transform_dense_pair).
static void exl3_dense_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * gate = nullptr,
                            const float * up = nullptr, int64_t x_stride = 0, int kind = 1, const half * rotated = nullptr) {
    const int k = dst->src[2]->ne[0], n = dst->ne[0], assignments = dst->ne[1] * dst->ne[2];
    // Rotate the rows to FP16, decode the bank to FP16 in column chunks and multiply with FP32 accumulation; the
    // GEMM applies the output rotation and scale.
    ggml_cuda_pool_alloc<half> xh(ctx.pool());
    if (!rotated) {
        xh.alloc(size_t(assignments) * k);
    }
    const int chunk = std::min(n, std::max(128, int((64ll << 20) / (2ll * k)) / 128 * 128));
    ggml_cuda_pool_alloc<half> w(ctx.pool(), size_t(chunk) * k);
    ggml_cuda_exl3_args args = {
        (const uint32_t *) dst->src[0]->data, (const half *) dst->src[2]->data, (const half *) dst->src[3]->data,
        (const float *) dst->src[1]->data, nullptr, (float *) dst->data, rotated ? (void *) rotated : xh.get(), (float *) dst->data, k, n, 1,
        assignments, 1, int(dst->src[1]->ne[1]), ggml_get_op_params_i32(dst, 0)};
    cudaStream_t stream = ctx.stream();
    if (rotated) {
    } else if (up) {
        args.x = gate;
        args.x_stride = x_stride;
        const dim3 grid(k / 128, (assignments + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS);
        if (kind == 1) {
            exl3_transform_gated<1><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(args, up);
        } else {
            exl3_transform_gated<2><<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, stream>>>(args, up);
        }
    } else {
        ggml_cuda_exl3_launch(args, GGML_EXL3_F16_DOT, GGML_EXL3_INPUT, stream);
    }
    for (int n0 = 0; n0 < n; n0 += chunk) {
        const int n_cols = std::min(chunk, n - n0);
        exl3_decode_f16_launch(args, w.get(), n0, n_cols, stream);
        const int blocks = n_cols / gemm_wmma::BN * ((assignments + 127) / 128);
        // X straight to registers (gemm_f16_wmma_dtv), 3-10% faster than through LDS and the same arithmetic
        gemm_f16_wmma_dtv<128><<<blocks, gemm_wmma::THREADS, 0, stream>>>((const half *) args.xh, w.get(), args.svh, args.dst,
                                                                        assignments, n, k, n0);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

// Two dense projections above 8 rows of one input (e.g. a GDN layer's qkv and z): one input pass reads it for both
// rotations, then each runs its GEMM as exl3_dense_gemm does. Returns false, having done nothing, when they do not
// qualify; the caller then runs them separately.
bool ggml_cuda_op_exl3_dense_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
#ifdef GGML_USE_HIP
    if (a->src[1]->data != b->src[1]->data || !ggml_are_same_shape(a->src[1], b->src[1]) || a->ne[1] != b->ne[1] ||
            a->src[2]->ne[0] != b->src[2]->ne[0]) {
        return false;
    }
    for (const auto * t : {a, b}) {
        if (t->src[4] || t->src[5] || t->src[6] || t->src[7] || !ggml_is_contiguous(t) || !ggml_is_contiguous(t->src[1]) ||
                t->ne[1] <= 8 || t->ne[2] != 1 || t->ne[3] != 1 || !ggml_cuda_supports_exl3(t, ggml_cuda_info().devices[ctx.device].cc)) {
            return false;
        }
    }
    const int k = a->src[2]->ne[0], rows = a->ne[1];
    ggml_cuda_pool_alloc<half> xa(ctx.pool(), size_t(rows) * k), xb(ctx.pool(), size_t(rows) * k);
    auto args = [&](ggml_tensor * t, half * xh) {
        return ggml_cuda_exl3_args {
            (const uint32_t *) t->src[0]->data, (const half *) t->src[2]->data, (const half *) t->src[3]->data,
            (const float *) t->src[1]->data, nullptr, (float *) t->data, xh, nullptr, k, int(t->ne[0]), 1, rows, 1,
            int(t->src[1]->ne[1]), ggml_get_op_params_i32(t, 0)};
    };
    const dim3 grid(k / 128, (rows + EXL3_TRANSFORM_ROWS - 1) / EXL3_TRANSFORM_ROWS);
    exl3_transform_dense_pair<<<grid, 32 * EXL3_TRANSFORM_ROWS, 0, ctx.stream()>>>(args(a, xa.get()), args(b, xb.get()));
    // banks that decode in one column chunk each (exl3_dense_gemm's) share one GEMM launch
    const int chunk = std::max(128, int((64ll << 20) / (2ll * k)) / 128 * 128);
    if (a->ne[0] <= chunk && b->ne[0] <= chunk) {
        const int na = a->ne[0], nb = b->ne[0];
        ggml_cuda_pool_alloc<half> wa(ctx.pool(), size_t(na) * k), wb(ctx.pool(), size_t(nb) * k);
        const auto aa = args(a, xa.get()), ab = args(b, xb.get());
        exl3_decode_f16_launch(aa, wa.get(), 0, na, ctx.stream());
        exl3_decode_f16_launch(ab, wb.get(), 0, nb, ctx.stream());
        const int n_rb = (rows + 127) / 128, blocks_a = na / gemm_wmma::BN * n_rb, blocks_b = nb / gemm_wmma::BN * n_rb;
        exl3_dense_pair_gemm<128><<<blocks_a + blocks_b, gemm_wmma::THREADS, 0, ctx.stream()>>>(
            xa.get(), wa.get(), aa.svh, aa.dst, na, blocks_a, xb.get(), wb.get(), ab.svh, ab.dst, nb, rows, k);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    exl3_dense_gemm(ctx, a, nullptr, nullptr, 0, 1, xa.get());
    exl3_dense_gemm(ctx, b, nullptr, nullptr, 0, 1, xb.get());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(a); GGML_UNUSED(b);
    return false;
#endif
}

// The SwiGLU glu (GGML_GLU_OP_SWIGLU, split or the two halves of one tensor) of the input of an EXL3 projection above
// 8 rows, computed by the projection's input transform instead of a separate pass. The arithmetic is the separate
// pass's.
bool ggml_cuda_op_mul_mat_exl3_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * glu) {
#ifdef GGML_USE_HIP
    if (dst->op != GGML_OP_MUL_MAT_EXL3 || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            dst->src[1]->data != glu->data || !ggml_is_contiguous(dst->src[1]) || !ggml_is_contiguous(glu) ||
            ggml_nelements(dst->src[1]) != ggml_nelements(glu) || glu->type != GGML_TYPE_F32 ||
            !ggml_cuda_supports_exl3(dst, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const int k = dst->src[2]->ne[0], assignments = dst->ne[1] * dst->ne[2];
    const bool routed = dst->src[4] && dst->ne[2] > 8, dense = !dst->src[4] && assignments > 8;
    const ggml_tensor * a = glu->src[0], * b = glu->src[1];
    if ((!routed && !dense) || glu->ne[0] != k || a->type != GGML_TYPE_F32) {
        return false;
    }
    const float * gate, * up;
    int64_t stride;
    if (b) {
        // split: gate and up are whole tensors of glu's shape
        if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_are_same_shape(a, glu) ||
                !ggml_are_same_shape(b, glu)) {
            return false;
        }
        const bool swapped = ggml_get_op_params_i32(glu, 1) != 0;
        gate = (const float *) (swapped ? b : a)->data;
        up   = (const float *) (swapped ? a : b)->data;
        stride = k;
    } else {
        // the halves of each row of one tensor, rows contiguous
        if (a->ne[0] != 2 * k || a->nb[0] != sizeof(float) || ggml_nrows(a) != ggml_nrows(glu) ||
                a->nb[2] != a->nb[1] * a->ne[1] || a->nb[3] != a->nb[2] * a->ne[2]) {
            return false;
        }
        const bool swapped = ggml_get_op_params_i32(glu, 1) != 0;
        gate = (const float *) a->data + (swapped ? k : 0);
        up   = (const float *) a->data + (swapped ? 0 : k);
        stride = a->nb[1] / sizeof(float);
    }
    if (routed) {
        exl3_routed_gemm(ctx, dst, gate, up, stride);
    } else {
        exl3_dense_gemm(ctx, dst, gate, up, stride);
    }
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(glu);
    return false;
#endif
}

// A dense EXL3 projection above 8 rows whose input is mul = x * sigmoid(unary->src[0]) (the fused unary + mul of
// ggml_cuda_op_unary_mul), computed by its input transform with the same arithmetic.
bool ggml_cuda_op_mul_mat_exl3_sigmoid_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * unary,
                                            const ggml_tensor * mul) {
#ifdef GGML_USE_HIP
    if (dst->op != GGML_OP_MUL_MAT_EXL3 || dst->src[4] || unary->op != GGML_OP_UNARY ||
            ggml_get_unary_op(unary) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
            (mul->src[0] != unary && mul->src[1] != unary) || dst->src[1]->data != mul->data ||
            !ggml_is_contiguous(dst->src[1]) || !ggml_is_contiguous(mul) || ggml_nelements(dst->src[1]) != ggml_nelements(mul) ||
            !ggml_cuda_supports_exl3(dst, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const int k = dst->src[2]->ne[0], assignments = dst->ne[1] * dst->ne[2];
    const ggml_tensor * g = unary->src[0];
    const ggml_tensor * x = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    if (assignments <= 8 || mul->ne[0] != k || !ggml_are_same_shape(g, mul) || !ggml_are_same_shape(x, mul)) {
        return false;
    }
    for (const ggml_tensor * t : { g, x, mul }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->nb[1] != g->nb[1] ||
                t->nb[2] != t->nb[1] * t->ne[1] || t->nb[3] != t->nb[2] * t->ne[2]) {
            return false;
        }
    }
    exl3_dense_gemm(ctx, dst, (const float *) g->data, (const float *) x->data, g->nb[1] / sizeof(float), 2);
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(unary); GGML_UNUSED(mul);
    return false;
#endif
}

void ggml_cuda_op_mul_mat_exl3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    GGML_ASSERT(ggml_cuda_supports_exl3(dst, ggml_cuda_info().devices[ctx.device].cc));
    if (ggml_is_empty(dst)) {
        return;
    }
    const int k = dst->src[2]->ne[0], n = dst->ne[0], assignments = dst->ne[1] * dst->ne[2];
    if (ggml_exl3_is_pair(dst)) {
        // the planes as the two projections, run as one routed op
        ggml_tensor first = *dst, second = *dst;
        first.ne[3] = second.ne[3] = 1;
        second.src[0] = dst->src[7];
        second.src[2] = dst->src[8];
        second.src[3] = dst->src[9];
        second.data = (char *) dst->data + dst->nb[3];
        first.src[7] = first.src[8] = first.src[9] = second.src[7] = second.src[8] = second.src[9] = nullptr;
        exl3_routed_gemm(ctx, &first, nullptr, nullptr, 0, &second);
        return;
    }
    if (dst->src[4] && dst->ne[2] > 8) {
        if (dst->src[7]) {
            // the SwiGLU of gate (src[1]) and up (ggml_exl3_set_swiglu)
            exl3_routed_gemm(ctx, dst, (const float *) dst->src[1]->data, (const float *) dst->src[7]->data, k);
        } else {
            exl3_routed_gemm(ctx, dst);
        }
        return;
    }
    if (!dst->src[4] && assignments > 8) {
        exl3_dense_gemm(ctx, dst);
        return;
    }
    ggml_cuda_pool_alloc<float> xh(ctx.pool(), size_t(assignments) * k);
    ggml_cuda_pool_alloc<float> yh(ctx.pool(), size_t(assignments) * n);
    ggml_cuda_exl3_args args = {
        (const uint32_t *) dst->src[0]->data, (const half *) dst->src[2]->data, (const half *) dst->src[3]->data,
        (const float *) dst->src[1]->data, dst->src[4] ? (const int32_t *) dst->src[4]->data : nullptr,
        (float *) dst->data, xh.get(), yh.get(), k, n, int(dst->src[0]->ne[2]), assignments,
        dst->src[4] ? int(dst->ne[1]) : 1, int(dst->src[1]->ne[1]), ggml_get_op_params_i32(dst, 0)};
    exl3_slot_args(args, dst);
    ggml_cuda_exl3_launch(args, args.ids ? GGML_EXL3_F32_FRAGMENT : GGML_EXL3_F32_ROWS, GGML_EXL3_ALL, ctx.stream());
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("EXL3 projections require the ROCm backend");
#endif
}
