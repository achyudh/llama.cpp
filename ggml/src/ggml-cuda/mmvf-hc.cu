#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "mmvf.cuh"
#include "mmvf-hc.cuh"
#include "unary.cuh"

// Weights 2*col and 2*col + 1 of a hyper-connection row, F16 or Q8_0. Q8_0 weights are scaled in half precision, which
// rounds d*q as a dequantization to F16 does, so the kernels below compute the same sums as on those F16 weights.
static __device__ __forceinline__ half2 hc_weight2(const half * row, int col) {
    return ((const half2 *) row)[col];
}

static __device__ __forceinline__ half2 hc_weight2(const block_q8_0 * row, int col) {
    const block_q8_0 & b = row[col / (QK8_0/2)];
    const int q = ((const uint16_t *) b.qs)[col % (QK8_0/2)];
    return __half2half2(b.d) * make_half2(__int2half_rn((int8_t) q), __int2half_rn((int8_t) (q >> 8)));
}

// input pair col of column j
static __device__ __forceinline__ half2 hc_input2(const float * input, int j, int stride_col_input, int col) {
    const float2 v = ((const float2 *) (input + int64_t(j)*stride_col_input))[col];
    return make_half2(v.x, v.y);
}

// The up projection kernels reread the same inputs for every row, so a warp computes rows_per_warp consecutive rows from
// one load of them (each row reduced as with one row per warp: the same values in the same order).
template<typename W, int ncols_dst, int rows_per_warp, int groups = 5>
static __global__ void mul_mat_vec_hc_warp(
        const W * weights, const float * input, float * dst,
        int stride_row, int stride_col_input, int stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size == 32) {
#ifdef FP16_AVAILABLE
        const int lane = threadIdx.x;
        half2 values[rows_per_warp > 1 ? groups : 1][rows_per_warp > 1 ? ncols_dst : 1];
        if constexpr (rows_per_warp > 1) {
#pragma unroll
            for (int group = 0; group < groups; ++group) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) { values[group][j] = hc_input2(input, j, stride_col_input, group*warp_size + lane); }
            }
        }
        // several rows per warp convert the inputs once, one row converts them where it uses them (as before)
        auto value = [&](int group, int j) {
            if constexpr (rows_per_warp > 1) {
                return values[group][j];
            } else {
                return hc_input2(input, j, stride_col_input, group*warp_size + lane);
            }
        };
#pragma unroll 1
        for (int r = 0; r < rows_per_warp; ++r) {
            const int row = (blockIdx.x * blockDim.y + threadIdx.y)*rows_per_warp + r;
            const W * w = weights + int64_t(row)*stride_row;
            float sum[ncols_dst] = {0.0f};
#pragma unroll
            for (int group = 0; group < groups; ++group) {
                const half2 weight = hc_weight2(w, group*warp_size + lane);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    half2 product = {0.0f, 0.0f};
                    product += weight * value(group, j);
                    float partial = __low2float(product) + __high2float(product);
                    partial = warp_reduce_sum<warp_size>(partial);
                    // Keep the original warp sums in the same padded reduction lanes.
                    if (lane == group) {
                        sum[j] = partial;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float value = warp_reduce_sum<warp_size>(sum[j]);
                if (lane == j) {
                    dst[int64_t(j)*stride_col_dst + row] = value;
                }
            }
        }
#else
        NO_DEVICE_CODE;
#endif
    } else {
        NO_DEVICE_CODE;
    }
}

// mul_mat_vec_hc_warp reduces each (group, column) partial with warp_reduce_sum (xor 16, 8, 4, 2, 1): every lane ends with
// the same sum, a fixed tree that pairs lanes by bit 4, then 3, 2, 1, 0 (each pair sum is commutative, so bitwise equal).
// Here the 5*ncols partials of a lane are padded to 32 values; at offset o a lane keeps the half of its values whose index
// has bit o equal to its own lane bit and adds the partner's copy of each: the same pairs in the same order, so lane l ends
// holding the full tree sum of value l in 16 + 8 + 4 + 2 + 1 = 31 shuffles. Lane j then gathers its column's five group sums
// and replays the final 32-lane butterfly of the original in registers, zero lanes included (x + 0.0f keeps -0.0 handling).
template<typename W, int ncols_dst, int rows_per_warp>
static __global__ void mul_mat_vec_hc_scatter(
        const W * weights, const float * input, float * dst,
        int stride_row, int stride_col_input, int stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(5*ncols_dst <= 32, "one value per lane after the scatter");
    if constexpr (warp_size == 32) {
#ifdef FP16_AVAILABLE
        const int lane = threadIdx.x;
        half2 values[rows_per_warp > 1 ? 5 : 1][rows_per_warp > 1 ? ncols_dst : 1];
        if constexpr (rows_per_warp > 1) {
#pragma unroll
            for (int group = 0; group < 5; ++group) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) { values[group][j] = hc_input2(input, j, stride_col_input, group*warp_size + lane); }
            }
        }
        // several rows per warp convert the inputs once, one row converts them where it uses them (as before)
        auto value = [&](int group, int j) {
            if constexpr (rows_per_warp > 1) {
                return values[group][j];
            } else {
                return hc_input2(input, j, stride_col_input, group*warp_size + lane);
            }
        };
#pragma unroll 1
        for (int r = 0; r < rows_per_warp; ++r) {
            const int row = (blockIdx.x * blockDim.y + threadIdx.y)*rows_per_warp + r;
            const W * w = weights + int64_t(row)*stride_row;
            // a vector value rather than an array: a lane-dependent select between two array elements becomes a load from a
            // selected address, which the backend emulates with compare/select chains over all 32 elements
            typedef float float32_t __attribute__((ext_vector_type(32)));
            float32_t v = {};
#pragma unroll
            for (int group = 0; group < 5; ++group) {
                const half2 weight = hc_weight2(w, group*warp_size + lane);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    half2 product = {0.0f, 0.0f};
                    product += weight * value(group, j);
                    v[j*5 + group] = __low2float(product) + __high2float(product);
                }
            }
#pragma unroll
            for (int k = 0; k < 5; ++k) {
                const int offset = 16 >> k; // a constant per unrolled stage, so v stays in registers
                const bool upper = lane & offset;
#pragma unroll
                for (int i = 0; i < offset; ++i) {
                    const float send = upper ? v[i] : v[i + offset];
                    const float keep = upper ? v[i + offset] : v[i];
                    v[i] = keep + __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, send, offset, warp_size);
                }
            }
            // lane l holds the tree sum of value l; lane j < ncols_dst gathers its five group sums (other lanes read in range)
            const int j = lane < ncols_dst ? lane : 0;
            float t[5];
#pragma unroll
            for (int group = 0; group < 5; ++group) {
                t[group] = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, v[0], j*5 + group, warp_size);
            }
            // the original's final warp_reduce_sum over (T0..T4, 0, ..., 0) as lane 0 computes it (all lanes agree): offsets 16
            // and 8 add zero lanes to each sum, offset 4 pairs lanes 0+4, 1+5, 2+6, 3+7 (lanes 5-7 hold zeros), then 2 and 1
            const float zero = 0.0f;
#pragma unroll
            for (int group = 0; group < 5; ++group) {
                t[group] = (t[group] + zero) + zero;
            }
            const float sum = ((t[0] + t[4]) + (t[2] + zero)) + ((t[1] + zero) + (t[3] + zero));
            if (lane < ncols_dst) {
                dst[int64_t(lane)*stride_col_dst + row] = sum;
            }
        }
#else
        NO_DEVICE_CODE;
#endif
    } else {
        NO_DEVICE_CODE;
    }
}

// For 10240 (8192) columns the block kernel uses 256 threads, each accumulating 20 (16) half2 products, and reduces 8 warp sums.
// Here each of the 128 threads carries two of those streams: a 16-thread subgroup holds one original warp. Returns the
// sum of column j of row r in out[r] of lane j < ncols_dst of the first warp (the other lanes get 0). With nrows > 1 the
// block reduces consecutive rows (stride_row apart) from each load of the inputs, every row in the same order.
// pair_first: the order of mul_mat_vec_f's warp_reduce_sum on HIP now, whose DPP steps pair lanes 1, 2, 4, 8 and 16 apart
// in that order, so the two streams of a thread (original lanes 2t, 2t + 1) add first; without it the order of the XOR
// shuffles from 16 down to 1 that this kernel was written for, which Flash-Next's 10240 columns keep (its outputs).
template<typename W, int ncols_dst, int nrows, int pairs, bool pair_first = false>
static __device__ __forceinline__ void mul_mat_vec_hc_reduce_rows(
        const W * w, int stride_row, const float * input, int stride_col_input, float (&out)[nrows]) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int streams = 2;
    static_assert(streams == 2, "one uint2 weight load and one float4 input load per step");
    __shared__ float partial[nrows][ncols_dst][warp_size];
    const int tid = threadIdx.x, lane = tid % warp_size;
    half2 sum[nrows][ncols_dst][streams];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int r = 0; r < streams; ++r) { sum[i][j][r] = make_half2(0.0f, 0.0f); }
        }
    }
#pragma unroll 1
    for (int col = tid*streams; col < pairs; col += 256) {
        half2 weights[nrows][streams];
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            const W * wi = w + int64_t(i)*stride_row;
            if constexpr (std::is_same_v<W, half>) {
                const uint2 v = ((const uint2 *) wi)[col/2];
                weights[i][0] = __halves2half2(__ushort_as_half(v.x & 0xffff), __ushort_as_half(v.x >> 16));
                weights[i][1] = __halves2half2(__ushort_as_half(v.y & 0xffff), __ushort_as_half(v.y >> 16));
            } else {
#pragma unroll
                for (int r = 0; r < streams; ++r) { weights[i][r] = hc_weight2(wi, col + r); }
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            half2 values[streams];
            {
#pragma unroll
                for (int r = 0; r < streams/2; ++r) {
                    const float4 v = ((const float4 *) (input + int64_t(j)*stride_col_input))[col/2 + r];
                    values[2*r] = make_half2(v.x, v.y);
                    values[2*r + 1] = make_half2(v.z, v.w);
                }
            }
#pragma unroll
            for (int i = 0; i < nrows; ++i) {
#pragma unroll
                for (int r = 0; r < streams; ++r) {
                    sum[i][j][r] += weights[i][r] * values[r];
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float value;
            if constexpr (pair_first) {
                // the stream pair first, then the subgroup's steps 2..16 of the original
                value = warp_reduce_sum<warp_size/streams>((__low2float(sum[i][j][0]) + __high2float(sum[i][j][0])) +
                                                           (__low2float(sum[i][j][1]) + __high2float(sum[i][j][1])));
            } else {
                float v[streams];
#pragma unroll
                for (int r = 0; r < streams; ++r) {
                    v[r] = warp_reduce_sum<warp_size/streams>(__low2float(sum[i][j][r]) + __high2float(sum[i][j][r]));
                }
                // The subgroup keeps XOR steps 16/8/4/2; the local sum keeps the final XOR 1 step.
                value = v[0] + v[1];
            }
            if (lane % (warp_size/streams) == 0) { partial[i][j][tid/(warp_size/streams)] = value; }
            if (tid >= 8 && tid < warp_size) { partial[i][j][tid] = 0.0f; }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        out[i] = 0.0f;
        if (tid < warp_size) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float value = warp_reduce_sum<warp_size>(partial[i][j][lane]);
                if (lane == j) { out[i] = value; }
            }
        }
    }
}

template<typename W, int ncols_dst, int nrows, int pairs = 5120, bool pair_first = false>
static __global__ void mul_mat_vec_hc_reduce(
        const W * weights, const float * input, float * dst,
        int stride_row, int stride_col_input, int stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size == 32) {
#ifdef FP16_AVAILABLE
        const int row0 = blockIdx.x*nrows;
        float value[nrows];
        mul_mat_vec_hc_reduce_rows<W, ncols_dst, nrows, pairs, pair_first>(weights + int64_t(row0)*stride_row, stride_row, input, stride_col_input, value);
        if (threadIdx.x < ncols_dst) {
#pragma unroll
            for (int i = 0; i < nrows; ++i) { dst[int64_t(threadIdx.x)*stride_col_dst + row0 + i] = value[i]; }
        }
#else
        NO_DEVICE_CODE;
#endif
    } else {
        NO_DEVICE_CODE;
    }
}

// The down projection of a hyper-connection mix followed by scale_f32<silu> (rows 0 .. n_down - 1) and the inject
// projection of the same input (the remaining blocks), in one launch. Each row is reduced as mul_mat_vec_hc_reduce
// reduces it, which is also the block kernel's order for the 10240- (8192-) column inject rows. Down blocks reduce nrows rows.
template<typename W, int ncols_dst, int nrows, int pairs, bool pair_first>
static __global__ void mul_mat_vec_hc_down_inject(
        const W * w_down, const half * w_inject, const float * input, float * down_dst, float * inject_dst,
        int n_down, int stride_row_down, int stride_row_inject, int stride_col_input, int stride_col_down,
        int stride_col_inject, float scale, float bias) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size == 32) {
#ifdef FP16_AVAILABLE
        const int n_down_blocks = n_down/nrows;
        const int j = threadIdx.x;
        if ((int) blockIdx.x < n_down_blocks) {
            const int row0 = blockIdx.x*nrows;
            float value[nrows];
            mul_mat_vec_hc_reduce_rows<W, ncols_dst, nrows, pairs, pair_first>(w_down + int64_t(row0)*stride_row_down, stride_row_down, input, stride_col_input, value);
            if (j < ncols_dst) {
#pragma unroll
                for (int i = 0; i < nrows; ++i) {
                    down_dst[int64_t(j)*stride_col_down + row0 + i] = ggml_cuda_op_silu_single(scale * value[i] + bias);
                }
            }
        } else {
            const int row = blockIdx.x - n_down_blocks;
            float value[1];
            mul_mat_vec_hc_reduce_rows<half, ncols_dst, 1, pairs, pair_first>(w_inject + int64_t(row)*stride_row_inject, stride_row_inject, input, stride_col_input, value);
            if (j < ncols_dst) {
                inject_dst[int64_t(j)*stride_col_inject + row] = value[0];
            }
        }
#else
        NO_DEVICE_CODE;
#endif
    } else {
        NO_DEVICE_CODE;
    }
}

// The F16 mat-vecs of a hyper-connection mix at 1-5 columns (Flash-Next 320 <-> 10240, Qwen4-35B-A3B 256 <-> 8192), with
// the sums and reduction order of the mul_mat_vec_f launch that would run them. Expansion: the block size loop picks 160
// (128) threads for 320 (256) columns, one half2 product per thread and five (four) warp sums; one warp per output
// reproduces those sums and their padded reduction without block barriers, and for 320 columns 2-5 columns reduce the
// 5*ncols warp sums with one reduce-scatter. Reduction: 5120 (4096) half2 columns and 128 threads keep the block
// kernel's 256 streams and order.
template<int ncols_dst>
static bool hc_f16_launch(int device, const half * x, const float * y, float * dst, int64_t ncols, int64_t nrows,
        int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) || warp_size != 32) {
        return false;
    }
    if (ncols == 320 && nrows == 10240) {
        if constexpr (ncols_dst >= 2) {
            mul_mat_vec_hc_scatter<half, ncols_dst, 1><<<dim3(nrows), dim3(warp_size, 1), 0, stream>>>(
                x, y, dst, stride_row, stride_col_y, stride_col_dst);
        } else {
            mul_mat_vec_hc_warp<half, ncols_dst, 1><<<dim3(nrows), dim3(warp_size, 1), 0, stream>>>(
                x, y, dst, stride_row, stride_col_y, stride_col_dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (ncols == 256 && nrows == 8192 && mul_mat_vec_f_block_size(256, device) == 128) {
        mul_mat_vec_hc_warp<half, ncols_dst, 1, 4><<<dim3(nrows), dim3(warp_size, 1), 0, stream>>>(
            x, y, dst, stride_row, stride_col_y, stride_col_dst);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const bool aligned = stride_row % 8 == 0 && stride_col_y % 4 == 0 && uintptr_t(x) % 16 == 0 && uintptr_t(y) % 16 == 0;
    if (ncols == 10240 && nrows == 320 && aligned) {
        mul_mat_vec_hc_reduce<half, ncols_dst, 1><<<dim3(nrows), 128, 0, stream>>>(x, y, dst, stride_row, stride_col_y, stride_col_dst);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (ncols == 8192 && nrows == 256 && aligned && mul_mat_vec_f_block_size(8192, device) == 256) {
        mul_mat_vec_hc_reduce<half, ncols_dst, 1, 4096, true><<<dim3(nrows), 128, 0, stream>>>(x, y, dst, stride_row, stride_col_y, stride_col_dst);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    return false;
}

bool ggml_cuda_mul_mat_vec_hc_f16(int device, const half * x, const float * y, float * dst, int64_t ncols, int64_t nrows,
        int64_t ncols_dst, int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream) {
    switch (ncols_dst) {
        case 1: return hc_f16_launch<1>(device, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, stream);
        case 2: return hc_f16_launch<2>(device, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, stream);
        case 3: return hc_f16_launch<3>(device, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, stream);
        case 4: return hc_f16_launch<4>(device, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, stream);
        case 5: return hc_f16_launch<5>(device, x, y, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst, stream);
        default: return false;
    }
}

// Q8_0 weights: rows per block of the down projection and rows per warp of the up projection (F16 weights keep one
// row each, their production shapes)
#define HC_Q8_DOWN_ROWS 2
#define HC_Q8_UP_ROWS   4

template<typename W, int ncols_dst, int nrows>
static void hc_down_inject_launch_rows(
        const W * wd, int srd, const half * wi, int sri, int n_inject, int n_down, const float * y, int scy, float * dd, float * di,
        float scale, float bias, cudaStream_t stream) {
    if (n_down == 320) {
        mul_mat_vec_hc_down_inject<W, ncols_dst, nrows, 5120, false><<<dim3(n_down/nrows + n_inject), 128, 0, stream>>>(
            wd, wi, y, dd, di, n_down, srd, sri, scy, n_down, n_inject, scale, bias);
    } else {
        mul_mat_vec_hc_down_inject<W, ncols_dst, nrows, 4096, true><<<dim3(n_down/nrows + n_inject), 128, 0, stream>>>(
            wd, wi, y, dd, di, n_down, srd, sri, scy, n_down, n_inject, scale, bias);
    }
}

template<typename W, int ncols_dst>
static void hc_down_inject_launch_cols(
        const W * wd, int srd, const half * wi, int sri, int n_inject, int n_down, const float * y, int scy, float * dd, float * di,
        float scale, float bias, cudaStream_t stream) {
    constexpr int rows = std::is_same_v<W, half> ? 1 : HC_Q8_DOWN_ROWS;
    hc_down_inject_launch_rows<W, ncols_dst, rows>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream);
}

template<typename W>
static void hc_down_inject_launch(
        const W * wd, int srd, const ggml_tensor * w_inject, const ggml_tensor * x, float scale, float bias,
        ggml_tensor * down_dst, ggml_tensor * inject_dst, cudaStream_t stream) {
    const half  * wi = (const half *) w_inject->data;
    const float * y  = (const float *) x->data;
    float * dd = (float *) down_dst->data;
    float * di = (float *) inject_dst->data;
    const int n_inject = w_inject->ne[1];
    const int n_down = down_dst->ne[0];
    const int sri = w_inject->nb[1] / sizeof(half), scy = x->nb[1] / sizeof(float);
    switch (x->ne[1]) {
        case 1: hc_down_inject_launch_cols<W, 1>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream); break;
        case 2: hc_down_inject_launch_cols<W, 2>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream); break;
        case 3: hc_down_inject_launch_cols<W, 3>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream); break;
        case 4: hc_down_inject_launch_cols<W, 4>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream); break;
        case 5: hc_down_inject_launch_cols<W, 5>(wd, srd, wi, sri, n_inject, n_down, y, scy, dd, di, scale, bias, stream); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

template<int ncols_dst>
static void hc_q8_0_launch(const block_q8_0 * w, const float * y, float * d, bool down, int sr, int sy, int sd, cudaStream_t stream) {
    if (down) {
        mul_mat_vec_hc_reduce<block_q8_0, ncols_dst, HC_Q8_DOWN_ROWS><<<dim3(320/HC_Q8_DOWN_ROWS), 128, 0, stream>>>(w, y, d, sr, sy, sd);
    } else if (ncols_dst >= 2) {
        mul_mat_vec_hc_scatter<block_q8_0, ncols_dst, HC_Q8_UP_ROWS><<<dim3(10240/HC_Q8_UP_ROWS), dim3(32, 1), 0, stream>>>(w, y, d, sr, sy, sd);
    } else {
        mul_mat_vec_hc_warp<block_q8_0, ncols_dst, HC_Q8_UP_ROWS><<<dim3(10240/HC_Q8_UP_ROWS), dim3(32, 1), 0, stream>>>(w, y, d, sr, sy, sd);
    }
}

bool ggml_cuda_op_hc_down_inject(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_down, const ggml_tensor * w_inject, const ggml_tensor * x,
        float scale, float bias, ggml_tensor * down_dst, ggml_tensor * inject_dst) {
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    const int ncols_dst = x->ne[1];
    // the conditions under which mul_mat_vec_f runs the down projection as mul_mat_vec_hc_reduce; the inject projection
    // would run as the 256-thread block kernel, whose order that kernel reproduces for any number of rows. Flash-Next's
    // 10240 -> 320 (F16 or Q8_0) or Qwen4-35B-A3B's 8192 -> 256 (F16)
    const int64_t k = w_down->ne[0], n_down = w_down->ne[1];
    const bool shape = (k == 10240 && n_down == 320) || (k == 8192 && n_down == 256 && w_down->type == GGML_TYPE_F16);
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32 || !fast_fp16_available(cc) || !shape ||
            mul_mat_vec_f_block_size(k, device) != 256 ||
            (w_down->type != GGML_TYPE_F16 && w_down->type != GGML_TYPE_Q8_0) || w_inject->type != GGML_TYPE_F16 ||
            x->type != GGML_TYPE_F32 ||
            w_inject->ne[0] != k || w_inject->ne[1] < 1 ||
            w_inject->ne[1] > 8 || !ggml_is_matrix(w_down) || !ggml_is_matrix(w_inject) ||
            w_down->nb[0] != ggml_type_size(w_down->type) || w_inject->nb[0] != sizeof(half) || x->ne[0] != k ||
            x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || ncols_dst < 1 || ncols_dst > 5 ||
            (w_down->type == GGML_TYPE_F16 ? (w_down->nb[1] / sizeof(half)) % 8 != 0 : w_down->nb[1] != 320*sizeof(block_q8_0)) ||
            (w_inject->nb[1] / sizeof(half)) % 8 || (x->nb[1] / sizeof(float)) % 4 ||
            uintptr_t(w_down->data) % 16 || uintptr_t(w_inject->data) % 16 || uintptr_t(x->data) % 16 ||
            !ggml_is_contiguous(down_dst) || !ggml_is_contiguous(inject_dst) || down_dst->type != GGML_TYPE_F32 ||
            inject_dst->type != GGML_TYPE_F32 || ggml_nelements(down_dst) != n_down*ncols_dst || down_dst->ne[0] != n_down ||
            ggml_nelements(inject_dst) != w_inject->ne[1]*ncols_dst) {
        return false;
    }
    if (w_down->type == GGML_TYPE_Q8_0) {
        hc_down_inject_launch((const block_q8_0 *) w_down->data, w_down->nb[1] / sizeof(block_q8_0), w_inject, x, scale, bias,
                              down_dst, inject_dst, ctx.stream());
    } else {
        hc_down_inject_launch((const half *) w_down->data, w_down->nb[1] / sizeof(half), w_inject, x, scale, bias,
                              down_dst, inject_dst, ctx.stream());
    }
    return true;
}

// The hyper-connection mat-vecs with Q8_0 weights, run by the kernels mul_mat_vec_f takes for their F16 weights
// (mul_mat_vec_hc_reduce, mul_mat_vec_hc_scatter, mul_mat_vec_hc_warp) on the weights scaled in half precision.
bool ggml_cuda_mul_mat_vec_hc_q8_0(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    const int ncols_dst = src1->ne[1];
    const bool down = src0->ne[0] == 10240 && src0->ne[1] == 320;
    const bool up   = src0->ne[0] == 320   && src0->ne[1] == 10240;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32 || !fast_fp16_available(cc) ||
            src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !(down || up) ||
            (down && mul_mat_vec_f_block_size(10240, device) != 256) ||
            !ggml_is_matrix(src0) || src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] % sizeof(block_q8_0) ||
            src1->ne[0] != src0->ne[0] || src1->nb[0] != sizeof(float) || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            ncols_dst < 1 || ncols_dst > 5 || (src1->nb[1] / sizeof(float)) % 4 || uintptr_t(src1->data) % 16 ||
            src0->nb[1] != (down ? 320 : 10)*sizeof(block_q8_0) ||
            !ggml_is_contiguous(dst) || ggml_prec_get_acc(dst) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const block_q8_0 * w = (const block_q8_0 *) src0->data;
    const float * y = (const float *) src1->data;
    float * d = (float *) dst->data;
    const int sr = src0->nb[1] / sizeof(block_q8_0), sy = src1->nb[1] / sizeof(float), sd = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    switch (ncols_dst) {
        case 1: hc_q8_0_launch<1>(w, y, d, down, sr, sy, sd, stream); break;
        case 2: hc_q8_0_launch<2>(w, y, d, down, sr, sy, sd, stream); break;
        case 3: hc_q8_0_launch<3>(w, y, d, down, sr, sy, sd, stream); break;
        case 4: hc_q8_0_launch<4>(w, y, d, down, sr, sy, sd, stream); break;
        case 5: hc_q8_0_launch<5>(w, y, d, down, sr, sy, sd, stream); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
