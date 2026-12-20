#include "ggml.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "convert.cuh"

#include <cstdlib>
#include <cstring>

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
template<typename W, int ncols_dst, int rows_per_warp>
static __global__ void mul_mat_vec_hc_warp(
        const W * weights, const float * input, float * dst,
        int stride_row, int stride_col_input, int stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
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
            float sum[ncols_dst] = {0.0f};
#pragma unroll
            for (int group = 0; group < 5; ++group) {
                const half2 weight = hc_weight2(w, group*warp_size + lane);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    half2 product = {0.0f, 0.0f};
                    product += weight * value(group, j);
                    float partial = __low2float(product) + __high2float(product);
                    partial = warp_reduce_sum<warp_size>(partial);
                    // Keep the five original warp sums in the same padded reduction lanes.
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

// For 10240 columns the block kernel uses 256 threads, each accumulating 20 half2 products, and reduces 8 warp sums.
// Here each of the 128 threads carries two of those streams: a 16-thread subgroup holds one original warp. Returns the
// sum of column j of row r in out[r] of lane j < ncols_dst of the first warp (the other lanes get 0). With nrows > 1 the
// block reduces consecutive rows (stride_row apart) from each load of the inputs, every row in the same order.
template<typename W, int ncols_dst, int nrows>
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
    for (int col = tid*streams; col < 5120; col += 256) {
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
            float v[streams];
#pragma unroll
            for (int r = 0; r < streams; ++r) {
                v[r] = warp_reduce_sum<warp_size/streams>(__low2float(sum[i][j][r]) + __high2float(sum[i][j][r]));
            }
            // The subgroup keeps XOR steps 16/8/4/2; the local sum keeps the final XOR 1 step.
            const float value = v[0] + v[1];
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

template<typename W, int ncols_dst, int nrows>
static __global__ void mul_mat_vec_hc_reduce(
        const W * weights, const float * input, float * dst,
        int stride_row, int stride_col_input, int stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (warp_size == 32) {
#ifdef FP16_AVAILABLE
        const int row0 = blockIdx.x*nrows;
        float value[nrows];
        mul_mat_vec_hc_reduce_rows<W, ncols_dst, nrows>(weights + int64_t(row0)*stride_row, stride_row, input, stride_col_input, value);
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
// reduces it, which is also the block kernel's order for the 10240-column inject rows. Down blocks reduce nrows rows.
template<typename W, int ncols_dst, int nrows>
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
            mul_mat_vec_hc_reduce_rows<W, ncols_dst, nrows>(w_down + int64_t(row0)*stride_row_down, stride_row_down, input, stride_col_input, value);
            if (j < ncols_dst) {
#pragma unroll
                for (int i = 0; i < nrows; ++i) {
                    down_dst[int64_t(j)*stride_col_down + row0 + i] = ggml_cuda_op_silu_single(scale * value[i] + bias);
                }
            }
        } else {
            const int row = blockIdx.x - n_down_blocks;
            float value[1];
            mul_mat_vec_hc_reduce_rows<half, ncols_dst, 1>(w_inject + int64_t(row)*stride_row_inject, stride_row_inject, input, stride_col_input, value);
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

static bool mul_mat_vec_hc_reduce_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMV_HC_REDUCE");
        GGML_ASSERT(!value || !strcmp(value, "0") || !strcmp(value, "1"));
        return !value || !strcmp(value, "1");
    }();
    return enabled;
}

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float, typename T_dst = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    static_assert(std::is_same_v<T_dst, float> || (std::is_same_v<T_dst, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 dst needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    T_dst         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_bias_bf16 = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        if constexpr (!std::is_same_v<T_dst, float> && !is_multi_token_id) {
            // a BF16 result can have a BF16 bias (e.g. the residual), MUL_MAT_ID gets an F32 one
            use_bias_bf16 = use_bias && fusion.x_bias_type == GGML_TYPE_BF16;
            use_bias      = use_bias && !use_bias_bf16;
        }
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                [[maybe_unused]] float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[tid*stride_col_dst + row] = 0.0f;
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }
        if (use_bias_bf16) {
            // a BF16 bias has the layout of dst
            const int64_t i_bias = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst + tid*stride_col_dst + row;
            value += ggml_cuda_cast<float>(static_cast<const nv_bfloat16 *>(fusion.x_bias)[i_bias]);
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = ggml_cuda_cast<T_dst>(value);

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_bias_bf16, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

#if !defined(GGML_USE_HIP)
// one warp per row at niter == 1; lane 0 replays mul_mat_vec_f's cross-warp reduction, so results are bitwise equal
template <int nw>
static __global__ void mul_mat_vec_f_bf16_warp_rows(
        const nv_bfloat16 * x_ptr, const float * y_ptr, const float * x_bias, float * dst_ptr,
        const int ncols2, const int nrows, const int stride_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "the replayed butterfly assumes 32 lanes");
    static_assert(nw >= 2 && nw <= 8, "the replayed butterfly covers at most 8 warps");

    const nv_bfloat16 * GGML_CUDA_RESTRICT x   = x_ptr;
    const float       * GGML_CUDA_RESTRICT y   = y_ptr;
    float             * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int row  = blockIdx.x*(blockDim.x/warp_size) + threadIdx.x/warp_size;
    const int lane = threadIdx.x % warp_size;

    ggml_cuda_pdl_sync();
    if (row >= nrows) {
        return;
    }

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + int64_t(row)*stride_row);
    const float2       * y2 = (const float2 *) y;

    float sumw[nw];
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        float sumf = 0.0f;
        const int col2 = w*warp_size + lane;
        if (col2 < ncols2) {
            const nv_bfloat162 tmpx = x2[col2];
            const float2       tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumw[w] = sumf;
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int w = 0; w < nw; ++w) {
        sumw[w] = warp_reduce_sum<warp_size, true>(sumw[w]);
    }

    if (lane != 0) {
        return;
    }

    // replays warp_reduce_sum over mul_mat_vec_f's buf_iw: offsets 16 and 8 add the zero lanes (+ 0.0f keeps signed zeros equal), offsets 4, 2 and 1 combine the warp sums
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = ((j < nw ? sumw[j] : 0.0f) + 0.0f) + 0.0f;
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = v[j] + v[j ^ offset];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = t[j];
        }
    }

    float value = v[0];
    if (x_bias) {
        value += x_bias[row];
    }
    dst[row] = value;
}
#endif // !defined(GGML_USE_HIP)

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float,
    typename T_dst = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y, T_dst>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y, T_dst>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}


// the block size of mul_mat_vec_f: the fewest iterations over ncols, at the smallest size that reaches them
static int64_t mul_mat_vec_f_block_size(const int64_t ncols, const int device) {
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best;
}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float, typename T_dst = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    const int64_t block_size_best = mul_mat_vec_f_block_size(ncols, device);
    const int64_t niter_best      = (ncols + 2*block_size_best - 1) / (2*block_size_best);
    GGML_UNUSED(niter_best);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

    // The block size loop below picks 160 threads for 320 columns, one half2 product per thread and five warp sums; one warp per
    // output reproduces those sums and their padded reduction without block barriers (Flash-Next hyper-connection expansion).
    // 2-5 columns reduce the 5*ncols warp sums with one reduce-scatter (same sums, bit-identical). GGML_CUDA_MMV_HC_WARPS=0
    // selects the block kernel and 1 the warp kernel for every width, for comparisons
    if constexpr (std::is_same_v<T, half> && std::is_same_v<type_acc, half> && std::is_same_v<T_y, float> && std::is_same_v<T_dst, float> &&
                  ncols_dst <= 5) {
        if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) && warp_size == 32 &&
                ncols == 320 && nrows == 10240 && !has_fusion && !ids &&
                nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
                nsamples_x == 1 && nsamples_dst == 1 && nsamples_or_ntokens == 1) {
            static const int hc_warp = [] {
                const char * value = std::getenv("GGML_CUDA_MMV_HC_WARPS");
                GGML_ASSERT(!value || !strcmp(value, "0") || !strcmp(value, "1") || !strcmp(value, "2"));
                return value ? atoi(value) : 2;
            }();
            if (hc_warp == 2 && ncols_dst >= 2) {
                mul_mat_vec_hc_scatter<half, ncols_dst, 1><<<dim3(nrows), dim3(warp_size, 1), 0, stream>>>(
                    x, y, dst, stride_row, stride_col_y, stride_col_dst);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (hc_warp) {
                mul_mat_vec_hc_warp<half, ncols_dst, 1><<<dim3(nrows), dim3(warp_size, 1), 0, stream>>>(
                    x, y, dst, stride_row, stride_col_y, stride_col_dst);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
    }

    // Flash-Next hyper-connection reduction: the hard-coded 5120 half2 columns and 128 threads keep the block kernel's
    // 256 streams and reduction order (see mul_mat_vec_hc_reduce). GGML_CUDA_MMV_HC_REDUCE=0 selects the block kernel
    if constexpr (std::is_same_v<T, half> && std::is_same_v<type_acc, half> && std::is_same_v<T_y, float> && std::is_same_v<T_dst, float> &&
                  ncols_dst <= 5) {
        if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) && warp_size == 32 &&
                ncols == 10240 && nrows == 320 && !has_fusion && !ids &&
                stride_row % 8 == 0 && stride_col_y % 4 == 0 && uintptr_t(x) % 16 == 0 && uintptr_t(y) % 16 == 0 &&
                nchannels_x == 1 && nchannels_y == 1 && nchannels_dst == 1 &&
                nsamples_x == 1 && nsamples_dst == 1 && nsamples_or_ntokens == 1) {
            if (mul_mat_vec_hc_reduce_enabled()) {
                mul_mat_vec_hc_reduce<half, ncols_dst, 1><<<dim3(nrows), 128, 0, stream>>>(x, y, dst, stride_row, stride_col_y, stride_col_dst);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
    }

#if !defined(GGML_USE_HIP)
    if constexpr (ncols_dst == 1 && !is_multi_token_id && std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> &&
                  std::is_same_v<T_dst, float>) {
        // short BF16 rows (e.g. a vocab-wide projection of a small rank): one warp per row instead of a block-wide reduction through shared memory
        if (warp_size == 32 && !ids && niter_best == 1 && block_size_best > warp_size && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale) {
            constexpr int rows_per_block = 8;
            const ggml_cuda_kernel_launch_params launch_params = {
                dim3((nrows + rows_per_block - 1) / rows_per_block, 1, 1), dim3(rows_per_block*warp_size, 1, 1), 0, stream};
            const float * x_bias = (const float *) fusion.x_bias;
            switch (block_size_best / warp_size) {
                case 2: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<2>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 3: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<3>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 4: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<4>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 5: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<5>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 6: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<6>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 7: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<7>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                case 8: ggml_cuda_kernel_launch(mul_mat_vec_f_bf16_warp_rows<8>, launch_params, x, y, x_bias, dst, ncols/2, nrows, stride_row); return;
                default: break;
            }
        }
    }
#endif // !defined(GGML_USE_HIP)


    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Q8_0 weights: rows per block of the down projection and rows per warp of the up projection (F16 weights keep one
// row each, their production shapes)
#define HC_Q8_DOWN_ROWS 2
#define HC_Q8_UP_ROWS   4

template<typename W, int ncols_dst, int nrows>
static void hc_down_inject_launch_rows(
        const W * wd, int srd, const half * wi, int sri, int n_inject, const float * y, int scy, float * dd, float * di,
        float scale, float bias, cudaStream_t stream) {
    const int n_down = 320;
    mul_mat_vec_hc_down_inject<W, ncols_dst, nrows><<<dim3(n_down/nrows + n_inject), 128, 0, stream>>>(
        wd, wi, y, dd, di, n_down, srd, sri, scy, n_down, n_inject, scale, bias);
}

template<typename W, int ncols_dst>
static void hc_down_inject_launch_cols(
        const W * wd, int srd, const half * wi, int sri, int n_inject, const float * y, int scy, float * dd, float * di,
        float scale, float bias, cudaStream_t stream) {
    constexpr int rows = std::is_same_v<W, half> ? 1 : HC_Q8_DOWN_ROWS;
    hc_down_inject_launch_rows<W, ncols_dst, rows>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream);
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
    const int sri = w_inject->nb[1] / sizeof(half), scy = x->nb[1] / sizeof(float);
    switch (x->ne[1]) {
        case 1: hc_down_inject_launch_cols<W, 1>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream); break;
        case 2: hc_down_inject_launch_cols<W, 2>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream); break;
        case 3: hc_down_inject_launch_cols<W, 3>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream); break;
        case 4: hc_down_inject_launch_cols<W, 4>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream); break;
        case 5: hc_down_inject_launch_cols<W, 5>(wd, srd, wi, sri, n_inject, y, scy, dd, di, scale, bias, stream); break;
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
    // would run as the 256-thread block kernel, whose order that kernel reproduces for any number of rows
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || ggml_cuda_info().devices[device].warp_size != 32 || !fast_fp16_available(cc) ||
            !mul_mat_vec_hc_reduce_enabled() || mul_mat_vec_f_block_size(10240, device) != 256 ||
            (w_down->type != GGML_TYPE_F16 && w_down->type != GGML_TYPE_Q8_0) || w_inject->type != GGML_TYPE_F16 ||
            x->type != GGML_TYPE_F32 ||
            w_down->ne[0] != 10240 || w_down->ne[1] != 320 || w_inject->ne[0] != 10240 || w_inject->ne[1] < 1 ||
            w_inject->ne[1] > 8 || !ggml_is_matrix(w_down) || !ggml_is_matrix(w_inject) ||
            w_down->nb[0] != ggml_type_size(w_down->type) || w_inject->nb[0] != sizeof(half) || x->ne[0] != 10240 ||
            x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || ncols_dst < 1 || ncols_dst > 5 ||
            (w_down->type == GGML_TYPE_F16 ? (w_down->nb[1] / sizeof(half)) % 8 != 0 : w_down->nb[1] != 320*sizeof(block_q8_0)) ||
            (w_inject->nb[1] / sizeof(half)) % 8 || (x->nb[1] / sizeof(float)) % 4 ||
            uintptr_t(w_down->data) % 16 || uintptr_t(w_inject->data) % 16 || uintptr_t(x->data) % 16 ||
            !ggml_is_contiguous(down_dst) || !ggml_is_contiguous(inject_dst) || down_dst->type != GGML_TYPE_F32 ||
            inject_dst->type != GGML_TYPE_F32 || ggml_nelements(down_dst) != 320*ncols_dst ||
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
            (down && (!mul_mat_vec_hc_reduce_enabled() || mul_mat_vec_f_block_size(10240, device) != 256)) ||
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

template <typename T, typename type_acc, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y, typename T_dst>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 and a BF16 dst only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32 ||
                       ( dst->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // BF16 and FP8 weights: an F32 or a BF16 src1, an F32 or a BF16 dst
    const auto launch_bf16_fp8 = [&](const auto * src0_d) {
        const auto launch = [&](const auto * y, auto * d) {
            mul_mat_vec_f_cuda(src0_d, y, ids_d, fusion_local, d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        };
        if (src1->type == GGML_TYPE_BF16) {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const nv_bfloat16 *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const nv_bfloat16 *) src1->data, (float *) dst->data);
            }
        } else {
            if (dst->type == GGML_TYPE_BF16) {
                launch((const float *) src1->data, (nv_bfloat16 *) dst->data);
            } else {
                launch((const float *) src1->data, (float *) dst->data);
            }
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            launch_bf16_fp8((const nv_bfloat16 *) src0->data);
        } break;
        case GGML_TYPE_F8_E4M3: {
            launch_bf16_fp8((const ggml_fp8_e4m3_t *) src0->data);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int cc, int warp_size, int64_t ne11,
        bool mul_mat_id, int64_t nchannels_y) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 and writes a BF16 dst only for BF16 and FP8 weights
    if ((type_src1 == GGML_TYPE_BF16 || type_dst == GGML_TYPE_BF16) && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
    const bool src0_mmf   = src0_small && ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false);

    // MMF uses 32 rows per block, so a matrix with few rows leaves most SMs idle: with a long K, MMVF (one block per row) is faster at small batch sizes while rows x batch is small relative to the SM count
    // F32 only when src0 and src1 are 2D, because the budget does not count channels
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && src0_mmf && src0_ne[0] >= 1024 &&
            (type_src0 == GGML_TYPE_BF16 || (type_src0 == GGML_TYPE_F32 && src0_ne[2]*src0_ne[3] == 1 && nchannels_y == 1))) {
        const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
        const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        // F32 MMF runs as TF32 at half the BF16 MMA rate, so F32 keeps the 8-column limit below cc 12.0 too (measured on an RTX 3090 Ti)
        const int64_t max_ncols = (blackwell || type_src0 == GGML_TYPE_F32) ? MMVF_MAX_BATCH_SIZE : 5;
        const int64_t max_k     = blackwell ? 6144 : 4096;
        if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
            return true;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !src0_mmf) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}
