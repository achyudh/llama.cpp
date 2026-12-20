#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "fusion.cuh"
#include "moe-hc.cuh"

#include <cstdint>

// hc_post with an identity comb, then the grouped RMS norm of its result and the [ncols, hc] weight: one block per
// (token, stream) row, four columns per thread. Writes both the sum (the next residual) and the normed rows.
template <int ncols, bool gated>
static __global__ void hc_post_rms_norm_f32(const float4 * x, const float4 * residual, const float * post, const float4 * weight,
        float4 * sum, float4 * dst, int hc, float eps, float gate_in, float gate_out) {
    constexpr int ncols4 = ncols / 4;
    const int64_t row    = blockIdx.x;
    const int64_t token  = row / hc;
    const int     stream = row % hc;
    const int     tid    = threadIdx.x;
    __shared__ float s_sum[32];

    float p = post[row];
    if constexpr (gated) {
        p = ggml_cuda_hc_post_gate(p, gate_in, gate_out);
    }
    const float4 value = ggml_cuda_hc_post_identity(x[token * ncols4 + tid], residual[row * ncols4 + tid], p);
    sum[row * ncols4 + tid] = value;
    float tmp = value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w;
    tmp = block_reduce<block_reduce_method::SUM, ncols4>(tmp, s_sum);
    const float  scale = rsqrtf(tmp / ncols + eps);
    const float4 w     = weight[stream * ncols4 + tid];
    dst[row * ncols4 + tid] = make_float4(scale * value.x * w.x, scale * value.y * w.y, scale * value.z * w.z, scale * value.w * w.w);
}

// The routed MoE reduction (as moe_weighted_reduction_f32 computes it), the shared expert added to it, then hc_post with
// an identity comb on every stream [and the grouped RMS norm, as hc_post_rms_norm_f32]: one block per token, four
// columns per thread, so the reduced row stays in registers for all hc streams.
template <typename TE>
static __device__ __forceinline__ float4 moe_hc_expert(const void * experts, int64_t i4) {
    if constexpr (std::is_same_v<TE, half>) {
        const uint2 v = ((const uint2 *) experts)[i4];
        const float2 lo = __half22float2(*(const half2 *) &v.x), hi = __half22float2(*(const half2 *) &v.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) experts)[i4];
    }
}

template <int ncols, int n_used, bool gated, bool norm, typename TE = float>
static __global__ void moe_hc_f32(const void * experts, const float * expert_scale, const float * weights,
        const float4 * shared, const float4 * residual, const float * post, const float4 * norm_weight,
        float4 * sum, float4 * dst, int hc, float eps, float gate_in, float gate_out) {
    constexpr int ncols4 = ncols / 4;
    const int64_t token = blockIdx.x;
    const int     tid   = threadIdx.x;
    __shared__ float s_sum[32];

    const int64_t first = token * n_used;
    float4 x;
    {
        const float  s = expert_scale != nullptr ? expert_scale[first] : 1.0f;
        const float  w = weights[first];
        const float4 e = moe_hc_expert<TE>(experts, first * ncols4 + tid);
        x = make_float4((e.x * s) * w, (e.y * s) * w, (e.z * s) * w, (e.w * s) * w);
    }
#pragma unroll
    for (int j = 1; j < n_used; ++j) {
        const float  s = expert_scale != nullptr ? expert_scale[first + j] : 1.0f;
        const float  w = weights[first + j];
        const float4 e = moe_hc_expert<TE>(experts, (first + j) * ncols4 + tid);
        x.x += (e.x * s) * w;
        x.y += (e.y * s) * w;
        x.z += (e.z * s) * w;
        x.w += (e.w * s) * w;
    }
    const float4 sh = shared[token * ncols4 + tid];
    x = make_float4(x.x + sh.x, x.y + sh.y, x.z + sh.z, x.w + sh.w);

    for (int stream = 0; stream < hc; ++stream) {
        const int64_t row = token * hc + stream;
        float p = post[row];
        if constexpr (gated) {
            p = ggml_cuda_hc_post_gate(p, gate_in, gate_out);
        }
        const float4 value = ggml_cuda_hc_post_identity(x, residual[row * ncols4 + tid], p);
        sum[row * ncols4 + tid] = value;
        if constexpr (norm) {
            float tmp = value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w;
            tmp = block_reduce<block_reduce_method::SUM, ncols4>(tmp, s_sum);
            const float  scale = rsqrtf(tmp / ncols + eps);
            const float4 w     = norm_weight[stream * ncols4 + tid];
            dst[row * ncols4 + tid] = make_float4(scale * value.x * w.x, scale * value.y * w.y, scale * value.z * w.z, scale * value.w * w.w);
            // the next stream reuses the reduction's shared partials
            __syncthreads();
        }
    }
}

bool ggml_cuda_moe_hc_supported(int64_t ncols, int64_t n_used) {
    return (ncols == 2048 || ncols == 2560) && (n_used == 8 || n_used == 10);
}

template <int ncols, int n_used, typename TE>
static void moe_hc_launch(const ggml_cuda_moe_hc_args & a, float4 * sd, float4 * dd, cudaStream_t stream) {
    auto kernel = a.dst ? (a.gated ? moe_hc_f32<ncols, n_used, true, true, TE> : moe_hc_f32<ncols, n_used, false, true, TE>) :
                          (a.gated ? moe_hc_f32<ncols, n_used, true, false, TE> : moe_hc_f32<ncols, n_used, false, false, TE>);
    kernel<<<a.sum->ne[2], ncols / 4, 0, stream>>>(a.experts->data,
            a.expert_scale ? (const float *) a.expert_scale->data : nullptr, (const float *) a.weights->data,
            (const float4 *) a.shared->data, (const float4 *) a.residual->data, (const float *) a.post->data,
            a.norm_weight ? (const float4 *) a.norm_weight->data : nullptr, sd, dd, (int) a.sum->ne[1], a.eps, a.gate_in,
            a.gate_out);
}

void ggml_cuda_op_moe_hc(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_hc_args & a) {
    const int64_t ncols  = a.experts->ne[0];
    const int64_t n_used = a.experts->ne[1];
    GGML_ASSERT(ggml_cuda_moe_hc_supported(ncols, n_used));
    cudaStream_t stream = ctx.stream();

    // An output on memory of an input other than its exact residual alias, or the norm output on the sum's: the inputs
    // are dead after this block in graph order, so the allocator may reuse them (the next block's norm on the previous
    // combine, at the last layer of a graph that outputs every row), but other rows still read them. Such an output goes
    // to a pool copy first, as in ggml_cuda_op_hc_post_rms_norm.
    auto clashes = [&](const ggml_tensor * out) {
        if (out->data != a.residual->data && ggml_cuda_tensors_overlap(out, a.residual)) {
            return true;
        }
        for (const ggml_tensor * t : { a.experts, a.expert_scale, a.weights, a.shared, a.post, a.norm_weight }) {
            if (t && ggml_cuda_tensors_overlap(out, t)) {
                return true;
            }
        }
        return false;
    };
    const bool stage_sum = clashes(a.sum), stage_dst = a.dst && (clashes(a.dst) || ggml_cuda_tensors_overlap(a.sum, a.dst));
    ggml_cuda_pool_alloc<float> sum_copy(ctx.pool()), dst_copy(ctx.pool());
    float4 * sd = (float4 *) (stage_sum ? sum_copy.alloc(ggml_nelements(a.sum)) : a.sum->data);
    float4 * dd = !a.dst ? nullptr : (float4 *) (stage_dst ? dst_copy.alloc(ggml_nelements(a.dst)) : a.dst->data);

    if (a.experts_f16) {
        GGML_ASSERT(ncols == 2560 && n_used == 10);
        moe_hc_launch<2560, 10, half>(a, sd, dd, stream);
    } else if (ncols == 2560) {
        n_used == 10 ? moe_hc_launch<2560, 10, float>(a, sd, dd, stream) : moe_hc_launch<2560, 8, float>(a, sd, dd, stream);
    } else {
        n_used == 10 ? moe_hc_launch<2048, 10, float>(a, sd, dd, stream) : moe_hc_launch<2048, 8, float>(a, sd, dd, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    if (stage_sum) {
        CUDA_CHECK(cudaMemcpyAsync(a.sum->data, sd, ggml_nbytes(a.sum), cudaMemcpyDeviceToDevice, stream));
    }
    if (stage_dst) {
        CUDA_CHECK(cudaMemcpyAsync(a.dst->data, dd, ggml_nbytes(a.dst), cudaMemcpyDeviceToDevice, stream));
    }
}

bool ggml_cuda_hc_post_rms_norm_supported(int64_t ncols) {
    return ncols == 2048 || ncols == 2560;
}

void ggml_cuda_op_hc_post_rms_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * residual,
        const ggml_tensor * post, const ggml_tensor * weight, ggml_tensor * sum, ggml_tensor * dst,
        float eps, bool gated, float gate_in, float gate_out) {
    const int64_t ncols = sum->ne[0];
    const int     hc    = (int) sum->ne[1];
    const int64_t rows  = sum->ne[1] * sum->ne[2];
    GGML_ASSERT(ggml_cuda_hc_post_rms_norm_supported(ncols) && rows <= INT_MAX);

    // An output on memory of an input other than its exact residual alias: the input is dead after this node in graph
    // order, so the allocator may reuse it, but other blocks still read it. Such an output goes to a pool copy first.
    auto clashes = [&](const ggml_tensor * out) {
        return (out->data != residual->data && ggml_cuda_tensors_overlap(out, residual)) || ggml_cuda_tensors_overlap(out, x) ||
            ggml_cuda_tensors_overlap(out, post) || ggml_cuda_tensors_overlap(out, weight);
    };
    const bool stage_sum = clashes(sum), stage_dst = clashes(dst);
    ggml_cuda_pool_alloc<float> sum_copy(ctx.pool()), dst_copy(ctx.pool());

    const float4 * xd = (const float4 *) x->data;
    const float4 * rd = (const float4 *) residual->data;
    const float *  pd = (const float *) post->data;
    const float4 * wd = (const float4 *) weight->data;
    float4 *       sd = (float4 *) (stage_sum ? sum_copy.alloc(ggml_nelements(sum)) : sum->data);
    float4 *       dd = (float4 *) (stage_dst ? dst_copy.alloc(ggml_nelements(dst)) : dst->data);
    cudaStream_t   stream = ctx.stream();
    if (ncols == 2560) {
        auto kernel = gated ? hc_post_rms_norm_f32<2560, true> : hc_post_rms_norm_f32<2560, false>;
        kernel<<<rows, 2560 / 4, 0, stream>>>(xd, rd, pd, wd, sd, dd, hc, eps, gate_in, gate_out);
    } else {
        auto kernel = gated ? hc_post_rms_norm_f32<2048, true> : hc_post_rms_norm_f32<2048, false>;
        kernel<<<rows, 2048 / 4, 0, stream>>>(xd, rd, pd, wd, sd, dd, hc, eps, gate_in, gate_out);
    }
    CUDA_CHECK(cudaGetLastError());
    if (stage_sum) {
        CUDA_CHECK(cudaMemcpyAsync(sum->data, sd, ggml_nbytes(sum), cudaMemcpyDeviceToDevice, stream));
    }
    if (stage_dst) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, dd, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, stream));
    }
}
