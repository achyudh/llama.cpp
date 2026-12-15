#include "common-context.cuh"
#include "ggml.h"

// the [SCALE ->] SIGMOID -> SCALE weight of a gated hc_post
static __device__ __forceinline__ float ggml_cuda_hc_post_gate(float p, float scale_in, float scale_out) {
    return scale_out * (1.0f / (1.0f + expf(-(scale_in * p))));
}

// identity comb: one stream of dst = x * p + residual
static __device__ __forceinline__ float4 ggml_cuda_hc_post_identity(float4 x, float4 residual, float p) {
    return make_float4(x.x * p + residual.x, x.y * p + residual.y, x.z * p + residual.z, x.w * p + residual.w);
}

// RDNA4 paths of hc_post with an identity comb: four columns per thread (prefill), and fused with the RMS norm after it
// (ggml_cuda_op_hc_post_rms_norm), and the MoE reduction fused with hc_post (ggml_cuda_op_moe_hc); true on RDNA4
bool ggml_cuda_hc_post_fusion_enabled(int device);

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
