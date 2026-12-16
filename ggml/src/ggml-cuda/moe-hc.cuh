#pragma once

#include "common-context.cuh"

// RDNA4 prefill kernels of the hyper-connection combine (moe-hc.cu), run by the fusions in fusion-rdna4.cuh

// hc_post (identity comb, F32) -> RMS_NORM -> MUL by the [ncols, hc] weight in one kernel; writes sum (the hc_post
// node) and dst (the MUL node). post is the raw weight when gated (gate_in/gate_out of the sigmoid chain).
bool ggml_cuda_hc_post_rms_norm_supported(int64_t ncols);
void ggml_cuda_op_hc_post_rms_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * residual,
        const ggml_tensor * post, const ggml_tensor * weight, ggml_tensor * sum, ggml_tensor * dst,
        float eps, bool gated, float gate_in, float gate_out);

// the routed MoE reduction -> ADD of the shared expert -> hc_post (identity comb, F32) [-> RMS_NORM -> MUL by the
// [ncols, hc] weight] in one kernel; writes sum (the hc_post node) and dst (the MUL node, if norm_weight is set)
struct ggml_cuda_moe_hc_args {
    const ggml_tensor * experts;
    const ggml_tensor * expert_scale;
    const ggml_tensor * weights;
    const ggml_tensor * shared;
    const ggml_tensor * residual;
    const ggml_tensor * post;
    const ggml_tensor * norm_weight;
    ggml_tensor * sum;
    ggml_tensor * dst;
    float eps;
    float gate_in;
    float gate_out;
    bool gated;
    bool experts_f16 = false; // experts holds FP16 rows (a routed EXL3 output, ggml_cuda_mark_exl3_f16_experts)
};

bool ggml_cuda_moe_hc_supported(int64_t ncols, int64_t n_used);
void ggml_cuda_op_moe_hc(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_hc_args & args);
