#pragma once

#include <cstdint>

// The environment switches of our RDNA4 and EXL3 paths in the CUDA backend, read once. Unset variables take the
// defaults below (production). Booleans take 0 or 1 and counts a non-negative integer; anything else aborts.
struct ggml_cuda_env_settings {
    // GGML_CUDA_EXL3_F16_EXPERTS=1: routed EXL3 expert outputs in FP16 for the fused MoE reduction (changes logits)
    bool exl3_f16_experts = false;

    // GGML_CUDA_FATTN_SPARSE=0: dense attention in place of the sparse kernels, to compare against (KL checks)
    bool fattn_sparse = true;

    // GGML_CUDA_FATTN_SPARSE_MIN_KV: the K/V length from which a prefill takes the sparse kernel; dense attention costs
    // about n_kv per query, the sparse kernel about n_kv_max
    int64_t fattn_sparse_min_kv = 12288;

    // GGML_CUDA_GDN_MMA=0: the scalar gated delta net recurrence in place of the chunked WMMA kernels on RDNA4
    bool gdn_mma = true;

    // GGML_HIP_GRAPH_LEVELS=0: no level-wise launches in captured graphs. They depend on two DEBUG_HIP settings of the
    // HIP runtime (see graph-levels.cu), so this is the way out if a ROCm version changes them.
    bool graph_levels = true;

    // GGML_CUDA_DISABLE_MUL_MAT_WMMA (set to anything, as upstream's GGML_CUDA_DISABLE_* are): F16 matrix
    // multiplications go through upstream's paths instead of the EXL3 WMMA GEMM, to tell the two apart
    bool mul_mat_wmma = true;
};

const ggml_cuda_env_settings & ggml_cuda_get_env_settings();
