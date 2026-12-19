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

    // GGML_CUDA_FATTN_TILED=0: a block per sparse prefill row (fs_attend_heads) in place of tiles of 4 rows over the
    // union of their cell lists with WMMA (fs_attend_tiled; changes logits: FP16 Q, K, V and P as in dense attention)
    bool fattn_tiled = true;

    // GGML_CUDA_FUSION_STRICT=1 (the default in debug builds): abort when one of our fusions matched but the memory
    // layout of its tensors (an overlap or an alignment) sends the nodes to their unfused kernels, which round
    // differently, so that a change to the allocation or the node order cannot change the output unnoticed
#ifdef NDEBUG
    bool fusion_strict = false;
#else
    bool fusion_strict = true;
#endif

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
