#pragma once

// Per-context state of the RDNA4/EXL3 fusions (fusion-rdna4.cuh), held by ggml_backend_cuda_context as rdna4.

#include "ggml.h"

#include <unordered_set>

struct ggml_cuda_rdna4_context {
    // routed EXL3 outputs written as FP16 for the fused MoE reduction that reads them (GGML_CUDA_EXL3_F16_EXPERTS)
    std::unordered_set<const ggml_tensor *> exl3_f16_out;
};
