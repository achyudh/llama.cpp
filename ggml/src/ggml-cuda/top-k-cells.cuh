#pragma once

#include "common-context.cuh"

// ggml_top_k_cells, the I32 form of GGML_OP_TOP_K_MASK (top-k-cells.cu): the kept cells of each row in ascending order,
// -1 after them
void ggml_cuda_op_top_k_cells(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
