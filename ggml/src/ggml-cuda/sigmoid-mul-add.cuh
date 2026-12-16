#pragma once

#include "common-context.cuh"

// ADD(other, MUL(x, SIGMOID(g))) with one g per row of x; false (nothing launched) if the nodes do not qualify
bool ggml_cuda_op_sigmoid_mul_add(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, const ggml_tensor * mul,
                                  ggml_tensor * add);
