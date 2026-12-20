#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"

void ggml_cuda_op_moe_resolve(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
