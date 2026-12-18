#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"

// fewer rows go through mmf or BLAS
#define GGML_CUDA_MUL_MAT_WMMA_MIN_ROWS 64

// F16 x F32 matrix multiplication on RDNA4 through the FP16 WMMA GEMM of the EXL3 projections, for batches where it
// beats the BLAS path (rocBLAS FP16 runs at about 12 TFLOPS on gfx1201). GGML_CUDA_DISABLE_MUL_MAT_WMMA=1 turns it off.
bool ggml_cuda_should_use_mul_mat_wmma(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// The up projection of a qwen4exp hyper-connection mix (w_up [320, 4 * n_embd], F16 or HC Q8_0) fused with the gated
// dsv4_hc_pre that reads its output: writes mixed [n_embd, m] = mix_scale * sum over the 4 streams of xn * sigmoid(gate),
// not the gate; xn is [n_embd, 4, m], contiguous. Bit-identical to the matmul and dsv4_hc_pre.
void ggml_cuda_hc_mix_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo,
                           const ggml_tensor * xn, ggml_tensor * mixed, float mix_scale);
