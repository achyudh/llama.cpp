#include "mul-mat-wmma.cuh"
#include "gemm-wmma.cuh"
#include "env-settings.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "mmvf-hc.cuh"

bool ggml_cuda_should_use_mul_mat_wmma(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#ifdef GGML_USE_HIP
    if (!ggml_cuda_get_env_settings().mul_mat_wmma || !GGML_CUDA_CC_IS_RDNA4(cc) || cc >= GGML_CUDA_CC_OFFSET_AMD + 0x1300 || src0->type != GGML_TYPE_F16 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t k = src0->ne[0], n = src0->ne[1], m = src1->ne[1];
    // one matrix each, rows contiguous; K in pairs of 32-wide steps and 16-byte rows; 32-bit buffer offsets
    return src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        m >= GGML_CUDA_MUL_MAT_WMMA_MIN_ROWS && k % 64 == 0 &&
        n * k * 2 < INT32_MAX && m * k * 4 < INT32_MAX;
#else
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#endif
}

void ggml_cuda_mul_mat_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    const int k = src0->ne[0], n = src0->ne[1], m = src1->ne[1];
    cudaStream_t stream = ctx.stream();
    // the GEMM reads the FP32 activations and converts them on their way to LDS
    const int blocks = ((n + gemm_wmma::BN - 1) / gemm_wmma::BN) * ((m + 127) / 128);
    gemm_f16_wmma<128, false, float><<<blocks, gemm_wmma::THREADS, 0, stream>>>(
        (const float *) src1->data, (const half *) src0->data, nullptr, (float *) dst->data, m, n, k, 0);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("the WMMA matrix multiplication requires the ROCm backend");
#endif
}

void ggml_cuda_hc_mix_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * w_up, const ggml_tensor * lo,
                           const ggml_tensor * xn, ggml_tensor * mixed, float mix_scale) {
#ifdef GGML_USE_HIP
    const int k = w_up->ne[0], n = w_up->ne[1], m = lo->ne[1];
    cudaStream_t stream = ctx.stream();
    // Q8_0 weights (LLAMA_HC_Q8) on a dequantized copy, as ggml_cuda_mul_mat runs them at this width
    ggml_cuda_pool_alloc<half> w16(ctx.pool());
    const half * w = (const half *) w_up->data;
    if (ggml_cuda_is_hc_q8_0_weight(w_up)) {
        w16.alloc(ggml_nelements(w_up));
        ggml_get_to_fp16_cuda(GGML_TYPE_Q8_0)(w_up->data, w16.get(), ggml_nelements(w_up), stream);
        w = w16.get();
    }
    // mixed may take lo's memory (dead after the matmul in graph order): then it is written to a scratch and copied
    const bool staged = ggml_cuda_tensors_overlap(mixed, lo);
    ggml_cuda_pool_alloc<float> scratch(ctx.pool());
    gemm_wmma_hc_args hc;
    hc.n_embd    = (int) (n / 4);
    hc.mixed     = staged ? scratch.alloc(ggml_nelements(mixed)) : (float *) mixed->data;
    hc.mixed_nb1 = mixed->nb[1] / sizeof(float);
    hc.mix_scale = mix_scale;
    hc.xn        = (const float *) xn->data;
    const int blocks = (n / gemm_wmma::BN) * ((m + 127) / 128);
    gemm_f16_wmma_hc<128, GEMM_WMMA_HC_MIX><<<blocks, gemm_wmma::THREADS, 0, stream>>>(
        (const float *) lo->data, w, nullptr, m, n, k, hc);
    CUDA_CHECK(cudaGetLastError());
    if (staged) {
        CUDA_CHECK(cudaMemcpyAsync(mixed->data, hc.mixed, ggml_nbytes(mixed), cudaMemcpyDeviceToDevice, stream));
    }
#else
    GGML_UNUSED_VARS(ctx, w_up, lo, xn, mixed, mix_scale);
    GGML_ABORT("the WMMA matrix multiplication requires the ROCm backend");
#endif
}
