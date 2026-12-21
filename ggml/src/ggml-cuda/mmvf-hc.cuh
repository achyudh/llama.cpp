#pragma once

#include "common-context.cuh"

#include <cstdint>

// The RDNA4 kernels of the hyper-connection mat-vecs (mmvf-hc.cu): Flash-Next's 320 <-> 10240, Qwen4-35B-A3B's 256 <-> 8192

// the block size mul_mat_vec_f picks for ncols columns (defined in mmvf.cu); the HC kernels reproduce its sums
int64_t mul_mat_vec_f_block_size(int64_t ncols, int device);

// mul_mat_vec_f's F16 expansion (320 -> 10240, 256 -> 8192) or reduction (10240 -> 320, 8192 -> 256) of a hyper-connection mix at 1-5 columns on
// RDNA4, without fusion, ids, channels or samples; false (nothing launched) for other shapes
bool ggml_cuda_mul_mat_vec_hc_f16(int device, const half * x, const float * y, float * dst, int64_t ncols, int64_t nrows,
        int64_t ncols_dst, int64_t stride_row, int64_t stride_col_y, int64_t stride_col_dst, cudaStream_t stream);

// The down projection (10240 -> 320, or 8192 -> 256 with F16 weights) of a hyper-connection mix with the scale and SiLU after it,
// silu(scale*(w_down x) + bias) into down_dst, and the inject projection w_inject x (1-8 rows) of the same input into
// inject_dst, in one launch, at 1-5 columns of x; bit-identical to the matmuls run as mmvf with FP16 accumulation and
// scale_f32<silu>, for matmuls of default precision. w_down is F16 or Q8_0 (as ggml_cuda_mul_mat_vec_hc_q8_0 runs it). False (nothing launched) when mmvf would not take its reduction
// kernel for the down projection.
bool ggml_cuda_op_hc_down_inject(
    ggml_backend_cuda_context & ctx, const ggml_tensor * w_down, const ggml_tensor * w_inject, const ggml_tensor * x,
    float scale, float bias, ggml_tensor * down_dst, ggml_tensor * inject_dst);


// The down (10240 -> 320) and up (320 -> 10240) projections of a Flash-Next hyper-connection mix with Q8_0 weights at 1-5
// columns, as mmvf runs them on F16 weights (FP16 accumulation, same reduction order) on the Q8_0 weights scaled in
// half precision. False (nothing launched) for other shapes or when mmvf would not take its HC kernels.
bool ggml_cuda_mul_mat_vec_hc_q8_0(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// the Q8_0 down (10240 -> 320) and up (320 -> 10240) projections of a Flash-Next hyper-connection mix (LLAMA_HC_Q8)
static inline bool ggml_cuda_is_hc_q8_0_weight(const ggml_tensor * w) {
    return w->type == GGML_TYPE_Q8_0 && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
        ((w->ne[0] == 10240 && w->ne[1] == 320) || (w->ne[0] == 320 && w->ne[1] == 10240));
}

// the F16 matrix those weights scale to, with its data at data
static inline ggml_tensor ggml_cuda_hc_q8_0_as_f16(const ggml_tensor * w, void * data) {
    ggml_tensor t = *w;
    t.type  = GGML_TYPE_F16;
    t.nb[0] = sizeof(half);
    t.nb[1] = t.ne[0]*sizeof(half);
    t.nb[2] = t.nb[1]*t.ne[1];
    t.nb[3] = t.nb[2];
    t.data  = data;
    return t;
}
