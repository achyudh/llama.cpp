#include "common-context.cuh"
#include "mm.cuh"

#define MMVF_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVF kernels.

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// The down projection (10240 -> 320) of a Flash-Next hyper-connection mix with the scale and SiLU after it,
// silu(scale*(w_down x) + bias) into down_dst, and the inject projection w_inject x (1-8 rows) of the same input into
// inject_dst, in one launch, at 1-5 columns of x; bit-identical to the matmuls run as mmvf with FP16 accumulation and
// scale_f32<silu>, for matmuls of default precision. w_down is F16 or Q8_0 (as ggml_cuda_mul_mat_vec_hc_q8_0 runs it). False (nothing launched) when mmvf would not take its reduction
// kernel for the down projection.
bool ggml_cuda_op_hc_down_inject(
    ggml_backend_cuda_context & ctx, const ggml_tensor * w_down, const ggml_tensor * w_inject, const ggml_tensor * x,
    float scale, float bias, ggml_tensor * down_dst, ggml_tensor * inject_dst);

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, ggml_type type_dst, int cc, int warp_size, int64_t ne11,
    bool mul_mat_id, int64_t nchannels_y = 1);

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
