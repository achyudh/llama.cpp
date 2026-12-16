// Part of unary.cu, included at its end: the RDNA4 fused unary kernels, which round as unary.cu's own ops do
#pragma once

#include "common-math.cuh"
#include "sigmoid-mul-add.cuh"

/* fused sigmoid + mul + add (a gated shared expert added to the routed output) */

// dst = other + x * sigmoid(g) with one g per row of x; each step rounds as the SIGMOID, MUL and ADD kernels do
static __global__ void sigmoid_mul_add_f32(const float * x, const float * g, const float * other, float * dst,
                                           const int64_t ncols, const int64_t k) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const float gate = op_sigmoid(g[i / ncols]);
    dst[i] = other[i] + ggml_cuda_fmul_rn(x[i], gate);
}

static bool sigmoid_mul_add_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_op_sigmoid_mul_add(ggml_backend_cuda_context & ctx, const ggml_tensor * sig, const ggml_tensor * mul,
                                  ggml_tensor * add) {
    const ggml_tensor * x     = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * other = add->src[0] == mul ? add->src[1] : add->src[0];
    const ggml_tensor * g     = sig->src[0];
    if ((mul->src[0] == sig) == (mul->src[1] == sig) || (add->src[0] == mul) == (add->src[1] == mul)) {
        return false;
    }
    for (const ggml_tensor * t : { g, sig, x, mul, other, (const ggml_tensor *) add }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(x, mul) || !ggml_are_same_shape(other, add) || !ggml_are_same_shape(mul, add) ||
            !ggml_are_same_shape(g, sig) || g->ne[0] != 1 || ggml_nrows(g) != ggml_nrows(x) || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    // each thread reads its elements before writing them, so only an exact alias of an input is safe
    for (const ggml_tensor * t : { x, other }) {
        if (t->data != add->data && sigmoid_mul_add_overlap(add, t)) {
            return false;
        }
    }
    if (sigmoid_mul_add_overlap(add, g)) {
        return false;
    }
    const int64_t k = ggml_nelements(add);
    const int num_blocks = (k + CUDA_SIGMOID_BLOCK_SIZE - 1) / CUDA_SIGMOID_BLOCK_SIZE;
    sigmoid_mul_add_f32<<<num_blocks, CUDA_SIGMOID_BLOCK_SIZE, 0, ctx.stream()>>>((const float *) x->data,
            (const float *) g->data, (const float *) other->data, (float *) add->data, x->ne[0], k);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
