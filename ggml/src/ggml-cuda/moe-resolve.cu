#include "moe-resolve.cuh"

#include "ggml-exl3.h"
#include "ggml-moe-resolve.h"

// GGML_OP_MOE_RESOLVE (ggml_moe_resolve): one block picks the experts that take the layer's tickets and writes their
// fill addresses. On HIP each thread ranks one assignment; elsewhere one thread runs the host selection
// (ggml_moe_resolve_select). Both give the same choices.
#ifdef GGML_USE_HIP
static __global__ void moe_resolve_kernel(const int32_t * ids, int n_ids, int n_experts, const int64_t * ready,
        const int64_t * history, int32_t * records, int64_t * dst) {
    const int t = threadIdx.x;
    const uint64_t tick = t == 0 ? wall_clock64() : 0;
    __shared__ int experts[GGML_MOE_RESOLVE_MAX_IDS];
    __shared__ int counts[GGML_MOE_RESOLVE_MAX_IDS];
    __shared__ float heat[GGML_MOE_RESOLVE_MAX_IDS];
    __shared__ int64_t ages[GGML_MOE_RESOLVE_MAX_IDS];
    for (int i = t; i < n_experts*9; i += blockDim.x) { dst[i] = 0; }
    for (int i = t; i < GGML_MOE_RESOLVE_RECORDS; i += blockDim.x) { records[i] = -1; }
    for (int i = t; i < n_ids; i += blockDim.x) { records[i] = ids[i]; }
    if (t < n_ids && t < GGML_MOE_RESOLVE_MAX_IDS) { experts[t] = ids[t]; }
    __syncthreads();
    if (t == 0) {
        memcpy(records + 165, &tick, sizeof(tick));
        memcpy(records + 161, ready + 2, 2*sizeof(int64_t));
    }
    const bool invalid = n_ids < 1 || n_ids > GGML_MOE_RESOLVE_MAX_IDS ||
        ready[0] < 0 || ready[0] > GGML_MOE_RESOLVE_MAX_IDS || (ready[1] != 0 && ready[1] != 8) ||
        (t < n_ids && (experts[t] < 0 || experts[t] >= n_experts));
    if (__syncthreads_or(invalid)) {
        if (t == 0) { records[160] = 1; }
        return;
    }
    int count = 0;
    float score = 0;
    int64_t age = 0;
    bool nonfinite = false;
    if (t < n_ids) {
        const int expert = experts[t];
        bool first = true;
        for (int i = 0; i < n_ids; ++i) {
            if (experts[i] == expert) {
                ++count;
                if (i < t) { first = false; }
            }
        }
        const uint32_t bits = history[3*expert];
        float prior;
        memcpy(&prior, &bits, sizeof(prior));
        volatile float decayed = prior*0.90f;
        for (int i = 0; i < count; ++i) { decayed = decayed + 1.0f; }
        score = decayed;
        nonfinite = !isfinite(score);
        age = history[3*expert+1];
        if (!first || history[3*expert+2] || (ready[1] && age > ready[1])) { count = 0; }
        counts[t] = count;
        heat[t] = score;
        ages[t] = age;
    }
    // Nonfinite heat has no total order. Preserve the serial selector's behavior.
    if (__syncthreads_or(nonfinite)) {
        if (t == 0) {
            records[160] = 0;
            for (int slot = 0; slot < ready[0]; ++slot) {
                int best = -1;
                for (int i = 0; i < n_ids; ++i) {
                    if (counts[i] && (best < 0 || counts[i] > counts[best] || (counts[i] == counts[best] &&
                            (heat[i] > heat[best] || (heat[i] == heat[best] &&
                            (ages[i] < ages[best] || (ages[i] == ages[best] && experts[i] < experts[best]))))))) { best = i; }
                }
                if (best < 0) { break; }
                const int expert = experts[best];
                records[80+slot] = expert;
                counts[best] = 0;
                for (int j = 0; j < 9; ++j) { dst[9*expert+j] = ready[10*(slot+1)+j]; }
            }
        }
        return;
    }
    if (t == 0) { records[160] = 0; }
    if (count == 0) { return; }
    int rank = 0;
    const int expert = experts[t];
    for (int i = 0; i < n_ids; ++i) {
        if (counts[i] > count || (counts[i] == count &&
                (heat[i] > score || (heat[i] == score &&
                (ages[i] < age || (ages[i] == age && experts[i] < expert)))))) { ++rank; }
    }
    if (rank < ready[0]) {
        records[80+rank] = expert;
        for (int j = 0; j < 9; ++j) { dst[9*expert+j] = ready[10*(rank+1)+j]; }
    }
}
#else
static __global__ void moe_resolve_kernel(const int32_t * ids, int n_ids, int n_experts, const int64_t * ready,
        const int64_t * history, int32_t * records, int64_t * dst) {
#ifdef GGML_USE_HIP
    const uint64_t tick = threadIdx.x == 0 ? wall_clock64() : 0;
#else
    const uint64_t tick = 0;
#endif
    for (int i = threadIdx.x; i < n_experts*9; i += blockDim.x) { dst[i] = 0; }
    for (int i = threadIdx.x; i < GGML_MOE_RESOLVE_RECORDS; i += blockDim.x) { records[i] = -1; }
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) { records[i] = ids[i]; }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    memcpy(records + 165, &tick, sizeof(tick));
    memcpy(records + 161, ready + 2, 2*sizeof(int64_t));
    records[160] = ready[0] < 0 || ready[0] > GGML_MOE_RESOLVE_MAX_IDS || (ready[1] != 0 && ready[1] != 8) ? 1 :
        ggml_moe_resolve_select(ids, n_ids, n_experts, history, ready[0], ready[1], records + 80);
    if (records[160]) { return; }
    for (int i = 0; i < ready[0]; ++i) {
        if (records[80+i] < 0) { continue; }
        for (int j = 0; j < 9; ++j) { dst[9*records[80+i]+j] = ready[10*(i+1)+j]; }
    }
}

#endif

void ggml_cuda_op_moe_resolve(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_moe_resolve_supported(dst));
    moe_resolve_kernel<<<1, 128, 0, ctx.stream()>>>((const int32_t *) dst->src[0]->data, ggml_nelements(dst->src[0]), dst->ne[1],
        (const int64_t *) dst->src[2]->data, (const int64_t *) dst->src[3]->data, (int32_t *) dst->src[4]->data, (int64_t *) dst->data);
}
