#pragma once

#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_MOE_INLINE static __host__ __device__ __forceinline__
#else
#define GGML_MOE_INLINE static inline
#endif

#define GGML_MOE_RESOLVE_MAX_IDS 80
#define GGML_MOE_RESOLVE_RECORDS 167

// History rows contain FP32 heat bits, prior-demand age and snapshot residency.
GGML_MOE_INLINE int ggml_moe_resolve_select(const int32_t * ids, int n_ids, int n_experts,
        const int64_t * history, int n_ready, int recent, int32_t * choices) {
    int unique[GGML_MOE_RESOLVE_MAX_IDS], counts[GGML_MOE_RESOLVE_MAX_IDS], n_unique = 0;
    float heat[GGML_MOE_RESOLVE_MAX_IDS];
    if (n_ids < 1 || n_ids > GGML_MOE_RESOLVE_MAX_IDS || n_ready < 0 || n_ready > GGML_MOE_RESOLVE_MAX_IDS ||
            (recent != 0 && recent != 8)) { return 1; }
    for (int i = 0; i < n_ready; ++i) { choices[i] = -1; }
    for (int i = 0; i < n_ids; ++i) {
        if (ids[i] < 0 || ids[i] >= n_experts) { return 1; }
        int j = 0;
        while (j < n_unique && unique[j] != ids[i]) { ++j; }
        if (j == n_unique) { unique[j] = ids[i]; counts[j] = 0; ++n_unique; }
        ++counts[j];
    }
    for (int j = 0; j < n_unique; ++j) {
        uint32_t bits = (uint32_t) history[3*unique[j]];
        float prior;
        memcpy(&prior, &bits, sizeof(prior));
        // Round the decay before the individual assignment additions on both backends.
        volatile float score = prior*0.90f;
        for (int i = 0; i < counts[j]; ++i) { score = score + 1.0f; }
        heat[j] = score;
    }
    for (int slot = 0; slot < n_ready; ++slot) {
        int best = -1;
        for (int j = 0; j < n_unique; ++j) {
            const int e = unique[j];
            if (counts[j] == 0 || history[3*e+2] || (recent && history[3*e+1] > recent)) { continue; }
            if (best < 0 || counts[j] > counts[best] || (counts[j] == counts[best] &&
                    (heat[j] > heat[best] || (heat[j] == heat[best] &&
                    (history[3*e+1] < history[3*unique[best]+1] ||
                    (history[3*e+1] == history[3*unique[best]+1] && e < unique[best])))))) { best = j; }
        }
        if (best < 0) { break; }
        choices[slot] = unique[best];
        counts[best] = 0;
    }
    return 0;
}

#undef GGML_MOE_INLINE
