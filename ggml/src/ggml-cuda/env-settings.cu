#include "env-settings.cuh"

#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>

static bool env_flag(const char * name, bool value) {
    const char * env = getenv(name);
    if (env == nullptr) {
        return value;
    }
    if (strcmp(env, "0") != 0 && strcmp(env, "1") != 0) {
        GGML_ABORT("%s must be 0 or 1, not \"%s\"", name, env);
    }
    return strcmp(env, "1") == 0;
}

static int64_t env_count(const char * name, int64_t value) {
    const char * env = getenv(name);
    if (env == nullptr) {
        return value;
    }
    char * end = nullptr;
    const long long n = strtoll(env, &end, 10);
    if (end == env || *end || n < 0) {
        GGML_ABORT("%s must be a non-negative integer, not \"%s\"", name, env);
    }
    return n;
}

const ggml_cuda_env_settings & ggml_cuda_get_env_settings() {
    static const ggml_cuda_env_settings settings = [] {
        ggml_cuda_env_settings s;
        s.exl3_f16_experts    = env_flag ("GGML_CUDA_EXL3_F16_EXPERTS",    s.exl3_f16_experts);
        s.fattn_sparse        = env_flag ("GGML_CUDA_FATTN_SPARSE",        s.fattn_sparse);
        s.fattn_sparse_min_kv = env_count("GGML_CUDA_FATTN_SPARSE_MIN_KV", s.fattn_sparse_min_kv);
        s.fattn_tiled         = env_flag ("GGML_CUDA_FATTN_TILED",         s.fattn_tiled);
        s.fusion_strict       = env_flag ("GGML_CUDA_FUSION_STRICT",       s.fusion_strict);
        s.gdn_mma             = env_flag ("GGML_CUDA_GDN_MMA",             s.gdn_mma);
        s.graph_levels        = env_flag ("GGML_HIP_GRAPH_LEVELS",         s.graph_levels);
        s.mul_mat_wmma        = getenv("GGML_CUDA_DISABLE_MUL_MAT_WMMA") == nullptr;
        return s;
    }();
    return settings;
}
