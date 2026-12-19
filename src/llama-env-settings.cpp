#include "llama-env-settings.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

static bool env_flag(const char * name, bool value) {
    const char * env = std::getenv(name);
    if (env == nullptr) {
        return value;
    }
    if (std::strcmp(env, "0") != 0 && std::strcmp(env, "1") != 0) {
        throw std::invalid_argument(std::string(name) + " must be 0 or 1, not \"" + env + "\"");
    }
    return std::strcmp(env, "1") == 0;
}

static int64_t env_count(const char * name, int64_t value, int64_t min = 0) {
    const char * env = std::getenv(name);
    if (env == nullptr) {
        return value;
    }
    char * end = nullptr;
    const long long n = std::strtoll(env, &end, 10);
    if (end == env || *end || n < min) {
        throw std::invalid_argument(std::string(name) + " must be an integer of at least " + std::to_string(min) +
                                    ", not \"" + env + "\"");
    }
    return n;
}

const llama_env_settings & llama_get_env_settings() {
    static const llama_env_settings settings = [] {
        llama_env_settings s;
        s.exl3_mtp_device       = env_flag ("LLAMA_EXL3_MTP_DEVICE",       s.exl3_mtp_device);
        s.exl3_routed_pair      = env_flag ("LLAMA_EXL3_ROUTED_PAIR",      s.exl3_routed_pair);
        s.expert_stream         = env_count("LLAMA_EXPERT_STREAM",         s.expert_stream);
        s.expert_stream_reuse   = env_flag ("LLAMA_EXPERT_STREAM_REUSE",   s.expert_stream_reuse);
        s.moe_cache_exl3        = env_flag ("LLAMA_MOE_CACHE_EXL3",        s.moe_cache_exl3);
        s.moe_cache_lend        = env_flag ("LLAMA_MOE_CACHE_LEND",        s.moe_cache_lend);
        s.moe_cache_kv_lend     = env_flag ("LLAMA_MOE_CACHE_KV_LEND",     s.moe_cache_kv_lend);
        s.hc_q8                 = env_flag ("LLAMA_HC_Q8",                 s.hc_q8);
        s.indexer_host_raw      = env_flag ("LLAMA_INDEXER_HOST_RAW",      s.indexer_host_raw);
        s.attn_chunk            = env_count("LLAMA_ATTN_CHUNK",            s.attn_chunk);
        s.ngram_overlap         = env_flag ("LLAMA_NGRAM_OVERLAP",         s.ngram_overlap);
        s.ngram_overlap_threads = env_count("LLAMA_NGRAM_OVERLAP_THREADS", s.ngram_overlap_threads, 1);
        return s;
    }();
    return settings;
}
