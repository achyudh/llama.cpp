#pragma once

#include <cstdint>

// The environment switches of our EXL3 and Flash-Next additions in libllama, read once. Unset variables take the
// defaults below. Booleans take 0 or 1 and counts a non-negative integer; anything else throws std::invalid_argument.
struct llama_env_settings {
    // LLAMA_EXL3_MTP_DEVICE=0: the MTP layers' EXL3 experts stay in host memory like the trunk experts, for a smaller
    // VRAM budget; by default they go to the device if they fit (llama-model-exl3.cpp)
    bool exl3_mtp_device = true;

    // LLAMA_EXL3_ROUTED_PAIR=0: a MoE layer's routed EXL3 gate and up above 8 rows stay two ops instead of one paired op
    // (ggml_mul_mat_exl3_pair: one routing, one input read for both rotations, one GEMM launch per chunk; same logits)
    bool exl3_routed_pair = true;

    // LLAMA_EXPERT_STREAM: the smallest batch whose host EXL3 experts stream through the staging buffer
    // (llama-expert-stream.h); 0 turns streaming off
    int64_t expert_stream = 512;

    // LLAMA_EXPERT_STREAM_REUSE=0: streamed groups of 512 to 1024 rows upload every expert instead of taking the ones
    // the EXL3 MoE cache holds from its slots
    bool expert_stream_reuse = true;

    // LLAMA_MOE_CACHE_EXL3=0: no EXL3 MoE cache (the experts are then copied from host memory as needed)
    bool moe_cache_exl3 = true;

    // LLAMA_MOE_CACHE_LEND=0: the EXL3 MoE cache keeps experts in its own buffer only, not in lent storage
    bool moe_cache_lend = true;

    // LLAMA_MOE_CACHE_KV_LEND=0: ... and not in the attention KV rows past the cells in use
    bool moe_cache_kv_lend = true;

    // LLAMA_HC_Q8=0: the Flash-Next hyper-connection down and up projections stay F16 instead of loading as Q8_0
    // (changes logits)
    bool hc_q8 = true;

    // LLAMA_INDEXER_HOST_RAW=0: the raw indexer history of the compact pooled indexer stays in device memory instead
    // of mapped host memory
    bool indexer_host_raw = true;

    // LLAMA_ATTN_CHUNK: a ubatch of more rows attends in chunks of this many rows, each over the K/V cells a ubatch
    // ending at its last row would see, so that the attention of a large prefill ubatch matches that of ubatches of
    // this size (the QSA layers of qwen4exp); 0 attends over the whole ubatch at once
    int64_t attn_chunk = 4096;

    // LLAMA_NGRAM_OVERLAP=0: the n-gram rows of a prefill ubatch are gathered when its input is set, not ahead of it on
    // host threads while the previous ubatch computes
    bool ngram_overlap = true;

    // LLAMA_NGRAM_OVERLAP_THREADS: the host threads of that gather, at least 1
    int64_t ngram_overlap_threads = 4;
};

const llama_env_settings & llama_get_env_settings();
