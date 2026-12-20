#pragma once

#include "llama-moe-cache.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
struct llama_memory_i;
struct llama_memory_context_i;
struct llama_ubatch;

// rows of the EXL3 n-gram table gathered ahead of a ubatch: ids are the table rows of its first tokens, in the order the
// n-gram input computes them; the input takes the rows only if its own ids are a prefix of these
struct llama_ngram_lookahead {
    std::vector<int32_t> ids;
    std::shared_future<std::shared_ptr<const std::vector<ggml_fp16_t>>> rows; // ple_head_dim values per id
};
struct llm_graph_context;
class llama_expert_stream;
class llama_moe_cache_exl3;

// The per-context runtime of a model whose EXL3 experts are in host memory: the EXL3 MoE cache
// (llama-moe-cache-exl3.h), the expert stream (llama-expert-stream.h) and the storage the context lends the cache.
//
// It is not a llama_moe_cache, and upstream's MoE cache stays off for EXL3 models, so upstream code never reaches it.
// The context and the graph call it at these points only:
// - context: create; begin_ubatch, graph_allocated, then graph_done or graph_failed around each ubatch; first in the
//   scheduler's copy callback, and as the alias and buffer replacement callbacks; memory_breakdown
// - graph (llm_graph_params::exl3): build_lookup in build_moe_ffn, build_mm_id for the experts it gave slots, and the
//   n-gram rows gathered ahead (ngram_rows) for the PLE input of qwen4exp
//
// The n-gram lookahead (llama_env_settings::ngram_overlap): the EXL3 n-gram table does not fit in RAM next to the host
// experts, so a prefill ubatch's rows mostly come from disk. While a prefill ubatch computes, host threads gather the
// rows of the next one: the next ubatch of the decode call or, after the last, the first of the caller's next call (the
// hint, llama_set_ngram_hint).
class llama_exl3_runtime {
public:
    // nullptr for a model without EXL3 weights or one that is not allocated. A draft context gets no cache or stream: it
    // copies the experts its graphs read from host memory (the MTP experts with LLAMA_EXL3_MTP_DEVICE=0), and keeps the
    // compute buffer the cache of parent (the runtime of the context it drafts for) lends out of its graphs' way
    static std::unique_ptr<llama_exl3_runtime> create(
            const llama_model & model,
            const llama_cparams & cparams,
            llama_memory_i * memory,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            llama_exl3_runtime * parent);

    ~llama_exl3_runtime();

    // before the graph of a ubatch of n_tokens tokens is built
    void begin_ubatch(int64_t n_tokens);
    // after it is allocated, before its inputs are set
    void graph_allocated(ggml_backend_sched_t sched, int64_t n_tokens);
    // after it ran: graph_done (throws if the cache step fails), or graph_failed
    void graph_done(ggml_cgraph * graph);
    void graph_failed();

    // the scheduler's copy callback for the expert tensors of MUL_MAT_EXL3 and streamed MUL_MAT_ID nodes: true if dst
    // now holds src, false to leave the copy to the caller
    bool copy(ggml_backend_sched_t sched, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
    // the scheduler's alias callback: the staged tensor that its copy of src for node can alias, or nullptr
    ggml_tensor * alias(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * node) const;
    // the scheduler's buffer replacement callback
    void retire_compute(ggml_backend_buffer_t buffer);

    // the cache lookup of the selected experts of a layer (as llama_moe_cache::build_lookup), no slots if not cached
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;
    // the projection of the experts of w selected by the slots of build_lookup
    ggml_tensor * build_mm_id(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * slots) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // the n-gram lookahead: the predecessors a hint needs (0 when it is off), the caller's next decode call, the start
    // of a decode call (the hint holds for it only), and after the inputs of each of its ubatches are set
    uint32_t ngram_hint_history() const;
    // gather the rows of the first ubatch of the caller's next decode call now (llama_ngram_prefetch)
    void ngram_prefetch(const llama_token * tokens, uint32_t n_tokens, const llama_token * prev, uint32_t n_prev);
    void set_ngram_hint(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, uint32_t n_tokens,
                        const llama_token * prev, uint32_t n_prev);
    void begin_decode();
    void inputs_set(const llama_ubatch & ubatch, const llama_memory_context_i * mctx);
    // the rows last gathered ahead, nullptr if none
    std::shared_ptr<const llama_ngram_lookahead> ngram_rows() const { return ngram_ahead; }

private:
    llama_exl3_runtime() = default;

    // a graph of a draft context was allocated by sched, which may share the compute buffer the cache lends from
    void shared_graph_allocated(ggml_backend_sched_t sched);

    llama_exl3_runtime * parent = nullptr;

    struct ngram_hint_t {
        llama_seq_id             seq_id = 0;
        llama_pos                pos    = -1; // of tokens[0]
        std::vector<llama_token> tokens;
        std::vector<llama_token> prev;        // the predecessors of tokens[0], oldest first, LLAMA_TOKEN_NULL if none
    };
    const llama_model * model = nullptr;
    bool                ngram_on = false;
    uint32_t            n_ubatch = 0;
    ngram_hint_t        ngram_hint;      // for the caller's next decode call
    ngram_hint_t        ngram_hint_call; // for the current one
    std::shared_ptr<const llama_ngram_lookahead> ngram_ahead;

    // gathers the rows of tokens [n_tokens], whose predecessors are prev [n_prev], on host threads
    void ngram_launch(const llama_token * tokens, uint32_t n_tokens, const llama_token * prev, uint32_t n_prev);

    // declared in this order so that the stream, which reads cache slots, is freed first
    std::unique_ptr<llama_moe_cache_exl3> cache;
    std::unique_ptr<llama_expert_stream>  stream;

    // the ids last read by copy, reset for each ubatch
    const ggml_tensor *  copy_ids = nullptr;
    std::vector<int32_t> copy_ids_data;
    std::vector<bool>    copy_used;
};

using llama_exl3_runtime_ptr = std::unique_ptr<llama_exl3_runtime>;
