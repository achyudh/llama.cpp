#pragma once

#include "llama-moe-cache.h"

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_cparams;
struct llama_model;
struct llama_memory_i;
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
// - graph (llm_graph_params::exl3): build_lookup in build_moe_ffn, build_mm_id for the experts it gave slots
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

private:
    llama_exl3_runtime() = default;

    // a graph of a draft context was allocated by sched, which may share the compute buffer the cache lends from
    void shared_graph_allocated(ggml_backend_sched_t sched);

    llama_exl3_runtime * parent = nullptr;

    // declared in this order so that the stream, which reads cache slots, is freed first
    std::unique_ptr<llama_moe_cache_exl3> cache;
    std::unique_ptr<llama_expert_stream>  stream;

    // the ids last read by copy, reset for each ubatch
    const ggml_tensor *  copy_ids = nullptr;
    std::vector<int32_t> copy_ids_data;
    std::vector<bool>    copy_used;
};

using llama_exl3_runtime_ptr = std::unique_ptr<llama_exl3_runtime>;
