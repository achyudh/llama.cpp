#pragma once

#include "llama-moe-cache.h"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <vector>

// The MoE cache of EXL3 experts (llama_moe_cache_exl3, llama-moe-cache-exl3.cpp): the packed experts of host-resident
// layers in slots of a device buffer, addressed through slot tables, so that a projection reads each expert from its
// slot or, if it is not cached, from registered host memory.
//
// One step of up to 8 rows (decode, drafts): before the graph, each layer gets tickets, the cache slots the policy
// would evict next, and the tables of the layer are published (slot or host address of every expert); in the graph, a
// GGML_OP_MOE_RESOLVE per layer gives some of the misses the tickets, and the expert projections write those experts
// into the ticket slots while they decode them; after the graph, the results are read back once, the filled experts
// are admitted and the policy (upstream's ClassLRU) is updated. Wider batches read the cached experts from their slots
// through the scheduler's weight copies (copy_experts) and change nothing.
//
// Besides its own buffer, the cache keeps experts in lent storage: the expert stream's staging buffer while no batch
// streams, the part of the compute buffer a graph does not use, and the attention KV rows past the cells in use. The
// slots there join the policy when lent and lose their experts when given back.
//
// LLAMA_MOE_CACHE_EXL3=0 disables it (the experts are then copied from host memory as needed), LLAMA_MOE_CACHE_LEND=0
// keeps it out of lent storage, LLAMA_MOE_CACHE_KV_LEND=0 out of the KV rows.

struct llama_layer;
class llama_kv_cache;

// the expert tensors of a layer in the cache's order (gate, up, down; each packed, suh, svh), or false if the layer does
// not have separate EXL3 gate, up and down experts in host memory
bool llama_moe_cache_exl3_layer_experts(const llama_model & model, const llama_layer & layer, std::vector<ggml_tensor *> & experts);

// Not a llama_moe_cache: upstream's MoE cache is off for EXL3 models, and only the EXL3 runtime (llama-exl3-runtime.h)
// calls this. It reuses upstream's lookup and layer types from llama-moe-cache.h.
class llama_moe_cache_exl3 {
public:
    virtual ~llama_moe_cache_exl3() = default;

    // the step of a ubatch of n_tokens tokens: begin_step before its graph is built, then end_step after it ran (throws
    // if the readback fails) or abort_step if it failed
    virtual void begin_step(int64_t n_tokens) = 0;
    virtual void end_step(ggml_cgraph * graph) = 0;
    virtual void abort_step() = 0;

    // the resolver of the selected experts of a layer, built after the expert input and before the expert projections
    // returns no slots if the layer does not read its experts from the cache for this ubatch
    virtual llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer,
            ggml_tensor * selected_experts) const = 0;

    // the projection of the experts of w selected by slots (from build_lookup): [n_out, n_expert_used, n_tokens]
    virtual ggml_tensor * build_mm_id(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * slots) const = 0;

    // for wide batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the
    // scheduler's copy dst of w; returns the number of experts copied, 0 if expert e is not in the cache
    virtual int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) = 0;

    // for the expert stream's resident reuse: the device address of each expert of the packed host tensor w that the
    // cache holds on backend, nullptr for the others; false if the cache does not hold w
    virtual bool stream_sources(ggml_backend_t backend, const ggml_tensor * w, std::vector<const void *> & sources) const = 0;
    // the packed bytes the cache holds on backend
    virtual size_t stream_capacity(ggml_backend_t backend) const = 0;

    // storage lent to the cache:
    // - the expert stream's staging buffer, while no batch streams (nullptr takes it back; the stream has drained)
    virtual void lend_staging(ggml_backend_buffer_t buffer) = 0;
    // - the compute buffer above what the allocated graph plans to use, before the graph runs
    virtual void fit_compute(ggml_backend_buffer_t buffer, size_t planned) = 0;
    // - the compute buffer is about to be replaced (the scheduler's buffer replacement callback)
    virtual void retire_compute(ggml_backend_buffer_t buffer) = 0;
    // - a graph of another context allocated in the same compute buffer (a draft context) plans to use this much of it,
    //   before it runs: the slots below that are given back, and no later step lends them; never lends more
    virtual void fit_compute_shared(ggml_backend_buffer_t buffer, size_t planned) = 0;
    // - the attention KV rows past the cells in use, for as long as the cache lives (once, after both are made)
    virtual void attach_kv(llama_kv_cache & kv) = 0;
    // called before compute or KV slots are reclaimed (drains external readers such as expert stream reuse)
    virtual void set_before_reclaim(std::function<void()> fn) = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;
};

using llama_moe_cache_exl3_ptr = std::unique_ptr<llama_moe_cache_exl3>;

// nullptr if the model has no EXL3 experts that this cache supports on the backends (the reason is logged)
llama_moe_cache_exl3_ptr llama_moe_cache_exl3_create(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        size_t size);
