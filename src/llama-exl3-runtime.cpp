#include "llama-exl3-runtime.h"

#include "llama-cparams.h"
#include "llama-expert-stream.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-moe-cache-exl3.h"

#include <stdexcept>

namespace {

// a node that reads the expert tensor t: the bank or one of the scales of an EXL3 projection, or the bank of a
// MUL_MAT_ID; its selected experts are src[4] and src[2]
bool reads_experts(const ggml_tensor * node, const ggml_tensor * t) {
    if (node->op == GGML_OP_MUL_MAT_EXL3) {
        return node->src[0] == t || node->src[2] == t || node->src[3] == t;
    }
    return node->op == GGML_OP_MUL_MAT_ID && node->src[0] == t;
}

const ggml_tensor * expert_ids(const ggml_tensor * node) {
    return node->src[node->op == GGML_OP_MUL_MAT_EXL3 ? 4 : 2];
}

} // namespace

llama_exl3_runtime_ptr llama_exl3_runtime::create(
        const llama_model & model,
        const llama_cparams & cparams,
        llama_memory_i * memory,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        llama_exl3_runtime * parent) {
    if (model.exl3.empty() || model.no_alloc()) {
        return nullptr;
    }
    llama_exl3_runtime_ptr rt(new llama_exl3_runtime());
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        rt->parent = parent;
        return rt;
    }
    if (cparams.moe_cache_size > 0) {
        rt->cache = llama_moe_cache_exl3_create(model, backends, bufts, cparams.moe_cache_size);
        auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory);
        if (rt->cache && hybrid && hybrid->get_mem_attn()) {
            rt->cache->attach_kv(*hybrid->get_mem_attn());
        }
    }
    rt->stream = llama_expert_stream_create(model, backends);
    return rt;
}

llama_exl3_runtime::~llama_exl3_runtime() = default;

void llama_exl3_runtime::begin_ubatch(int64_t n_tokens) {
    copy_ids = nullptr;
    copy_ids_data.clear();
    copy_used.clear();

    // a batch that streams takes the staging buffer back from the cache; the others lend it, once the stream has
    // finished with it (its resident reuse reads cache slots, so it ends before a step that can change them)
    if (stream) {
        if (stream->streams(n_tokens)) {
            if (cache) {
                cache->lend_staging(nullptr);
            }
            stream->set_borrowed(false);
        } else {
            stream->close_sources();
            if (cache) {
                stream->set_borrowed(true);
                cache->lend_staging(stream->staging_buffer());
            }
        }
    }
    if (cache) {
        cache->begin_step(n_tokens);
    }
}

void llama_exl3_runtime::graph_allocated(ggml_backend_sched_t sched, int64_t n_tokens) {
    if (parent) {
        parent->shared_graph_allocated(sched);
    }
    // the compute buffer above the graph's use is lent to the cache
    if (cache && stream) {
        ggml_backend_t gpu = stream->get_backend();
        cache->fit_compute(ggml_backend_sched_get_buffer(sched, gpu), ggml_backend_sched_get_planned_size(sched, gpu));
    }
    if (stream) {
        stream->prepare_sources(cache.get(), n_tokens);
    }
}

void llama_exl3_runtime::shared_graph_allocated(ggml_backend_sched_t sched) {
    if (!cache || !stream) {
        return;
    }
    // the draft context has its own backend instance of the cache's device
    ggml_backend_dev_t dev = ggml_backend_get_device(stream->get_backend());
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == dev) {
            cache->fit_compute_shared(ggml_backend_sched_get_buffer(sched, backend),
                ggml_backend_sched_get_planned_size(sched, backend));
        }
    }
}

void llama_exl3_runtime::graph_done(ggml_cgraph * graph) {
    if (cache) {
        cache->end_step(graph);
    }
}

void llama_exl3_runtime::graph_failed() {
    if (cache) {
        cache->abort_step();
    }
}

bool llama_exl3_runtime::copy(ggml_backend_sched_t sched, ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (!reads_experts(node, dst)) {
        return false;
    }

    // with n_copies > 1, the scheduler shares one device copy across splits, so later passes would miss experts
    if (ggml_backend_sched_get_n_copies(sched) > 1) {
        return false;
    }

    const ggml_tensor * ids = expert_ids(node);
    if (!ids) {
        return false;
    }
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    // wide batches: the whole tensor, streamed in while the previous layer computed
    if (stream && stream->copy(backend, src, dst, ids->ne[1])) {
        return true;
    }

    // the experts of a MUL_MAT_ID that does not stream are copied by the caller
    if (node->op != GGML_OP_MUL_MAT_EXL3) {
        return false;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != copy_ids || (int64_t) copy_used.size() != n_expert) {
        copy_ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, copy_ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        copy_used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = copy_ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                copy_used[id] = true;
            }
        }

        copy_ids = ids;
    }

    // runs of used experts: the ones in the cache are copied from device memory, the others are uploaded
    // (an EXL3 expert needs no padding after it, unlike the MMQ experts of the caller's copy)
    for (int64_t first = 0; first < n_expert; ) {
        if (!copy_used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && copy_used[last + 1]) {
            last++;
        }

        int64_t next = first;
        for (int64_t e = first; e <= last && cache; ) {
            const int64_t n = cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        const size_t offset = next*expert_size;
        const size_t size   = (last + 1 - next)*expert_size;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

ggml_tensor * llama_exl3_runtime::alias(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * node) const {
    if (!stream || !reads_experts(node, src)) {
        return nullptr;
    }
    const ggml_tensor * ids = expert_ids(node);
    return ids && ggml_nelements(ids) > 0 ? stream->alias(backend, src, ids->ne[1]) : nullptr;
}

void llama_exl3_runtime::retire_compute(ggml_backend_buffer_t buffer) {
    if (cache) {
        cache->retire_compute(buffer);
    }
}

llama_moe_cache_lookup llama_exl3_runtime::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    return cache ? cache->build_lookup(g, layer, selected_experts) : llama_moe_cache_lookup{};
}

ggml_tensor * llama_exl3_runtime::build_mm_id(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * slots) const {
    if (!cache) {
        throw std::runtime_error("EXL3 expert slots without an EXL3 MoE cache");
    }
    return cache->build_mm_id(g, w, cur, slots);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_exl3_runtime::memory_breakdown() const {
    return cache ? cache->memory_breakdown() : std::map<ggml_backend_buffer_type_t, size_t>{};
}
