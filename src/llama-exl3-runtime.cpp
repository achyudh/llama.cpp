#include "llama-exl3-runtime.h"

#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-env-settings.h"
#include "llama-expert-stream.h"
#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-moe-cache-exl3.h"

#include "ggml-exl3.h"

#include <algorithm>
#include <stdexcept>

namespace {

// a node that reads the expert tensor t: the bank or one of the scales of an EXL3 projection (or of the second bank of
// a pair), or the bank of a MUL_MAT_ID; its selected experts are src[4] and src[2]
bool reads_experts(const ggml_tensor * node, const ggml_tensor * t) {
    if (node->op == GGML_OP_MUL_MAT_EXL3) {
        return node->src[0] == t || node->src[2] == t || node->src[3] == t ||
            (ggml_exl3_is_pair(node) && (node->src[7] == t || node->src[8] == t || node->src[9] == t));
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
    rt->model = &model;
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
    if (rt->cache && rt->stream) {
        rt->cache->set_before_reclaim([s = rt->stream.get()]() { s->close_sources(); });
    }
    rt->ngram_on = llama_get_env_settings().ngram_overlap && model.exl3_ngram_bits && model.per_layer_tok_embd;
    rt->n_ubatch = cparams.n_ubatch;
    return rt;
}

llama_exl3_runtime::~llama_exl3_runtime() {
    if (cache) {
        cache->set_before_reclaim({});
    }
}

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
    if (stream && stream->copy(backend, src, dst, ids->ne[1], node)) {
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
    for (llama_exl3_runtime * rt = this; rt != nullptr; rt = rt->parent) {
        if (rt->cache) {
            rt->cache->retire_compute(buffer);
        }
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

uint32_t llama_exl3_runtime::ngram_hint_history() const {
    return ngram_on ? model->hparams.ple_ngram_size - 1 : 0;
}

void llama_exl3_runtime::set_ngram_hint(llama_seq_id seq_id, llama_pos pos, const llama_token * tokens, uint32_t n_tokens,
        const llama_token * prev, uint32_t n_prev) {
    ngram_hint = {};
    if (!ngram_on || !tokens || !n_tokens || n_prev != ngram_hint_history() || (n_prev && !prev)) {
        return;
    }
    const int32_t n_vocab = model->vocab.n_tokens();
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) {
            return;
        }
    }
    ngram_hint.seq_id = seq_id;
    ngram_hint.pos    = pos;
    ngram_hint.tokens.assign(tokens, tokens + std::min<uint32_t>(n_tokens, n_ubatch));
    ngram_hint.prev.assign(prev, prev + n_prev);
}

void llama_exl3_runtime::ngram_prefetch(const llama_token * tokens, uint32_t n_tokens, const llama_token * prev, uint32_t n_prev) {
    if (!ngram_on || !tokens || n_tokens <= 8 || n_prev != ngram_hint_history() || (n_prev && !prev)) {
        return;
    }
    const int32_t n_vocab = model->vocab.n_tokens();
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) {
            return;
        }
    }
    ngram_launch(tokens, std::min<uint32_t>(n_tokens, n_ubatch), prev, n_prev);
}

void llama_exl3_runtime::begin_decode() {
    ngram_hint_call = std::move(ngram_hint);
    ngram_hint = {};
}

// gather the n-gram rows of the next prefill ubatch while this one computes: the next of this call, or after the last,
// the first of the caller's next call
void llama_exl3_runtime::inputs_set(const llama_ubatch & ubatch, const llama_memory_context_i * mctx) {
    if (!ngram_on || !ubatch.token || ubatch.is_mixed() || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0) {
        return;
    }
    const uint32_t n_prev = ngram_hint_history();
    const llama_seq_id seq = ubatch.seq_id[0][0];
    const llama_pos    end = ubatch.pos[ubatch.n_tokens - 1] + 1;
    const auto * hybrid = dynamic_cast<const llama_memory_hybrid_context *>(mctx);
    const llama_ubatch * next = hybrid ? hybrid->get_next_ubatch() : nullptr;
    if (next) {
        // the next ubatch continues this one: its first predecessors are this ubatch's last tokens
        if (next->token && !next->is_mixed() && next->n_tokens > 8 && next->n_seqs_unq == 1 &&
                next->seq_id[0][0] == seq && next->pos[0] == end && ubatch.n_tokens >= n_prev) {
            ngram_launch(next->token, next->n_tokens, ubatch.token + ubatch.n_tokens - n_prev, n_prev);
        }
    } else if (ngram_hint_call.tokens.size() > 8 && ngram_hint_call.seq_id == seq && ngram_hint_call.pos == end &&
               ngram_hint_call.prev.size() == n_prev) {
        ngram_launch(ngram_hint_call.tokens.data(), ngram_hint_call.tokens.size(), ngram_hint_call.prev.data(), n_prev);
    }
}

void llama_exl3_runtime::ngram_launch(const llama_token * tokens, uint32_t n_tokens, const llama_token * prev, uint32_t n_prev) {
    const size_t n_threads = (size_t) llama_get_env_settings().ngram_overlap_threads;
    try {
        // each token's predecessors, oldest first, as the n-gram input reads them from the KV cells
        std::vector<llama_token> history(size_t(n_tokens)*n_prev);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            for (uint32_t j = 0; j < n_prev; ++j) {
                const int64_t at = int64_t(i) + j - n_prev;
                history[size_t(i)*n_prev + j] = at < 0 ? prev[at + n_prev] : tokens[at];
            }
        }
        auto ahead = std::make_shared<llama_ngram_lookahead>();
        ahead->ids.resize(size_t(n_tokens)*model->hparams.ple_n_heads);
        model->get_ngram_indices(tokens, history.data(), n_tokens, ahead->ids.data());
        const auto * weights = model;
        ahead->rows = std::async(std::launch::async, [weights, n_threads, ids = ahead->ids] {
            auto rows = std::make_shared<std::vector<ggml_fp16_t>>(ids.size()*weights->hparams.ple_head_dim);
            weights->get_ngram_rows(ids.data(), ids.size(), rows->data(), rows->size(), n_threads);
            return std::shared_ptr<const std::vector<ggml_fp16_t>>(std::move(rows));
        }).share();
        ngram_ahead = std::move(ahead);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: n-gram lookahead failed: %s\n", __func__, e.what());
        ngram_ahead = nullptr;
    }
}
