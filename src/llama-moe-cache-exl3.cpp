#include "llama-moe-cache-exl3.h"
#include "llama-moe-cache-lru.h"
#include "llama-env-settings.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-exl3.h"
#include "ggml-moe-resolve.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace {

// an expert of a layer is 9 tensors: the packed weights, suh and svh of its gate, up and down projections, in the
// column order of the slot and resolver tables (ggml_exl3_set_slots reads one triple of columns)
constexpr int n_cols = 9;

// a step's tickets over all layers (llama_moe_cache_exl3_impl::prepare); a fixed budget, as tuned on the reference
constexpr size_t fill_budget = 512u*1024*1024;

// the rows of a ticket list (GGML_OP_MOE_RESOLVE's ready table): count, recent, epoch, step, then a row of 10 per
// ticket: the 9 slot addresses and the slot's fill generation
constexpr int64_t ready_cols = 10*(GGML_MOE_RESOLVE_MAX_IDS + 1);

using expert_tensors = std::array<ggml_tensor *, n_cols>;

// the expert tensors of a layer in table order, or false if the layer does not have separate EXL3 gate, up and down
// experts in host memory
bool layer_experts(const llama_model & model, const llama_layer & layer, expert_tensors & out) {
    int c = 0;
    for (ggml_tensor * w : { layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        const auto it = w ? model.exl3.find(w) : model.exl3.end();
        if (it == model.exl3.end()) {
            return false;
        }
        for (ggml_tensor * t : { w, it->second.suh, it->second.svh }) {
            if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || !t->data || t->ne[2] != w->ne[2]) {
                return false;
            }
            out[c++] = t;
        }
    }
    return true;
}

bool same_layout(const expert_tensors & a, const expert_tensors & b) {
    for (int c = 0; c < n_cols; ++c) {
        if (a[c]->type != b[c]->type || !ggml_are_same_shape(a[c], b[c]) || a[c]->nb[2] != b[c]->nb[2]) {
            return false;
        }
    }
    return true;
}

bool backend_feature(ggml_backend_reg_t reg, const char * name) {
    auto features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    for (auto * f = features ? features(reg) : nullptr; f && f->name; ++f) {
        if (std::strcmp(f->name, name) == 0 && f->value && std::strcmp(f->value, "1") == 0) {
            return true;
        }
    }
    return false;
}

class llama_moe_cache_exl3_impl final : public llama_moe_cache_exl3 {
public:
    llama_moe_cache_exl3_impl(const llama_model & model, ggml_backend_t backend, ggml_backend_buffer_type_t buft, size_t size);
    ~llama_moe_cache_exl3_impl() override;

    void begin_step(int64_t n_tokens) override;
    void end_step(ggml_cgraph * graph) override;
    void abort_step() override;

    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const override;
    ggml_tensor * build_mm_id(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * slots) const override;
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) override;

    bool stream_sources(ggml_backend_t backend, const ggml_tensor * w, std::vector<const void *> & sources) const override;
    size_t stream_capacity(ggml_backend_t backend) const override;

    void lend_staging(ggml_backend_buffer_t buffer) override;
    void fit_compute(ggml_backend_buffer_t buffer, size_t planned) override;
    void retire_compute(ggml_backend_buffer_t buffer) override;
    void fit_compute_shared(ggml_backend_buffer_t buffer, size_t planned) override;
    void attach_kv(llama_kv_cache & kv) override;
    void set_before_reclaim(std::function<void()> fn) override { before_reclaim = std::move(fn); }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

private:
    struct ticket {
        int32_t  key;        // the expert in the slot when the ticket was given, -1 if empty
        int32_t  slot;
        uint64_t generation; // the slot's fill generation, written with the ticket
    };

    // slots in storage lent to the cache: slot first + j at a fixed place in the lent range, count of them lent now
    struct region {
        ggml_backend_buffer_t buffer = nullptr;
        size_t  offset = 0;      // of the group's part of the range in the buffer
        size_t  bytes  = 0;
        bool    top_down = false; // slot j at the end of the range minus j + 1 strides, else at j strides
        int32_t first = 0;
        int32_t cap   = 0;
        int32_t count = 0;
        // KV rows: slot j's columns at kv_at[j] (tensor, offset), its lowest row kv_row[j], in descending order
        std::vector<std::array<std::pair<int32_t, size_t>, n_cols>> kv_at;
        std::vector<uint32_t> kv_row;
    };

    struct group {
        expert_tensors           ref;        // the expert tensors of the first layer
        std::vector<int32_t>     layers;
        expert_tensors           banks{};    // [ne0, ne1, n_base] per column
        int32_t                  n_base  = 0; // slots in the cache buffer
        int32_t                  n_slots = 0; // the base slots, then the staging and compute regions' slots
        size_t                   stride  = 0; // bytes of a lent slot, its columns aligned
        region                   staging, compute, kv;
        size_t                   expert_bytes = 0;
        size_t                   host_bytes = 0;
        std::vector<int64_t>     table;      // [n_slots][n_cols] slot addresses
        std::vector<uint64_t>    generation; // [n_slots] fills given out
        std::vector<uint8_t>     ticketed;   // [n_slots] holds a ticket this step and is not published
        size_t                   step_misses = 0; // distinct misses of the last resolving step
        moe_cache_lru            lru;
        llama_moe_cache_lru_active act{lru};
    };

    struct layer {
        int32_t                  ig = -1;
        int32_t                  n_used = 0;
        expert_tensors           experts{};
        std::array<int64_t, n_cols> host{};  // device addresses of the registered host tensors
        std::vector<int32_t>     map;        // the policy's slot of each expert, n_slots or more if not cached
        std::vector<int32_t>     published;  // the slot the tables give an expert this step, -1 for host memory
        std::vector<int32_t>     addressed;  // the published slot the resolver table row was written for
        std::vector<float>       heat;       // decayed route counts
        std::vector<int64_t>     seen;       // step of the last route, -1 if never
        std::vector<ticket>      tickets;
    };

    struct binding {
        int32_t       il;
        int32_t       col;
        ggml_tensor * bank; // the bank view the graph reads in place of the host tensor
    };

    const llama_model & model;
    ggml_backend_t backend;
    int32_t n_expert = 0;

    std::vector<std::unique_ptr<group>> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings;

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_backend_buffer_ptr buf_host; // pinned mirrors of the resolver inputs and records

    // per layer rows, on the device and mirrored in buf_host
    ggml_tensor * sources = nullptr; // I64 [n_cols*n_expert] the address of each expert: its slot or host memory
    ggml_tensor * dests   = nullptr; // I64 [n_cols*n_expert] written by GGML_OP_MOE_RESOLVE, read by the fills
    ggml_tensor * ready   = nullptr; // I64 [ready_cols] the tickets
    ggml_tensor * history = nullptr; // I64 [3*n_expert] heat bits, age, published
    ggml_tensor * records = nullptr; // I32 [GGML_MOE_RESOLVE_RECORDS] routes and choices
    int64_t * sources_host = nullptr;
    int64_t * ready_host   = nullptr;
    int64_t * history_host = nullptr;
    int32_t * records_host = nullptr;

    std::vector<void *> registered;
    void (*unregister)(void *) = nullptr;

    // the step: tickets are given out at the end of a step for the next one; a graph of up to 8 rows resolves
    enum class state { prepared, stale };
    state    step_state = state::stale;
    bool     resolving = false;    // the current ubatch resolves (up to 8 rows)
    uint64_t epoch = 1;            // bumped when tickets are taken back without a result
    uint64_t step  = 0;
    std::vector<std::pair<int32_t, int32_t>> ticket_order; // (layer, ticket) in the order given out
    mutable std::vector<ggml_tensor *> resolve_of;         // the layer's resolve node in the graph being built
    uint64_t n_hits = 0, n_misses = 0, n_fills = 0;        // distinct routed experts per layer and step, admissions

    // the views the projections read: per layer and projection, the sources and destinations triple
    std::vector<std::array<ggml_tensor *, 3>> source_views;

    size_t decode_peak = 0; // the largest compute buffer use of a resolving graph
    bool   lending = true;  // the cache also keeps experts in lent storage (llama_env_settings::moe_cache_lend)

    // the attention KV rows lent to the cache (attach_kv): rows from kv_bound on are free, the slots below are given back
    llama_kv_cache *           kv_cache = nullptr;
    std::vector<ggml_tensor *> kv_tensors;
    uint32_t                   kv_bound = UINT32_MAX;
    uint64_t                   kv_returned = 0; // slots given back
    std::function<void()>      before_reclaim;
    void claim_kv(uint32_t n);

    void register_host_experts();
    void set_count(group & g, region & r, int32_t count);
    void forget_addresses();
    void prepare();
    void publish(size_t il);
    void upload_rows(ggml_tensor * t, const void * host);
    void take_back_tickets();
    void admit(int32_t il, int32_t e, const ticket & t);
};

llama_moe_cache_exl3_impl::llama_moe_cache_exl3_impl(const llama_model & model, ggml_backend_t backend, ggml_backend_buffer_type_t buft, size_t size) :
        model(model), backend(backend), layers(model.layers.size()) {
    // the layers whose experts are all in host memory, on this device, grouped by expert layout
    for (int32_t il = 0; il < (int32_t) model.hparams.n_layer(); ++il) {
        expert_tensors experts;
        if (!layer_experts(model, model.layers[il], experts) || model.dev_layer(il) != ggml_backend_get_device(backend)) {
            continue;
        }
        const int bits_x2 = model.exl3.at(experts[0]).bits_x2;
        if (bits_x2 != 7 && bits_x2 != 8 && bits_x2 != 10 && bits_x2 != 12 && bits_x2 != 14 && bits_x2 != 16) {
            continue; // the fills while decoding (ggml_exl3_set_readthrough) are K3.5/K4 and K5..K8
        }
        if (n_expert == 0) {
            n_expert = (int32_t) experts[0]->ne[2];
        }
        if (experts[0]->ne[2] != n_expert) {
            continue;
        }
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & g) { return same_layout(g->ref, experts); });
        if (it == groups.end()) {
            groups.push_back(std::make_unique<group>());
            it = groups.end() - 1;
            (*it)->ref = experts;
            for (const ggml_tensor * t : experts) {
                (*it)->expert_bytes += t->nb[2];
            }
        }
        (*it)->layers.push_back(il);
        (*it)->host_bytes += (*it)->expert_bytes*n_expert;
        layers[il].ig      = (int32_t) (it - groups.begin());
        layers[il].n_used  = (int32_t) model.hparams.n_expert_used(il);
        layers[il].experts = experts;
    }
    if (groups.empty()) {
        throw std::runtime_error("no layer has EXL3 experts of a supported rate in host memory on this device");
    }
    if (model.hparams.n_expert_used_max()*8 > GGML_MOE_RESOLVE_MAX_IDS) {
        throw std::runtime_error("the resolver takes at most 80 routes per layer");
    }

    // the budget is split by the host bytes of the groups, so each caches the same share of its experts
    size_t host_bytes = 0;
    for (const auto & g : groups) {
        host_bytes += g->host_bytes;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t meta = 2*model.layers.size()*(2*n_cols*n_expert + ready_cols + 3*n_expert)*sizeof(int64_t);
    if (size <= meta) {
        throw std::runtime_error("the MoE cache budget does not hold its tables");
    }
    size_t n_tensors = 8;
    for (auto & g : groups) {
        const size_t budget = (size_t) ((double) (size - meta)*g->host_bytes/host_bytes);
        const size_t max_slots = g->layers.size()*n_expert;
        auto bytes = [&](size_t n) {
            size_t res = 0;
            for (const ggml_tensor * t : g->ref) {
                res += GGML_PAD(t->nb[2]*n, alignment);
            }
            return res + GGML_PAD(n*n_cols*sizeof(int64_t), alignment);
        };
        while ((size_t) g->n_base < max_slots && bytes(g->n_base + 1) <= budget) {
            g->n_base++;
        }
        if (g->n_base < 8*(int32_t) model.hparams.n_expert_used_max()) {
            throw std::runtime_error("the MoE cache budget is too small for the experts of 8 rows");
        }
        n_tensors += n_cols*(1 + g->layers.size());
    }

    ctx.reset(ggml_init({ (n_tensors + 6*model.layers.size())*ggml_tensor_overhead(), nullptr, true }));
    if (!ctx) {
        throw std::runtime_error("failed to create the MoE cache context");
    }
    const int64_t n_layer = (int64_t) model.layers.size();
    sources = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, n_cols*n_expert, n_layer);
    dests   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, n_cols*n_expert, n_layer);
    ready   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, ready_cols, n_layer);
    history = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, 3*n_expert, n_layer);
    records = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, GGML_MOE_RESOLVE_RECORDS, n_layer);
    ggml_set_name(sources, "moe_cache.sources");
    ggml_set_name(dests,   "moe_cache.destinations");
    ggml_set_name(ready,   "moe_cache.tickets");
    ggml_set_name(history, "moe_cache.history");
    ggml_set_name(records, "moe_cache.records");
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        group & g = *groups[ig];
        for (int c = 0; c < n_cols; ++c) {
            const ggml_tensor * t = g.ref[c];
            g.banks[c] = ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], g.n_base);
            GGML_ASSERT(g.banks[c]->nb[2] == t->nb[2]);
            ggml_format_name(g.banks[c], "moe_cache.%zu.%d", ig, c);
        }
    }
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    if (!buf) {
        throw std::runtime_error("failed to allocate the MoE cache");
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buf.get(), 0);

    auto * host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
    const size_t host_size = ggml_nbytes(sources) + ggml_nbytes(ready) + ggml_nbytes(history) + ggml_nbytes(records) + 4*64;
    buf_host.reset(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, host_size) : nullptr);
    if (!buf_host) {
        throw std::runtime_error("failed to allocate the pinned MoE cache tables");
    }
    char * p = (char *) ggml_backend_buffer_get_base(buf_host.get());
    auto carve = [&](size_t bytes) { char * res = p; p += GGML_PAD(bytes, 64); return res; };
    sources_host = (int64_t *) carve(ggml_nbytes(sources));
    ready_host   = (int64_t *) carve(ggml_nbytes(ready));
    history_host = (int64_t *) carve(ggml_nbytes(history));
    records_host = (int32_t *) carve(ggml_nbytes(records));
    std::memset(ggml_backend_buffer_get_base(buf_host.get()), 0, host_size);

    // the bank views of the layers and the policy; the regions can hold as many slots as the device memory, inactive
    // until lent
    size_t mem_free = 0, mem_total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend), &mem_free, &mem_total);
    for (auto & gp : groups) {
        group & g = *gp;
        for (const ggml_tensor * t : g.ref) {
            g.stride += GGML_PAD(t->nb[2], 256);
        }
        const int32_t cap = (int32_t) std::min<size_t>(mem_total/g.stride, INT32_MAX/4);
        g.staging.first = g.n_base;
        g.staging.cap   = cap;
        g.compute.first = g.n_base + cap;
        g.compute.cap   = cap;
        g.compute.top_down = true;
        g.kv.first = g.n_base + 2*cap;
        g.n_slots = g.n_base + 3*cap;
        g.table.assign((size_t) g.n_slots*n_cols, 0);
        for (int32_t s = 0; s < g.n_base; ++s) {
            for (int c = 0; c < n_cols; ++c) {
                g.table[(size_t) s*n_cols + c] = (int64_t) (intptr_t) ((const char *) g.banks[c]->data + (size_t) s*g.banks[c]->nb[2]);
            }
        }
        g.generation.assign(g.n_slots, 0);
        g.ticketed.assign(g.n_slots, 0);
        g.lru.init(n_layer, n_expert, g.n_slots);
        g.act.init();
        g.act.set_range(g.n_base, g.n_slots - g.n_base, false, false);
        for (int32_t il : g.layers) {
            layer & l = layers[il];
            l.map.assign(n_expert, g.lru.empty);
            g.lru.slot_map[il] = l.map.data();
            l.published.assign(n_expert, -1);
            l.addressed.assign(n_expert, INT32_MIN);
            l.heat.assign(n_expert, 0.0f);
            l.seen.assign(n_expert, -1);
            for (int c = 0; c < n_cols; ++c) {
                bindings[l.experts[c]] = { il, c, g.banks[c] };
            }
        }
    }
    source_views.resize(model.layers.size());
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].ig < 0) {
            continue;
        }
        for (int t = 0; t < 3; ++t) {
            source_views[il][t] = ggml_view_2d(ctx.get(), sources, 3, n_expert, n_cols*sizeof(int64_t),
                il*sources->nb[1] + t*3*sizeof(int64_t));
            ggml_backend_view_init(source_views[il][t]);
        }
    }
    resolve_of.assign(model.layers.size(), nullptr);

    lending = llama_get_env_settings().moe_cache_lend;
    for (auto & g : groups) {
        g->kv.cap = 0; // until attach_kv plans the slots
    }

    register_host_experts();
    prepare();

    size_t n_slots = 0, n_layers = 0;
    for (const auto & g : groups) {
        n_slots  += g->n_base;
        n_layers += g->layers.size();
    }
    LLAMA_LOG_INFO("%s: %s EXL3 MoE cache: %.2f MiB, %zu slots for %zu layers of %d experts (%.1f%%), %.2f MiB of fills per step\n",
        __func__, ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buf.get())/1048576.0, n_slots, n_layers, n_expert,
        100.0*n_slots/(n_layers*n_expert), fill_budget/1048576.0);
}

// the context frees its backends before its MoE cache, after their work is done
llama_moe_cache_exl3_impl::~llama_moe_cache_exl3_impl() {
    if (step > 0) {
        size_t n_base = 0, n_staging = 0, n_compute = 0, n_kv = 0;
        for (const auto & g : groups) {
            n_base    += g->n_base;
            n_staging += g->staging.count;
            n_compute += g->compute.count;
            n_kv      += g->kv.count;
        }
        LLAMA_LOG_INFO("%s: %" PRIu64 " steps, %.1f%% of %" PRIu64 " routed experts cached, %" PRIu64 " fills; "
            "%zu slots, %zu in staging, %zu in compute and %zu in KV memory at the end (%" PRIu64 " KV slots given back)\n", __func__,
            step, 100.0*n_hits/std::max<uint64_t>(1, n_hits + n_misses), n_hits + n_misses, n_fills, n_base, n_staging, n_compute,
            n_kv, kv_returned);
    }
    if (kv_cache) {
        kv_cache->set_lending_claim({});
    }
    for (void * p : registered) {
        unregister(p);
    }
}

// the projections read missed experts from host memory, so the host experts must be registered and mapped
void llama_moe_cache_exl3_impl::register_host_experts() {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto acquire = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_mapped_host_buffer");
    unregister   = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_mapped_host_buffer");
    auto mapped  = (void * (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mapped_host_pointer");
    if (!acquire || !unregister || !mapped) {
        throw std::runtime_error("the backend cannot map host memory");
    }
    const int64_t t0 = ggml_time_us();
    size_t bytes = 0;
    for (layer & l : layers) {
        if (l.ig < 0) {
            continue;
        }
        for (int c = 0; c < n_cols; ++c) {
            ggml_tensor * w = l.experts[c];
            if (!acquire(w->data, ggml_nbytes(w))) {
                throw std::runtime_error(format("failed to register the host experts %s", w->name));
            }
            registered.push_back(w->data);
            bytes += ggml_nbytes(w);
            void * device = mapped(w->data);
            if (!device) {
                throw std::runtime_error(format("the host experts %s have no device address", w->name));
            }
            l.host[c] = (int64_t) (intptr_t) device;
        }
    }
    LLAMA_LOG_INFO("%s: registered %.2f MiB of host experts in %.1f s\n", __func__, bytes/1048576.0, (ggml_time_us() - t0)/1e6);
}

void llama_moe_cache_exl3_impl::upload_rows(ggml_tensor * t, const void * host) {
    size_t first = layers.size(), last = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].ig >= 0) {
            first = std::min(first, il);
            last  = il;
        }
    }
    ggml_backend_tensor_set_async(backend, t, (const char *) host + first*t->nb[1], first*t->nb[1], (last - first + 1)*t->nb[1]);
}

// the addresses of an expert are its published slot's, or its host tensors'; only changed experts are rewritten
void llama_moe_cache_exl3_impl::publish(size_t il) {
    layer & l = layers[il];
    const group & g = *groups[l.ig];
    int64_t * row = sources_host + il*(sources->nb[1]/sizeof(int64_t));
    for (int32_t e = 0; e < n_expert; ++e) {
        const int32_t slot = l.published[e];
        if (slot == l.addressed[e]) {
            continue;
        }
        l.addressed[e] = slot;
        for (int c = 0; c < n_cols; ++c) {
            row[(size_t) e*n_cols + c] = slot >= 0 ? g.table[(size_t) slot*n_cols + c] : l.host[c] + (int64_t) (e*l.experts[c]->nb[2]);
        }
    }
}

// tickets for the next step: per group the slots the policy would evict next, as many as the fill budget's share of
// the group, spread over its layers in turn; their experts are read from host memory during the step
void llama_moe_cache_exl3_impl::prepare() {
    size_t n_layers = 0;
    for (const auto & g : groups) {
        n_layers += g->layers.size();
    }
    ticket_order.clear();
    std::vector<int32_t> victims;
    for (auto & gp : groups) {
        group & g = *gp;
        std::fill(g.ticketed.begin(), g.ticketed.end(), 0);
        // the tickets follow the group's misses of the last step, between half and twice its share of the budget: a
        // budget fixed for one model starves the misses of another (replays: Flash-Next 72.3 -> 74.3 % hits, Qwen4-35B-A3B
        // 81.0 -> 81.8 %, together with the dealing below)
        const size_t budget = fill_budget/n_layers*g.layers.size()/g.expert_bytes;
        const size_t want   = g.step_misses ? std::clamp(g.step_misses, budget/2, 2*budget) : budget;
        const size_t count  = std::min<size_t>(g.act.n_active, want);
        g.step_misses = 0;
        g.act.ordered_victims(count, victims);
        // each layer's number of tickets, dealt round-robin from a rotating start
        std::vector<int32_t> quota(g.layers.size(), 0);
        for (size_t j = 0; j < victims.size(); ++j) {
            int32_t & q = quota[(step*victims.size() + j) % g.layers.size()];
            q = std::min<int32_t>(q + 1, GGML_MOE_RESOLVE_MAX_IDS);
        }
        for (int32_t il : g.layers) {
            layers[il].tickets.clear();
        }
        // A victim holding an expert of an earlier layer (or none) stays published: the layer that fills it runs after
        // that layer's projections have read it. So the layers, in graph order, take such victims first from a pool that
        // grows with each layer; the victims left over are not published this step.
        std::vector<int32_t> order(victims.size());
        for (size_t j = 0; j < victims.size(); ++j) {
            order[j] = (int32_t) j;
        }
        auto victim_layer = [&](int32_t j) {
            const int32_t key = g.lru.key_of[victims[j]];
            return key < 0 ? -1 : g.lru.key_layer(key);
        };
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return victim_layer(a) < victim_layer(b); });
        std::vector<uint8_t> taken(victims.size(), 0);
        auto give = [&](size_t li, int32_t j, bool dark) {
            const int32_t il = g.layers[li], slot = victims[j];
            auto & tickets = layers[il].tickets;
            ticket_order.emplace_back(il, (int32_t) tickets.size());
            tickets.push_back({ g.lru.key_of[slot], slot, ++g.generation[slot] });
            g.ticketed[slot] = dark;
            taken[j] = 1;
        };
        std::vector<int32_t> pool;
        size_t next = 0;
        for (size_t li = 0; li < g.layers.size(); ++li) {
            while (next < order.size() && victim_layer(order[next]) < g.layers[li]) {
                pool.push_back(order[next++]);
            }
            for (int32_t q = 0; q < quota[li] && !pool.empty(); ++q) {
                give(li, pool.back(), false);
                pool.pop_back();
            }
        }
        size_t rest = 0;
        for (size_t li = 0; li < g.layers.size(); ++li) {
            for (int32_t q = (int32_t) layers[g.layers[li]].tickets.size(); q < quota[li]; ++q) {
                while (rest < order.size() && taken[order[rest]]) {
                    ++rest;
                }
                if (rest == order.size()) {
                    break;
                }
                give(li, order[rest], true);
            }
        }
        // graph-levels overlaps same-layer gate/up/down fills: ticket slots must be unique per group,
        // and non-dark tickets may only hold empty or earlier-layer experts
        std::vector<int32_t> check_slots;
        for (int32_t il : g.layers) {
            for (const ticket & t : layers[il].tickets) {
                check_slots.push_back(t.slot);
                if (!g.ticketed[t.slot]) {
                    GGML_ASSERT(t.key < 0 || g.lru.key_layer(t.key) < il);
                }
            }
        }
        std::sort(check_slots.begin(), check_slots.end());
        GGML_ASSERT(std::adjacent_find(check_slots.begin(), check_slots.end()) == check_slots.end());
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        layer & l = layers[il];
        if (l.ig < 0) {
            continue;
        }
        const group & g = *groups[l.ig];
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t slot = l.map[e];
            l.published[e] = slot < g.n_slots && g.act.active[slot] && !g.ticketed[slot] ? slot : -1;
            GGML_ASSERT(l.published[e] < 0 || !g.ticketed[l.published[e]]);
        }
        publish(il);

        int64_t * r = ready_host + il*ready_cols;
        r[0] = (int64_t) l.tickets.size();
        r[1] = 0; // no recency gate
        r[2] = (int64_t) epoch;
        r[3] = (int64_t) step;
        for (size_t i = 0; i < l.tickets.size(); ++i) {
            std::copy_n(g.table.data() + (size_t) l.tickets[i].slot*n_cols, n_cols, r + (i + 1)*10);
            r[(i + 1)*10 + 9] = (int64_t) l.tickets[i].generation;
        }
        int64_t * h = history_host + il*3*n_expert;
        for (int32_t e = 0; e < n_expert; ++e) {
            uint32_t bits;
            std::memcpy(&bits, &l.heat[e], sizeof(bits));
            h[3*e + 0] = bits;
            h[3*e + 1] = l.seen[e] < 0 ? INT64_MAX : (int64_t) step - l.seen[e];
            h[3*e + 2] = l.published[e] >= 0;
        }
    }
    upload_rows(sources, sources_host);
    upload_rows(ready,   ready_host);
    upload_rows(history, history_host);
    step_state = state::prepared;
}

// a step without results: the tickets are taken back, and their slots, which may hold part of a fill, are emptied
void llama_moe_cache_exl3_impl::take_back_tickets() {
    ggml_backend_synchronize(backend);
    for (const auto & [il, j] : ticket_order) {
        group & g = *groups[layers[il].ig];
        g.act.invalidate(layers[il].tickets[j].slot);
    }
    ++epoch;
    step_state = state::stale;
}

void llama_moe_cache_exl3_impl::admit(int32_t il, int32_t e, const ticket & t) {
    layer & l = layers[il];
    group & g = *groups[l.ig];
    if (l.map[e] < g.n_slots) {
        g.act.invalidate(l.map[e]); // its old slot was a ticket too, or it was read from host memory while ticketed
    }
    const int32_t key = g.lru.make_key(il, e);
    g.lru.key_of[t.slot] = key;
    l.map[e] = t.slot;
    g.lru.n_filled++;
    g.lru.move(t.slot, 0);
}

void llama_moe_cache_exl3_impl::begin_step(int64_t n_tokens) {
    resolving = n_tokens > 0 && n_tokens <= 8;
    std::fill(resolve_of.begin(), resolve_of.end(), nullptr);
    // the KV rows the attention does not reach are lent again for decode steps
    if (resolving && kv_cache) {
        for (auto & g : groups) {
            const auto & rows = g->kv.kv_row;
            const uint32_t bound = kv_bound;
            const int32_t count = (int32_t) (std::partition_point(rows.begin(), rows.end(), [bound](uint32_t row) { return row >= bound; }) - rows.begin());
            if (count > g->kv.count) {
                set_count(*g, g->kv, count);
            }
        }
    }
    if (resolving && step_state == state::stale) {
        prepare();
    }
}

void llama_moe_cache_exl3_impl::abort_step() {
    if (resolving) {
        take_back_tickets();
    }
}

void llama_moe_cache_exl3_impl::end_step(ggml_cgraph * graph) {
    std::vector<int64_t> counts(layers.size(), 0);
    bool any = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MOE_RESOLVE || node->view_src != dests) {
            continue;
        }
        const size_t il = node->view_offs/dests->nb[1];
        GGML_ASSERT(il < layers.size() && counts[il] == 0);
        counts[il] = ggml_nelements(node->src[0]);
        any = true;
    }
    if (!any) {
        return;
    }

    size_t first = layers.size(), last = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].ig >= 0) {
            first = std::min(first, il);
            last  = il;
        }
    }
    ggml_backend_tensor_get_async(backend, records, (char *) records_host + first*records->nb[1], first*records->nb[1],
        (last - first + 1)*records->nb[1]);
    ggml_backend_synchronize(backend);

    // every resolved layer must have resolved with this step's tickets; a layer without rows (the last layer of a batch
    // without outputs) did not resolve, and its ticket slots keep their experts
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].ig < 0 || counts[il] == 0) {
            continue;
        }
        const int32_t * rec = records_host + il*GGML_MOE_RESOLVE_RECORDS;
        uint64_t rec_epoch, rec_step;
        std::memcpy(&rec_epoch, rec + 161, sizeof(rec_epoch));
        std::memcpy(&rec_step,  rec + 163, sizeof(rec_step));
        if (rec[160] != 0 || rec_epoch != epoch || rec_step != step) {
            LLAMA_LOG_ERROR("%s: layer %zu: invalid resolver record (count %" PRId64 ", status %d)\n", __func__, il, counts[il], rec[160]);
            take_back_tickets();
            throw std::runtime_error("invalid MoE resolver record");
        }
    }

    // the filled slots lose their old experts first, then take the new ones, in the order the tickets were given
    for (const auto & [il, j] : ticket_order) {
        const int32_t e = counts[il] ? records_host[il*GGML_MOE_RESOLVE_RECORDS + 80 + j] : -1;
        if (e >= 0) {
            groups[layers[il].ig]->act.invalidate(layers[il].tickets[j].slot);
        }
    }
    for (const auto & [il, j] : ticket_order) {
        const int32_t e = counts[il] ? records_host[il*GGML_MOE_RESOLVE_RECORDS + 80 + j] : -1;
        GGML_ASSERT(e >= -1 && e < n_expert);
        if (e >= 0) {
            admit(il, e, layers[il].tickets[j]);
            n_fills++;
        }
    }

    // the policy sees each layer's distinct experts as used, as upstream's plan() does
    for (size_t il = 0; il < layers.size(); ++il) {
        if (counts[il] == 0) {
            continue;
        }
        layer & l = layers[il];
        group & g = *groups[l.ig];
        const int32_t * routes = records_host + il*GGML_MOE_RESOLVE_RECORDS;
        for (float & h : l.heat) {
            h *= 0.90f;
        }
        if (++g.lru.seen_gen == 0) {
            std::fill(g.lru.seen.begin(), g.lru.seen.end(), 0);
            g.lru.seen_gen = 1;
        }
        for (int64_t i = 0; i < counts[il]; ++i) {
            const int32_t e = routes[i];
            GGML_ASSERT(e >= 0 && e < n_expert);
            l.heat[e] += 1.0f;
            l.seen[e] = (int64_t) step;
            if (g.lru.seen[e] == g.lru.seen_gen) {
                continue;
            }
            g.lru.seen[e] = g.lru.seen_gen;
            l.published[e] >= 0 ? n_hits++ : (n_misses++, g.step_misses++);
            const int32_t key = g.lru.make_key((int32_t) il, e);
            g.lru.use((int32_t) il, key);
            if (l.map[e] < g.n_slots && g.act.active[l.map[e]]) {
                g.lru.move(l.map[e], g.lru.class_of(key));
            }
        }
        g.lru.clock[il] += counts[il]/l.n_used;
    }

    ++step;
    prepare();
}

// up to 8 rows: the layer's routes are resolved on the device, and the projections read the experts through the
// layer's source table (llama_moe_cache_exl3_impl::build_mm_id); wider batches use the host experts
llama_moe_cache_lookup llama_moe_cache_exl3_impl::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer,
        ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    if (!resolving || il < 0 || (size_t) il >= layers.size() || layers[il].ig < 0 || layer.gate_up_exps ||
            selected_experts->ne[1] < 1 || selected_experts->ne[1] > 8 || layer.gate_exps != layers[il].experts[0] ||
            layer.up_exps != layers[il].experts[3] || layer.down_exps != layers[il].experts[6]) {
        return {};
    }
    ggml_context * ctx0 = g.ctx0;
    ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);

    ggml_tensor * src  = ggml_view_2d(ctx0, sources, n_cols, n_expert, n_cols*sizeof(int64_t), il*sources->nb[1]);
    ggml_tensor * tick = ggml_view_2d(ctx0, ready, 10, GGML_MOE_RESOLVE_MAX_IDS + 1, 10*sizeof(int64_t), il*ready->nb[1]);
    ggml_tensor * hist = ggml_view_2d(ctx0, history, 3, n_expert, 3*sizeof(int64_t), il*history->nb[1]);
    ggml_tensor * rec  = ggml_view_1d(ctx0, records, GGML_MOE_RESOLVE_RECORDS, il*records->nb[1]);
    ggml_tensor * dst  = ggml_view_2d(ctx0, dests, n_cols, n_expert, n_cols*sizeof(int64_t), il*dests->nb[1]);
    ggml_tensor * resolve = ggml_moe_resolve(ctx0, ids, src, tick, hist, rec, dst);
    if (!resolve) {
        throw std::runtime_error("invalid MoE resolver graph");
    }
    ggml_format_name(resolve, "moe_cache.resolve.%d", il);
    ggml_backend_sched_set_tensor_backend(g.sched, resolve, backend);
    ggml_build_forward_expand(g.gf, resolve);
    resolve_of[il] = resolve;

    return { il, ids, nullptr };
}

// the routed projection reads expert e at the addresses of row e of the layer's source table, and writes the
// experts the resolver gave a ticket into their slots (the resolve node's destinations) while decoding them
ggml_tensor * llama_moe_cache_exl3_impl::build_mm_id(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * cur,
        ggml_tensor * slots) const {
    const auto it = bindings.find(w);
    GGML_ASSERT(it != bindings.end() && it->second.col % 3 == 0);
    const int32_t il = it->second.il;
    const int t = it->second.col/3;
    GGML_ASSERT(resolve_of[il] != nullptr);
    const group & gr = *groups[layers[il].ig];

    ggml_context * ctx0 = g.ctx0;
    ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
    if (x->type != GGML_TYPE_F32) {
        x = ggml_cast(ctx0, x, GGML_TYPE_F32);
    }
    ggml_tensor * res = ggml_mul_mat_exl3(ctx0, gr.banks[3*t], gr.banks[3*t + 1], gr.banks[3*t + 2], x, slots,
        model.exl3.at(w).bits_x2);
    ggml_tensor * fill = res ? ggml_view_2d(ctx0, resolve_of[il], 3, n_expert, resolve_of[il]->nb[1], t*3*sizeof(int64_t)) : nullptr;
    if (!res || !ggml_exl3_set_cache_order(res) || !ggml_exl3_set_slots(res, source_views[il][t]) ||
            !ggml_exl3_set_readthrough(res, fill)) {
        throw std::runtime_error(format("invalid EXL3 cached projection %s", w->name));
    }
    return res;
}

// wide batches: the cached experts of w from e on, as a run of consecutive slots, are copied to the scheduler's copy
// of w; returns the number of experts copied, 0 if e is not cached
int64_t llama_moe_cache_exl3_impl::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    const auto it = bindings.find(w);
    if (it == bindings.end() || backend != this->backend) {
        return 0;
    }
    const layer & l = layers[it->second.il];
    const group & g = *groups[l.ig];
    const int32_t s = l.map[e];
    if (s >= g.n_slots || !g.act.active[s]) {
        return 0;
    }
    const int c = it->second.col;
    const size_t nb2 = g.ref[c]->nb[2];
    auto address = [&](int32_t slot) { return g.table[(size_t) slot*n_cols + c]; };
    // the buffer that holds a slot: the cache's, or the lent staging, compute or KV storage of its region
    auto region_of = [&](int32_t slot) -> int {
        return slot < g.n_base ? 0 : slot < g.compute.first ? 1 : slot < g.kv.first ? 2 : 3;
    };
    ggml_backend_buffer_t buffer = nullptr;
    switch (region_of(s)) {
        case 0: buffer = buf.get(); break;
        case 1: buffer = g.staging.buffer; break;
        case 2: buffer = g.compute.buffer; break;
        default: buffer = kv_tensors[g.kv.kv_at[s - g.kv.first][c].first]->buffer; break;
    }
    if (!buffer) {
        return 0;
    }
    // a run of experts in consecutive slots of one region whose storage is contiguous
    int64_t n = 1;
    while (e + n <= last && s + n < g.n_slots && l.map[e + n] == s + n && g.act.active[s + n] &&
            region_of(s + (int32_t) n) == region_of(s) && address(s + (int32_t) n) == address(s) + (int64_t) (n*nb2)) {
        n++;
    }
    ggml_context_ptr views(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * src_view = ggml_new_tensor_3d(views.get(), g.ref[c]->type, g.ref[c]->ne[0], g.ref[c]->ne[1], n);
    src_view->buffer = buffer;
    src_view->data   = (void *) (intptr_t) address(s);
    ggml_tensor * dst_view = ggml_view_3d(views.get(), dst, dst->ne[0], dst->ne[1], n, dst->nb[1], dst->nb[2], e*dst->nb[2]);
    ggml_backend_view_init(dst_view);
    ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
    return n;
}

bool llama_moe_cache_exl3_impl::stream_sources(ggml_backend_t backend, const ggml_tensor * w, std::vector<const void *> & sources) const {
    const auto it = bindings.find(w);
    if (backend != this->backend || it == bindings.end() || it->second.col % 3 != 0) {
        return false;
    }
    const layer & l = layers[it->second.il];
    const group & g = *groups[l.ig];
    sources.assign(n_expert, nullptr);
    for (int32_t e = 0; e < n_expert; ++e) {
        const int32_t s = l.map[e];
        if (s < g.n_slots && g.act.active[s]) {
            sources[e] = (const void *) (intptr_t) g.table[(size_t) s*n_cols + it->second.col];
        }
    }
    return true;
}

size_t llama_moe_cache_exl3_impl::stream_capacity(ggml_backend_t backend) const {
    if (backend != this->backend) {
        return 0;
    }
    size_t bytes = 0;
    for (const auto & g : groups) {
        const size_t packed = g->ref[0]->nb[2] + g->ref[3]->nb[2] + g->ref[6]->nb[2];
        bytes += (size_t) g->act.n_active*packed;
    }
    return bytes;
}

// the first count slots of a region are lent: newly lent slots are empty, the ones given back lose their experts
void llama_moe_cache_exl3_impl::set_count(group & g, region & r, int32_t count) {
    count = std::max(0, std::min(count, r.cap));
    if (count == r.count) {
        return;
    }
    if (count < r.count) {
        g.act.set_range(r.first + count, r.count - count, false, false);
    } else {
        for (int32_t j = r.count; j < count; ++j) {
            if (!r.kv_at.empty()) {
                for (int c = 0; c < n_cols; ++c) {
                    const auto & [t, off] = r.kv_at[j][c];
                    g.table[(size_t) (r.first + j)*n_cols + c] = (int64_t) (intptr_t) ((const char *) kv_tensors[t]->data + off);
                }
                continue;
            }
            const size_t at = r.top_down ? r.offset + r.bytes - (size_t) (j + 1)*g.stride : r.offset + (size_t) j*g.stride;
            const char * slot = (const char *) ggml_backend_buffer_get_base(r.buffer) + at;
            size_t col = 0;
            for (int c = 0; c < n_cols; ++c) {
                g.table[(size_t) (r.first + j)*n_cols + c] = (int64_t) (intptr_t) (slot + col);
                col += GGML_PAD(g.ref[c]->nb[2], 256);
            }
        }
        g.act.set_range(r.first + r.count, count - r.count, true, true);
    }
    r.count = count;
    step_state = state::stale;
}

// the expert stream's staging buffer while no batch streams; nullptr takes it back. The stream has drained.
void llama_moe_cache_exl3_impl::lend_staging(ggml_backend_buffer_t buffer) {
    if (!lending) {
        return;
    }
    if (buffer == nullptr) {
        for (auto & g : groups) {
            set_count(*g, g->staging, 0);
        }
        return;
    }
    size_t host_bytes = 0, offset = 0;
    for (const auto & g : groups) {
        host_bytes += g->host_bytes;
    }
    const size_t size = ggml_backend_buffer_get_size(buffer);
    for (auto & gp : groups) {
        group & g = *gp;
        region & r = g.staging;
        if (r.buffer != buffer) {
            set_count(g, r, 0);
            r.buffer = buffer;
            r.offset = offset;
            r.bytes  = (size_t) ((double) size*g.host_bytes/host_bytes) / 256 * 256;
            forget_addresses();
        }
        offset += r.bytes;
        set_count(g, r, (int32_t) (r.bytes/g.stride));
    }
}

// before a graph runs: the compute buffer above what it uses is lent; a graph that uses more takes it back, and the lent
// part grows again only for a resolving graph, down to the largest use of the resolving graphs plus a margin
void llama_moe_cache_exl3_impl::fit_compute(ggml_backend_buffer_t buffer, size_t planned) {
    if (buffer == nullptr || !lending) {
        return;
    }
    constexpr size_t margin = 64u*1024*1024;
    if (resolving) {
        decode_peak = std::max(decode_peak, planned);
    }
    const size_t size  = ggml_backend_buffer_get_size(buffer);
    const size_t start = GGML_PAD(resolving ? std::max(planned, decode_peak + margin) : planned, 256);

    // each group's part of the buffer, from the top, by its share of the host experts; its slots fill it from the top
    size_t host_bytes = 0, top = size;
    for (const auto & g : groups) {
        host_bytes += g->host_bytes;
    }
    for (auto & gp : groups) {
        group & g = *gp;
        region & r = g.compute;
        if (r.buffer != buffer) {
            set_count(g, r, 0);
            r.buffer = buffer;
            r.bytes  = (size_t) ((double) size*g.host_bytes/host_bytes) / 256 * 256;
            r.offset = top - r.bytes;
            forget_addresses();
        }
        top = r.offset;
        const size_t end = r.offset + r.bytes;
        const int32_t count = end > start ? (int32_t) ((end - std::max(start, r.offset))/g.stride) : 0;
        if (count < r.count || resolving) {
            set_count(g, r, count);
        }
    }
    if (resolving && step_state == state::stale) {
        prepare();
    }
}

// the compute buffer is about to be replaced: its slots are given back, and the addresses published from it go
void llama_moe_cache_exl3_impl::fit_compute_shared(ggml_backend_buffer_t buffer, size_t planned) {
    if (buffer == nullptr || !lending) {
        return;
    }
    // the decode steps' lending starts above their peak plan, which now includes this graph's
    decode_peak = std::max(decode_peak, planned);
    const size_t start = GGML_PAD(planned, 256);
    for (auto & gp : groups) {
        group & g = *gp;
        region & r = g.compute;
        if (r.buffer != buffer) {
            continue;
        }
        const size_t end = r.offset + r.bytes;
        const int32_t count = end > start ? (int32_t) ((end - std::max(start, r.offset))/g.stride) : 0;
        if (count < r.count) {
            set_count(g, r, count);
        }
    }
}

void llama_moe_cache_exl3_impl::retire_compute(ggml_backend_buffer_t buffer) {
    bool retired = false;
    for (auto & g : groups) {
        if (g->compute.buffer == buffer && buffer != nullptr) {
            if (!retired) {
                if (before_reclaim) {
                    before_reclaim();
                }
                ggml_backend_synchronize(backend);
                retired = true;
            }
            set_count(*g, g->compute, 0);
            g->compute.buffer = nullptr;
            g->compute.bytes  = 0;
        }
    }
    if (retired) {
        forget_addresses();
        decode_peak = 0;
    }
}

// rows [0, n) of the KV tensors are about to be read or written: the slots there are given back, emptied (the
// attention reads the padding rows past its cells) and their experts dropped
void llama_moe_cache_exl3_impl::claim_kv(uint32_t n) {
    kv_bound = n;
    bool synced = false;
    for (auto & gp : groups) {
        group & g = *gp;
        region & r = g.kv;
        const int32_t count = (int32_t) (std::partition_point(r.kv_row.begin(), r.kv_row.begin() + r.count,
            [n](uint32_t row) { return row >= n; }) - r.kv_row.begin());
        if (count >= r.count) {
            continue;
        }
        if (!synced) {
            if (before_reclaim) {
                before_reclaim();
            }
            ggml_backend_synchronize(backend);
            synced = true;
        }
        for (int32_t j = count; j < r.count; ++j) {
            for (int c = 0; c < n_cols; ++c) {
                const auto & [t, off] = r.kv_at[j][c];
                ggml_backend_tensor_memset(kv_tensors[t], 0, off, g.ref[c]->nb[2]);
            }
        }
        kv_returned += r.count - count;
        set_count(g, r, count);
    }
}

// the KV rows are planned once: every slot's columns go to the tensors with the most room left, from the top, so the
// first slots stay lent longest; groups take slots by their share of the host experts
void llama_moe_cache_exl3_impl::attach_kv(llama_kv_cache & kv) {
    if (!lending || kv_cache) {
        return;
    }
    if (!llama_get_env_settings().moe_cache_kv_lend) {
        return;
    }
    kv_tensors = kv.lending_storage();
    if (kv_tensors.empty()) {
        LLAMA_LOG_INFO("%s: the KV cache layout cannot be lent\n", __func__);
        return;
    }
    for (const ggml_tensor * t : kv_tensors) {
        if (!t->buffer || ggml_backend_buffer_get_type(t->buffer) != ggml_backend_buffer_get_type(buf.get())) {
            LLAMA_LOG_INFO("%s: the KV cache is not in the MoE cache's memory\n", __func__);
            kv_tensors.clear();
            return;
        }
    }
    std::vector<size_t> end(kv_tensors.size());
    for (size_t t = 0; t < kv_tensors.size(); ++t) {
        end[t] = ggml_nbytes(kv_tensors[t]) / 256 * 256;
    }
    constexpr uint32_t min_row = 1024; // rows a context always uses
    std::vector<size_t> taken(groups.size(), 0);
    for (;;) {
        size_t ig = 0;
        for (size_t i = 1; i < groups.size(); ++i) {
            if ((double) taken[i]/groups[i]->host_bytes < (double) taken[ig]/groups[ig]->host_bytes) {
                ig = i;
            }
        }
        group & g = *groups[ig];
        std::array<std::pair<int32_t, size_t>, n_cols> at{};
        uint32_t row = UINT32_MAX;
        auto trial = end;
        for (int c = 0; c < n_cols && row >= min_row; ++c) {
            const size_t size = GGML_PAD(g.ref[c]->nb[2], 256);
            const size_t t = std::max_element(trial.begin(), trial.end()) - trial.begin();
            if (trial[t] < size) {
                row = 0;
                break;
            }
            trial[t] -= size;
            at[c] = { (int32_t) t, trial[t] };
            row = std::min<uint32_t>(row, (uint32_t) (trial[t] / kv_tensors[t]->nb[1]));
        }
        if (row < min_row) {
            break;
        }
        end = trial;
        g.kv.kv_at.push_back(at);
        g.kv.kv_row.push_back(row);
        taken[ig] += g.expert_bytes;
    }
    size_t n_slots = 0;
    for (auto & g : groups) {
        // the regions are as large as the device memory: the plan cannot outgrow its share of the slot range
        g->kv.cap = (int32_t) std::min<size_t>(g->kv.kv_row.size(), (size_t) (g->n_slots - g->kv.first));
        g->kv.kv_at.resize(g->kv.cap);
        g->kv.kv_row.resize(g->kv.cap);
        GGML_ASSERT(std::is_sorted(g->kv.kv_row.begin(), g->kv.kv_row.end(), std::greater<uint32_t>()));
        n_slots += g->kv.cap;
    }
    if (n_slots == 0) {
        return;
    }
    kv_cache = &kv;
    kv.set_lending_claim([this](uint32_t n) { claim_kv(n); });
    LLAMA_LOG_INFO("%s: %zu slots in the rows past the cells in use of %zu KV tensors\n", __func__, n_slots, kv_tensors.size());
}

// slot addresses changed: the next publication rewrites every expert's
void llama_moe_cache_exl3_impl::forget_addresses() {
    for (auto & l : layers) {
        std::fill(l.addressed.begin(), l.addressed.end(), INT32_MIN);
    }
    step_state = state::stale;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache_exl3_impl::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    res[ggml_backend_buffer_get_type(buf.get())]      += ggml_backend_buffer_get_size(buf.get());
    res[ggml_backend_buffer_get_type(buf_host.get())] += ggml_backend_buffer_get_size(buf_host.get());
    return res;
}

} // namespace

bool llama_moe_cache_exl3_layer_experts(const llama_model & model, const llama_layer & layer, std::vector<ggml_tensor *> & experts) {
    expert_tensors t;
    if (!layer_experts(model, layer, t)) {
        return false;
    }
    experts.assign(t.begin(), t.end());
    return true;
}

llama_moe_cache_exl3_ptr llama_moe_cache_exl3_create(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        size_t size) {
    if (!llama_get_env_settings().moe_cache_exl3) {
        LLAMA_LOG_INFO("%s: disabled by LLAMA_MOE_CACHE_EXL3=0\n", __func__);
        return nullptr;
    }
    std::vector<size_t> gpus;
    for (size_t i = 0; i < backends.size(); ++i) {
        const auto type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpus.push_back(i);
        }
    }
    if (gpus.size() != 1) {
        LLAMA_LOG_WARN("%s: the EXL3 MoE cache needs exactly one GPU, it is disabled\n", __func__);
        return nullptr;
    }
    ggml_backend_t backend = backends[gpus[0]];
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (!backend_feature(reg, "MOE_RESOLVE") || !backend_feature(reg, "EXL3_READTHROUGH")) {
        LLAMA_LOG_WARN("%s: %s has no MoE resolver or EXL3 fills, the EXL3 MoE cache is disabled\n", __func__, ggml_backend_name(backend));
        return nullptr;
    }
    try {
        return std::make_unique<llama_moe_cache_exl3_impl>(model, backend, bufts[gpus[0]], size);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: the EXL3 MoE cache is disabled: %s\n", __func__, e.what());
        return nullptr;
    }
}
