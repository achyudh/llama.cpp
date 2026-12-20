#include "llama-expert-stream.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache-exl3.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static bool llama_expert_stream_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

llama_expert_stream::llama_expert_stream(const llama_model & model, ggml_backend_t backend, int64_t min_tokens)
    : backend(backend), min_tokens(min_tokens) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    const size_t n_layer = model.layers.size();
    if (const char * value = std::getenv("LLAMA_EXPERT_STREAM_REUSE")) {
        if (std::strcmp(value, "0") && std::strcmp(value, "1")) { throw std::invalid_argument("LLAMA_EXPERT_STREAM_REUSE must be 0 or 1"); }
        reuse_requested = std::strcmp(value, "1") == 0;
    }
    if (reuse_requested) {
        auto * reg = ggml_backend_dev_backend_reg(dev);
        stream_upload = (ggml_exl3_stream_upload_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_exl3_stream_upload");
        mapped_host = (decltype(mapped_host)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mapped_host_pointer");
    }

    // groups: an EXL3 bank with its two scale vectors, or a single expert tensor
    weights.resize(n_layer);
    staged.resize(n_layer);
    group_of.resize(n_layer);
    position.assign(n_layer, -1);
    std::vector<std::vector<size_t>> offsets(n_layer); // of each tensor in its group's slot
    std::vector<size_t> group_bytes;
    size_t n_tensors = 0;
    for (size_t il = 0; il < model.hparams.n_layer(); ++il) {
        std::vector<ggml_tensor *> experts;
        if (!llama_moe_cache_exl3_layer_experts(model, model.layers[il], experts) ||
                !std::all_of(experts.begin(), experts.end(), llama_expert_stream_is_host_weight)) {
            continue;
        }
        int group = -1;
        size_t offset = 0;
        const ggml_tensor * bank = nullptr;
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            ggml_tensor * t = experts[ip];
            const bool scale = bank && (model.exl3.at(bank).suh == t || model.exl3.at(bank).svh == t);
            if (!scale) {
                ++group;
                offset = 0;
                bank = model.exl3.count(t) ? t : nullptr;
            }
            index[t] = { (int) il, group, (int) ip };
            weights[il].push_back(t);
            group_of[il].push_back(group);
            offsets[il].push_back(offset);
            offset += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
            if ((size_t) group >= group_bytes.size()) {
                group_bytes.resize(group + 1, 0);
            }
            group_bytes[group] = std::max(group_bytes[group], offset);
        }
        if (!order.empty() && group != group_of[order[0]].back()) {
            throw std::runtime_error("expert streaming: the layers have different expert groups");
        }
        position[il] = (int) order.size();
        order.push_back((int) il);
        n_tensors += experts.size();
    }
    if (order.empty()) {
        throw std::runtime_error("expert streaming: the model has no host-resident experts");
    }

    // the last group of a layer is used again two groups after its slot is released: it gets a second slot
    const int n_groups = (int) group_bytes.size();
    std::vector<size_t> slot_offset;
    for (int g = 0; g < n_groups; ++g) {
        group_slots.push_back(g == n_groups - 1 && order.size() > 1 ? 2 : 1);
        group_first_slot.push_back((int) slot_offset.size());
        for (int k = 0; k < group_slots[g]; ++k) {
            slot_offset.push_back(staging_bytes);
            staging_bytes += group_bytes[g];
        }
    }

    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ctx = ggml_init(params);
    staging = ggml_backend_buft_alloc_buffer(buft, staging_bytes);
    copy_backend = ggml_backend_dev_init(dev, nullptr);
    slots.resize(slot_offset.size());
    bool events = true;
    for (auto & s : slots) {
        s.staged = ggml_backend_event_new(dev);
        s.consumed = ggml_backend_event_new(dev);
        events = events && s.staged && s.consumed;
    }
    if (!ctx || !staging || !copy_backend || !events) {
        release();
        throw std::runtime_error("expert streaming: failed to allocate the staging buffer, copy backend or events");
    }
    char * base = (char *) ggml_backend_buffer_get_base(staging);
    for (int il : order) {
        for (size_t ip = 0; ip < weights[il].size(); ++ip) {
            ggml_tensor * t = ggml_dup_tensor(ctx, weights[il][ip]);
            ggml_format_name(t, "stream.%s", weights[il][ip]->name);
            char * addr = base + slot_offset[slot_of(il, group_of[il][ip])] + offsets[il][ip];
            if (ggml_backend_tensor_alloc(staging, t, addr) != GGML_STATUS_SUCCESS) {
                release();
                throw std::runtime_error("expert streaming: failed to place a staged tensor");
            }
            staged[il].push_back(t);
        }
    }

    thread = std::thread([this] { run(); });

    LLAMA_LOG_INFO("%s: %8.2f MiB staging buffer on %s (%zu slots for %d groups) for batches of at least %" PRId64 " tokens\n",
        __func__, staging_bytes/1024.0/1024.0, ggml_backend_dev_name(dev), slots.size(), n_groups, min_tokens);
}

llama_expert_stream::~llama_expert_stream() {
    if (thread.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }
    release();
}

void llama_expert_stream::release() {
    if (copy_backend) {
        ggml_backend_synchronize(copy_backend);
    }
    ggml_backend_synchronize(backend);
    if (sources_device) { ggml_backend_buffer_free(sources_device); sources_device = nullptr; }
    if (sources_host)   { ggml_backend_buffer_free(sources_host);   sources_host = nullptr; }
    if (ctx_sources)    { ggml_free(ctx_sources);                  ctx_sources = nullptr; }
    if (sources_done)   { ggml_backend_event_free(sources_done);   sources_done = nullptr; }
    for (auto & s : slots) {
        if (s.staged)   { ggml_backend_event_free(s.staged);   s.staged = nullptr; }
        if (s.consumed) { ggml_backend_event_free(s.consumed); s.consumed = nullptr; }
    }
    if (copy_backend) { ggml_backend_free(copy_backend);   copy_backend = nullptr; }
    if (staging)      { ggml_backend_buffer_free(staging); staging = nullptr; }
    if (ctx)          { ggml_free(ctx);                    ctx = nullptr; }
}

bool llama_expert_stream::reserve_sources(size_t bytes) {
    if (bytes <= sources_capacity) { return true; }
    auto * dev = ggml_backend_get_device(copy_backend);
    auto * host_type = ggml_backend_dev_host_buffer_type(dev);
    if (!host_type) { return false; }
    auto * context = ggml_init({ggml_tensor_overhead(), nullptr, true});
    if (!context) { return false; }
    auto * table = ggml_new_tensor_1d(context, GGML_TYPE_I8, bytes);
    auto * device = ggml_backend_alloc_ctx_tensors(context, copy_backend);
    auto * host = ggml_backend_buft_alloc_buffer(host_type, bytes);
    if (!device || !host || ggml_backend_buffer_get_type(host) != host_type) {
        if (device) { ggml_backend_buffer_free(device); }
        if (host) { ggml_backend_buffer_free(host); }
        ggml_free(context);
        return false;
    }
    if (sources_device) { ggml_backend_buffer_free(sources_device); }
    if (sources_host) { ggml_backend_buffer_free(sources_host); }
    if (ctx_sources) { ggml_free(ctx_sources); }
    ctx_sources = context;
    sources_table = table;
    sources_device = device;
    sources_host = host;
    sources_capacity = bytes;
    return true;
}

void llama_expert_stream::close_sources() {
    std::unique_lock<std::mutex> lock(mutex);
    if (!sources_active) { return; }
    // Queued jobs now use full uploads. Wait only for the jobs that took the plan, then for their copies: sources_done
    // follows the table upload and every reuse kernel on the copy stream.
    sources_active = false;
    cv.wait(lock, [&] { return sources_inflight == 0; });
    const auto jobs = source_jobs, host = source_host_bytes, resident = source_resident_bytes;
    source_groups.clear();
    lock.unlock();
    ggml_backend_event_synchronize(sources_done);
    LLAMA_LOG_INFO("expert_stream_reuse_done: {\"pass\":%" PRIu64 ",\"kernel_jobs\":%" PRIu64 ",\"host_bytes\":%" PRIu64 ",\"resident_bytes\":%" PRIu64 "}\n",
        source_pass, jobs, host, resident);
}

void llama_expert_stream::prepare_sources(const llama_moe_cache_exl3 * cache, int64_t n_tokens) {
    if (!reuse_requested || !streams(n_tokens)) { return; }
    close_sources();
    ++source_pass;
    size_t packed_bytes = 0, total_bytes = 0, resident_bytes = 0;
    const size_t capacity = cache ? cache->stream_capacity(backend) : 0;
    auto log = [&](const char * reason) {
        LLAMA_LOG_INFO("expert_stream_reuse: {\"pass\":%" PRIu64 ",\"n_tokens\":%" PRId64 ",\"blocks\":%d,\"packed_bytes\":%zu,\"total_bytes\":%zu,\"resident_bytes\":%zu,\"capacity_bytes\":%zu,\"reason\":\"%s\"}\n",
            source_pass, n_tokens, reuse_blocks, packed_bytes, total_bytes, resident_bytes, capacity, reason);
    };
    if (!cache || !stream_upload || !mapped_host) { log("unsupported"); return; }
    if (n_tokens < 512 || n_tokens > 1024) { log("width"); return; }
    std::vector<ggml_exl3_stream_copy> copies;
    std::vector<std::vector<source_group>> groups(weights.size());
    bool mapped = true;
    for (int il : order) {
        groups[il].resize(group_slots.size());
        for (size_t ip = 0; ip < weights[il].size();) {
            const int g = group_of[il][ip];
            if (ip + 2 >= weights[il].size() || group_of[il][ip + 2] != g ||
                    (ip + 3 < weights[il].size() && group_of[il][ip + 3] == g)) { log("layout"); return; }
            const auto * w = weights[il][ip];
            std::vector<const void *> residents;
            if (w->type != GGML_TYPE_I16 || !ggml_is_contiguous(w) || w->ne[1] != 1 || w->ne[3] != 1 ||
                    !w->nb[2] || w->nb[2]%16 || w->nb[2]/16 > UINT32_MAX || w->ne[2] <= 0 ||
                    uint64_t(w->ne[2]) > (1u << 20) - copies.size() || !cache->stream_sources(backend, w, residents)) {
                log("layout"); return;
            }
            source_group & plan = groups[il][g];
            plan.copy.first = copies.size();
            plan.copy.count = (uint32_t) w->ne[2];
            plan.copy.vectors = w->nb[2]/16;
            packed_bytes += ggml_nbytes(w);
            uint64_t vectors = uint64_t(plan.copy.count)*plan.copy.vectors;
            const void * host = mapped_host(w->data);
            if (!host || (uintptr_t(host) & 15)) { mapped = false; }
            for (size_t e = 0; e < residents.size(); ++e) {
                const void * src = residents[e] ? residents[e] : host ? (const char *) host + e*w->nb[2] : nullptr;
                if (residents[e]) { plan.resident_bytes += w->nb[2]; }
                if (src && (uintptr_t(src) & 15)) { mapped = false; }
                void * dst = (char *) staged[il][ip]->data + e*w->nb[2];
                if (uintptr_t(dst) & 15) { mapped = false; }
                copies.push_back({src, dst, plan.copy.vectors, 0});
            }
            for (int j = 0; j < 3; ++j) { plan.total_bytes += ggml_nbytes(weights[il][ip + j]); }
            for (int j = 0; j < 2; ++j) {
                const auto * aux = weights[il][ip + j + 1];
                if (aux->type != GGML_TYPE_F16 || !ggml_is_contiguous(aux) || ggml_nbytes(aux)%16) { log("layout"); return; }
                plan.copy.aux_src[j] = mapped_host(aux->data);
                plan.copy.aux_dst[j] = staged[il][ip + j + 1];
                if (!plan.copy.aux_src[j] || (uintptr_t(plan.copy.aux_src[j]) & 15)) { mapped = false; }
                vectors += ggml_nbytes(aux)/16;
            }
            if (vectors > UINT32_MAX - uint64_t(reuse_blocks)*256) { log("size"); return; }
            resident_bytes += plan.resident_bytes;
            total_bytes += plan.total_bytes;
            ip += 3;
        }
    }
    if (!resident_bytes || (long double) resident_bytes < 0.09L*total_bytes || (long double) resident_bytes < 0.8L*capacity) {
        log("residency"); return;
    }
    if (!mapped) { log("unmapped"); return; }
    const size_t bytes = copies.size()*sizeof(ggml_exl3_stream_copy);
    if (!reserve_sources(bytes)) { log("allocation"); return; }
    if (!sources_done && !(sources_done = ggml_backend_event_new(ggml_backend_get_device(copy_backend)))) { log("allocation"); return; }
    std::memcpy(ggml_backend_buffer_get_base(sources_host), copies.data(), bytes);
    ggml_backend_tensor_set_async(copy_backend, sources_table, ggml_backend_buffer_get_base(sources_host), 0, bytes);
    ggml_backend_event_record(sources_done, copy_backend);
    {
        std::lock_guard<std::mutex> lock(mutex);
        source_groups = std::move(groups);
        source_jobs = source_host_bytes = source_resident_bytes = 0;
        sources_active = true;
    }
    log("enabled");
}

int llama_expert_stream::slot_of(int il, int group) const {
    return group_first_slot[group] + position[il] % group_slots[group];
}

int llama_expert_stream::next_layer(int il, int steps) const {
    return order[(position[il] + steps) % order.size()];
}

void llama_expert_stream::set_borrowed(bool value) {
    if (borrowed == value) { return; }
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return queue.empty(); });
    }
    ggml_backend_synchronize(copy_backend);
    ggml_backend_synchronize(backend);
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto & s : slots) {
            s.layer = -1;
            s.uploaded = false;
        }
    }
    current_layer = current_group = -1;
    borrowed = value;
}

ggml_tensor * llama_expert_stream::alias(ggml_backend_t backend, const ggml_tensor * w, int64_t n_tokens) const {
    if (backend != this->backend || n_tokens < min_tokens) {
        return nullptr;
    }
    const auto it = index.find(w);
    return it == index.end() ? nullptr : staged[it->second.layer][it->second.index];
}

bool llama_expert_stream::copy(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t n_tokens) {
    if (backend != this->backend || n_tokens < min_tokens) {
        return false;
    }
    const auto it = index.find(w);
    if (it == index.end()) {
        return false;
    }
    const entry & e = it->second;
    GGML_ASSERT(!borrowed);
    acquire(e.layer, e.group);
    if (dst->data != staged[e.layer][e.index]->data) {
        ggml_backend_tensor_copy_async(backend, backend, staged[e.layer][e.index], dst);
    }
    return true;
}

void llama_expert_stream::acquire(int il, int group) {
    if (il == current_layer && group == current_group) {
        return;
    }
    std::unique_lock<std::mutex> lock(mutex);
    if (current_layer >= 0) {
        // everything that reads the previous group has been queued: its slot takes its next layer
        const int s = slot_of(current_layer, current_group);
        if (!slots[s].queued) {
            request(s, next_layer(current_layer, group_slots[current_group]));
        }
    }
    const int s = slot_of(il, group);
    if (slots[s].layer != il) {
        // not prefetched (the first batch, or a skipped layer): let a pending upload into the slot finish first
        cv.wait(lock, [&] { return !slots[s].queued; });
        if (slots[s].layer != il) {
            request(s, il);
        }
    }
    // the other slots of the group start on the following layers if they are idle (the first layers of a batch)
    for (int k = 1; k < group_slots[group]; ++k) {
        const int next = next_layer(il, k), s2 = slot_of(next, group);
        if (s2 != s && slots[s2].layer != next && !slots[s2].queued) {
            request(s2, next);
        }
    }
    cv.wait(lock, [&] { return slots[s].layer == il && slots[s].uploaded; });
    lock.unlock();
    ggml_backend_event_wait(backend, slots[s].staged);
    current_layer = il;
    current_group = group;
}

void llama_expert_stream::request(int s, int il) {
    // the compute stream has queued everything that reads the slot: the upload waits for it
    ggml_backend_event_record(slots[s].consumed, backend);
    slots[s].layer = il;
    slots[s].queued = true;
    slots[s].uploaded = false;
    queue.push_back(s);
    cv.notify_all();
}

void llama_expert_stream::run() {
    while (true) {
        int s, il;
        bool reuse = false;
        source_group plan;
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return stop || !queue.empty(); });
            if (stop) {
                return;
            }
            s = queue.front();
            il = slots[s].layer;
            if (sources_active) {
                for (size_t g = 0; g < group_slots.size(); ++g) {
                    if (slot_of(il, g) == s) { plan = source_groups[il][g]; reuse = true; ++sources_inflight; break; }
                }
            }
        }
        ggml_backend_event_synchronize(slots[s].consumed);
        const bool attempted = reuse;
        reuse = reuse && stream_upload(copy_backend, sources_table, &plan.copy, reuse_blocks);
        if (reuse) { ggml_backend_event_record(sources_done, copy_backend); }
        if (attempted && !reuse) {
            LLAMA_LOG_WARN("expert_stream_reuse: pass=%" PRIu64 " layer=%d slot=%d group validation failed, using full uploads\n", source_pass, il, s);
        }
        for (size_t ip = 0; !reuse && ip < weights[il].size(); ++ip) {
            if (slot_of(il, group_of[il][ip]) != s) {
                continue;
            }
            // from pageable memory this returns once the data is staged, so the thread, not the graph, waits for it
            ggml_backend_tensor_set_async(copy_backend, staged[il][ip], weights[il][ip]->data, 0, ggml_nbytes(weights[il][ip]));
        }
        ggml_backend_event_record(slots[s].staged, copy_backend);
        {
            std::lock_guard<std::mutex> lock(mutex);
            queue.pop_front();
            sources_inflight -= attempted;
            if (reuse) {
                ++source_jobs;
                source_resident_bytes += plan.resident_bytes;
                source_host_bytes += plan.total_bytes - plan.resident_bytes;
            }
            slots[s].queued = false;
            slots[s].uploaded = true;
        }
        cv.notify_all();
    }
}

llama_expert_stream_ptr llama_expert_stream_create(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
    int64_t min_tokens = 512;
    if (const char * value = std::getenv("LLAMA_EXPERT_STREAM")) {
        char * end = nullptr;
        min_tokens = std::strtoll(value, &end, 10);
        if (end == value || *end || min_tokens < 0) {
            throw std::invalid_argument("LLAMA_EXPERT_STREAM must be a row count, 0 to turn streaming off");
        }
        if (min_tokens == 0) {
            return nullptr;
        }
    }
    ggml_backend_t backend = nullptr;
    for (ggml_backend_t b : backends) {
        const auto type = ggml_backend_dev_type(ggml_backend_get_device(b));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (backend) {
                LLAMA_LOG_WARN("%s: expert streaming needs exactly one GPU, it is off\n", __func__);
                return nullptr;
            }
            backend = b;
        }
    }
    if (!backend) {
        return nullptr;
    }
    try {
        return std::make_unique<llama_expert_stream>(model, backend, min_tokens);
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: expert streaming is off: %s\n", __func__, e.what());
        return nullptr;
    }
}
