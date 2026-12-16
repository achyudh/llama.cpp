#include "llama-model.h"

#include "llama-impl.h"
#include "llama-env-settings.h"
#include "llama-model-loader.h"

#include "ggml-cpp.h"
#include "ggml-exl3.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

// The MTP experts go to the device if what the loader has placed there so far, the MTP blocks and a reserve for the HIP
// runtime and the smallest compute buffers fit in its free memory. The MTP layers are created last, so only their own
// tensors are still to come. Otherwise they stay in host memory like the trunk experts, as with LLAMA_EXL3_MTP_DEVICE=0:
// a device that runs out of memory fails later in ways that do not say so (a kernel load segfaults on HIP).
static bool exl3_mtp_fits(const llama_model_loader & ml, const llama_hparams & hparams, ggml_backend_dev_t dev) {
    constexpr size_t reserve = size_t(1024) << 20;
    size_t placed = 0;
    for (const auto & [key, ctx] : ml.ctx_map) {
        if (ggml_backend_buft_is_host(key.buft) || ggml_backend_buft_get_device(key.buft) != dev) {
            continue;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
            placed += ggml_backend_buft_get_alloc_size(key.buft, t);
        }
    }
    size_t mtp = 0;
    for (const auto & [name, w] : ml.weights_map) {
        int bid = -1;
        if (sscanf(name.c_str(), "blk.%d.", &bid) == 1 && bid >= (int) hparams.n_layer() && bid < (int) hparams.n_layer_all) {
            mtp += ggml_nbytes(w.tensor);
        }
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const bool fits = placed + mtp + reserve <= free;
    const auto mib = [](size_t bytes) { return bytes / (1024.0 * 1024.0); };
    if (fits) {
        LLAMA_LOG_INFO("%s: the EXL3 MTP experts go to %s: %.0f MiB placed, %.0f MiB of MTP blocks, %.0f MiB free\n",
            __func__, ggml_backend_dev_name(dev), mib(placed), mib(mtp), mib(free));
    } else {
        LLAMA_LOG_WARN("%s: the EXL3 MTP experts stay in host memory: %.0f MiB placed on %s, %.0f MiB of MTP blocks and a "
            "%.0f MiB reserve do not fit in its %.0f MiB free (LLAMA_EXL3_MTP_DEVICE=0 chooses this without the check)\n",
            __func__, mib(placed), ggml_backend_dev_name(dev), mib(mtp), mib(reserve), mib(free));
    }
    return fits;
}

// the first device buffer type in list whose device runs an EXL3 projection of this shape, or null
static ggml_backend_buffer_type_t exl3_device_buft(const buft_list_t * list, int64_t k, int64_t n, int bits_x2, int64_t experts) {
    if (!list) {
        return nullptr;
    }
    ggml_init_params params = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error("failed to create ggml context");
    }
    const int64_t words = (k/16)*(n/16)*(ggml_exl3_tile_size(bits_x2)/2);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I16, words, 1, experts);
    ggml_tensor * su  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, k, 1, experts);
    ggml_tensor * sv  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, n, 1, experts);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, 1);
    ggml_tensor * ids = experts > 1 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1) : nullptr;
    ggml_tensor * op  = ggml_mul_mat_exl3(ctx.get(), w, su, sv, x, ids, bits_x2);
    if (!op) {
        return nullptr;
    }
    for (const auto & [dev, buft] : *list) {
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_buft_is_host(buft)) {
            break;
        }
        // a dummy buffer lets supports_op check the buffer type, as in the loader's weight probe
        w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
        const bool supported = ggml_backend_dev_supports_op(dev, op);
        ggml_backend_buffer_free(w->buffer);
        w->buffer = nullptr;
        if (supported) {
            return buft;
        }
    }
    return nullptr;
}

// An EXL3 weight is stored as three tensors: the packed trellis words (I16 [words, 1, experts]) and the F16 input and
// output scale vectors suh [k, 1, experts] and svh [n, 1, experts]. The GGUF marks it with a per-tensor rate key,
// exl3.<name>.bits_x2.
bool llama_model_base::create_tensor_exl3(llama_model_loader & ml, const LLM_TN_IMPL & tn,
        const std::initializer_list<int64_t> & ne, int flags, const exl3_buft_lists & lists, ggml_tensor *& packed) {
    const std::string rate_key = "exl3." + tn.str() + ".bits_x2";
    const int64_t rate_id = gguf_find_key(ml.metadata, rate_key.c_str());
    if (rate_id < 0) {
        return false;
    }

    auto require_key = [&](const char * key, gguf_type type) {
        const int64_t id = gguf_find_key(ml.metadata, key);
        if (id < 0 || gguf_get_kv_type(ml.metadata, id) != type) {
            throw std::runtime_error(format("invalid EXL3 metadata: %s", key));
        }
        return id;
    };
    const int64_t version = require_key("exl3.version", GGUF_TYPE_UINT32);
    const int64_t book = require_key("exl3.codebook", GGUF_TYPE_STRING);
    if (arch != LLM_ARCH_QWEN4EXP || gguf_get_val_u32(ml.metadata, version) != 1 ||
        strcmp(gguf_get_val_str(ml.metadata, book), "mul1") ||
        gguf_get_kv_type(ml.metadata, rate_id) != GGUF_TYPE_UINT32 ||
        !tn.suffix || (strcmp(tn.suffix, "weight") &&
            !(tn.tensor == LLM_TENSOR_NEXTN_EH_PROJ &&
                (!strcmp(tn.suffix, "embedding.weight") || !strcmp(tn.suffix, "hidden.weight")))) ||
        ne.size() < 2 || ne.size() > 3) {
        throw std::runtime_error(format("unsupported EXL3 weight: %s", tn.str().c_str()));
    }
    const uint32_t rate = gguf_get_val_u32(ml.metadata, rate_id);
    const int64_t k = ne.begin()[0], n = ne.begin()[1], e = ne.size() == 3 ? ne.begin()[2] : 1;
    const size_t tile = rate <= 16 ? ggml_exl3_tile_size(rate) : 0;
    if (!tile || k <= 0 || n <= 0 || e <= 0 || k % 128 || n % 128 ||
        uint64_t(k/16) > uint64_t(INT64_MAX)/uint64_t(n/16)/tile/uint64_t(e)) {
        throw std::runtime_error(format("invalid EXL3 dimensions/rate: %s", tn.str().c_str()));
    }
    const int64_t words = (k/16)*(n/16)*(tile/2);
    const std::string su_suffix = std::string(tn.suffix) + ".suh";
    const std::string sv_suffix = std::string(tn.suffix) + ".svh";
    const LLM_TN_IMPL su_name(tn.arch, tn.tensor, su_suffix.c_str(), tn.bid, tn.xid);
    const LLM_TN_IMPL sv_name(tn.arch, tn.tensor, sv_suffix.c_str(), tn.bid, tn.xid);
    for (const auto & entry : {std::make_pair(tn.str(), GGML_TYPE_I16),
                              std::make_pair(su_name.str(), GGML_TYPE_F16),
                              std::make_pair(sv_name.str(), GGML_TYPE_F16)}) {
        const int64_t id = gguf_find_tensor(ml.metadata, entry.first.c_str());
        const auto * meta = ml.get_tensor_meta(entry.first.c_str());
        if (meta ? meta->type != entry.second : (id < 0 || gguf_get_tensor_type(ml.metadata, id) != entry.second)) {
            throw std::runtime_error(format("invalid EXL3 tensor type: %s", entry.first.c_str()));
        }
    }

    // dense banks and, if they fit (exl3_mtp_fits), the MTP experts run on the device; trunk experts stay in host memory
    // and are copied in when used
    const bool mtp_bank = e > 1 && !(flags & TENSOR_SKIP) &&
        tn.bid >= (int32_t) hparams.n_layer() && tn.bid < (int32_t) hparams.n_layer_all;
    buft_list_t device_list;
    if (e == 1 || (mtp_bank && exl3_mtp_device != 0)) {
        const llm_tensor_layer layer = llm_tensor_info_for(tn.tensor).layer;
        const buft_list_t * list = layer == LLM_TENSOR_LAYER_INPUT ? lists.input :
            layer == LLM_TENSOR_LAYER_OUTPUT ? lists.output : lists.layer;
        auto * buft = exl3_device_buft(list, k, n, int(rate), e);
        if (mtp_bank && exl3_mtp_device < 0) {
            if (!buft) {
                throw std::runtime_error("no device supports the resident EXL3 MTP bank: " + tn.str());
            }
            exl3_mtp_device = llama_get_env_settings().exl3_mtp_device && exl3_mtp_fits(ml, hparams, ggml_backend_buft_get_device(buft));
        }
        if (buft && (!mtp_bank || exl3_mtp_device == 1)) {
            device_list.emplace_back(ggml_backend_buft_get_device(buft), buft);
        }
    }
    const int exl3_flags = (flags & ~TENSOR_ALLOW_RESHAPE) | llama_model_loader::TENSOR_EXL3 |
        (device_list.empty() ? 0 : llama_model_loader::TENSOR_EXL3_DEVICE);
    auto load = [&](const LLM_TN_IMPL & name, std::initializer_list<int64_t> shape) {
        if (!device_list.empty()) {
            return ml.create_tensor(hparams, lists.cpu, &device_list, &device_list, &device_list, name, shape, exl3_flags);
        }
        return ml.create_tensor(hparams, lists.cpu, lists.input, lists.output, lists.layer, name, shape, exl3_flags);
    };
    packed = load(tn, {words, 1, e});
    auto * suh = load(su_name, {k, 1, e});
    auto * svh = load(sv_name, {n, 1, e});
    if (packed) {
        if (!suh || !svh) {
            throw std::runtime_error(format("incomplete EXL3 bank: %s", tn.str().c_str()));
        }
        exl3.emplace(packed, exl3_weight{suh, svh, int(rate), tn.tensor, tn.bid >= 0 && hparams.is_recr(tn.bid)});
    }
    return true;
}

int64_t llama_model_base::create_ngram_bias_exl3(llama_model_loader & ml) {
    const int64_t bits_id = gguf_find_key(ml.metadata, "exl3.ngram.bits");
    if (bits_id < 0) {
        return hparams.ple_head_dim;
    }

    auto require = [&](const char * key, gguf_type type) {
        const int64_t id = gguf_find_key(ml.metadata, key);
        if (id < 0 || gguf_get_kv_type(ml.metadata, id) != type) {
            throw std::runtime_error(format("invalid EXL3 n-gram metadata: %s", key));
        }
        return id;
    };
    const uint32_t bits = gguf_get_val_u32(ml.metadata, require("exl3.ngram.bits", GGUF_TYPE_UINT32));
    if (gguf_get_val_u32(ml.metadata, require("exl3.ngram.version", GGUF_TYPE_UINT32)) != 1 ||
        strcmp(gguf_get_val_str(ml.metadata, require("exl3.ngram.codebook", GGUF_TYPE_STRING)), "mul1") ||
        bits > 8 || !ggml_exl3_ngram_row_size(bits, hparams.ple_head_dim)) {
        throw std::runtime_error("unsupported EXL3 n-gram codec");
    }
    for (uint32_t h = 1; h < hparams.ple_n_heads; ++h) {
        if (hparams.ple_head_offsets[h] < uint64_t(hparams.ple_head_offsets[h-1]) + hparams.ple_head_vocab_sizes[h-1]) {
            throw std::runtime_error("EXL3 n-gram hash head ranges must be sorted and disjoint");
        }
    }
    exl3_ngram_bits = bits;
    per_layer_tok_embd_bias = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "bias"),
        {hparams.ple_head_dim, hparams.ple_n_heads}, llama_model_loader::TENSOR_EXL3);
    if (per_layer_tok_embd_bias->type != GGML_TYPE_F16) {
        throw std::runtime_error("EXL3 n-gram head bias must be F16");
    }
    return ggml_exl3_ngram_row_size(bits, hparams.ple_head_dim)/2;
}

int64_t llama_model_base::create_embd_signs_exl3(llama_model_loader & ml) {
    const int64_t bits_id = gguf_find_key(ml.metadata, "exl3.embd.bits");
    if (bits_id < 0) {
        return 0;
    }
    auto require = [&](const char * key, gguf_type type) {
        const int64_t id = gguf_find_key(ml.metadata, key);
        if (id < 0 || gguf_get_kv_type(ml.metadata, id) != type) {
            throw std::runtime_error(format("invalid EXL3 token embedding metadata: %s", key));
        }
        return id;
    };
    const uint32_t bits = gguf_get_val_u32(ml.metadata, require("exl3.embd.bits", GGUF_TYPE_UINT32));
    if (gguf_get_val_u32(ml.metadata, require("exl3.embd.version", GGUF_TYPE_UINT32)) != 1 ||
        strcmp(gguf_get_val_str(ml.metadata, require("exl3.embd.codebook", GGUF_TYPE_STRING)), "mul1") ||
        !ggml_exl3_ngram_row_size(bits, 256)) {
        throw std::runtime_error("unsupported EXL3 token embedding codec");
    }
    const int64_t groups = (hparams.n_embd + 255) / 256;
    exl3_embd_bits = bits;
    tok_embd_signs = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "signs"), {256, groups}, llama_model_loader::TENSOR_EXL3);
    if (tok_embd_signs->type != GGML_TYPE_F16) {
        throw std::runtime_error("EXL3 token embedding signs must be F16");
    }
    return groups * int64_t(ggml_exl3_ngram_row_size(bits, 256) / 2);
}

// The EXL3 GDN projections of a checkpoint have their value heads in grouped order (the heads of one key head next to
// each other), while the GDN ops take them tiled (value head j uses key head j % n_k), so build_exl3_mm reorders the
// activations around them: the value part of the QKV outputs, the z outputs and the output projection's inputs. A
// head is 128 columns, a whole Hadamard group of a bank, so moving whole heads (their 16 x 16 tiles and scales) is
// exact: the device banks get their heads in tiled order once here, and the graph leaves their activations as they
// are. Host-backed banks (their data can be a read-only mapping) keep the reorder.
void llama_model_base::load_tensors_exl3_gdn() {
    const int64_t nk = hparams.ssm_n_group, nv = hparams.ssm_dt_rank, hd = hparams.ssm_d_state;
    if (exl3.empty() || nk <= 0 || nv <= nk || nv % nk || hd % 128) {
        return;
    }
    // the grouped head of tiled head j
    auto grouped = [&](int64_t j) { return j / nk + (j % nk) * (nv / nk); };
    const int64_t t_start = ggml_time_us();
    size_t n_banks = 0, bytes = 0;
    for (auto & [packed, b] : exl3) {
        if (!b.gdn || (b.tensor != LLM_TENSOR_ATTN_QKV && b.tensor != LLM_TENSOR_ATTN_GATE && b.tensor != LLM_TENSOR_SSM_OUT)) {
            continue;
        }
        bool device = true;
        for (const ggml_tensor * t : {packed, (const ggml_tensor *) b.suh, (const ggml_tensor *) b.svh}) {
            device = device && t->buffer && !ggml_backend_buffer_is_host(t->buffer);
        }
        if (!device) {
            continue;
        }
        const bool outputs = b.tensor != LLM_TENSOR_SSM_OUT; // permute output columns, else input rows
        const int64_t k = b.suh->ne[0], n = b.svh->ne[0];
        // the first permuted column of the outputs: the QKV projection's values follow its queries and keys
        const int64_t first = b.tensor == LLM_TENSOR_ATTN_QKV ? 2*nk*hd : 0;
        if (packed->ne[2] != 1 || (outputs ? n != first + nv*hd : k != nv*hd)) {
            throw std::runtime_error(format("unexpected EXL3 GDN bank shape: %s", packed->name));
        }
        const size_t tile = ggml_exl3_tile_size(b.bits_x2), row = size_t(n/16) * tile, head_tiles = hd/16;
        std::vector<uint8_t> src(ggml_nbytes(packed)), dst;
        ggml_tensor * scale = outputs ? b.svh : b.suh;
        std::vector<ggml_fp16_t> s_src(ggml_nelements(scale)), s_dst;
        ggml_backend_tensor_get(packed, src.data(), 0, src.size());
        ggml_backend_tensor_get(scale, s_src.data(), 0, ggml_nbytes(scale));
        dst = src;
        s_dst = s_src;
        const int64_t s0 = outputs ? first : 0;
        for (int64_t j = 0; j < nv; ++j) {
            const int64_t g = grouped(j);
            if (outputs) {
                // in each K tile row, the head's N tiles are contiguous
                for (int64_t kt = 0; kt < k/16; ++kt) {
                    memcpy(dst.data() + kt*row + (first/16 + j*head_tiles)*tile, src.data() + kt*row + (first/16 + g*head_tiles)*tile,
                           head_tiles*tile);
                }
            } else {
                // the head's K tile rows are contiguous
                memcpy(dst.data() + j*head_tiles*row, src.data() + g*head_tiles*row, head_tiles*row);
            }
            memcpy(s_dst.data() + s0 + j*hd, s_src.data() + s0 + g*hd, hd*sizeof(ggml_fp16_t));
        }
        ggml_backend_tensor_set(const_cast<ggml_tensor *>(packed), dst.data(), 0, dst.size());
        ggml_backend_tensor_set(scale, s_dst.data(), 0, ggml_nbytes(scale));
        b.tiled = true;
        n_banks++;
        bytes += src.size();
    }
    if (n_banks > 0) {
        LLAMA_LOG_INFO("%s: value heads of %zu EXL3 GDN banks (%.2f MiB) put in tiled order in %.1f ms\n", __func__, n_banks,
            bytes / 1024.0 / 1024.0, (ggml_time_us() - t_start) / 1000.0);
    }
}

void llama_model::get_embd_rows(const llama_token * tokens, size_t n_tokens, float * out, size_t out_elements) const {
    const auto * table = tok_embd;
    const auto * signs = tok_embd_signs;
    const size_t n_embd = hparams.n_embd;
    const int groups = signs ? int(signs->ne[1]) : 0;
    const size_t row_bytes = groups * ggml_exl3_ngram_row_size(exl3_embd_bits, 256);
    if (!row_bytes || !table || table->type != GGML_TYPE_I16 || signs->type != GGML_TYPE_F16 || signs->ne[0] != 256 ||
        !ggml_is_matrix(table) || !ggml_is_contiguous(table) || !ggml_is_contiguous(signs) ||
        size_t(table->ne[0])*2 != row_bytes || !table->data || !signs->data || !table->buffer || !signs->buffer ||
        !ggml_backend_buffer_is_host(table->buffer) || !ggml_backend_buffer_is_host(signs->buffer) ||
        out_elements != n_tokens*n_embd || (n_tokens && (!tokens || !out))) {
        throw std::runtime_error("invalid EXL3 token embedding gather descriptor");
    }
    std::vector<size_t> order(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= table->ne[1]) {
            throw std::runtime_error("EXL3 token embedding row is out of range");
        }
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tokens[a] < tokens[b]; });
    std::vector<int32_t> unique;
    unique.reserve(n_tokens);
    for (size_t i : order) {
        if (unique.empty() || unique.back() != tokens[i]) { unique.push_back(tokens[i]); }
    }
    if (can_prefetch.count(table)) { llama_prefetch_rows(table, unique.data(), unique.size()); }
    for (size_t i = 0; i < order.size();) {
        const int32_t row = tokens[order[i]];
        float * first = out + order[i]*n_embd;
        if (!ggml_exl3_decode_embd_row((const uint8_t *) table->data + size_t(row)*table->nb[1], row_bytes, exl3_embd_bits,
                groups, (const ggml_fp16_t *) signs->data, first, n_embd)) {
            throw std::runtime_error("EXL3 token embedding row decode failed");
        }
        for (++i; i < order.size() && tokens[order[i]] == row; ++i) {
            std::memcpy(out + order[i]*n_embd, first, n_embd*sizeof(float));
        }
    }
}

size_t llama_model::get_ngram_rows(const int32_t * rows, size_t n_rows, ggml_fp16_t * out, size_t out_elements,
                                   size_t max_threads) const {
    const auto * table = per_layer_tok_embd;
    const auto * bias = per_layer_tok_embd_bias;
    const int dim = hparams.ple_head_dim;
    const size_t row_bytes = ggml_exl3_ngram_row_size(exl3_ngram_bits, dim);
    const size_t heads = hparams.ple_n_heads;
    if (!row_bytes || !heads || heads > LLAMA_MAX_PLE_HEADS || !table || !bias ||
        table->type != GGML_TYPE_I16 || bias->type != GGML_TYPE_F16 ||
        !ggml_is_matrix(table) || !ggml_is_matrix(bias) || !ggml_is_contiguous(table) || !ggml_is_contiguous(bias) ||
        table->ne[0] != int64_t(row_bytes/2) || bias->ne[0] != dim || bias->ne[1] != int64_t(heads) ||
        !table->data || !bias->data || !table->buffer || !bias->buffer ||
        !ggml_backend_buffer_is_host(table->buffer) || !ggml_backend_buffer_is_host(bias->buffer) ||
        n_rows > SIZE_MAX/(size_t(dim)*sizeof(ggml_fp16_t)) || out_elements != n_rows*size_t(dim) ||
        (n_rows && (!rows || !out))) {
        throw std::runtime_error("invalid EXL3 n-gram gather descriptor");
    }
    for (size_t h = 0; h < heads; ++h) {
        const uint64_t start = hparams.ple_head_offsets[h], size = hparams.ple_head_vocab_sizes[h];
        if (!size || start + size > uint64_t(table->ne[1]) ||
            (h && start < uint64_t(hparams.ple_head_offsets[h-1]) + hparams.ple_head_vocab_sizes[h-1])) {
            throw std::runtime_error("invalid EXL3 n-gram hash head ranges");
        }
    }
    std::vector<size_t> order(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        if (rows[i] < 0 || rows[i] >= table->ne[1]) {
            throw std::runtime_error("EXL3 n-gram row is out of range");
        }
        order[i] = i;
    }
    const auto begin = hparams.ple_head_offsets.begin();
    auto head_of = [&](int32_t row) {
        const auto it = std::upper_bound(begin, begin + heads, uint32_t(row));
        if (it == begin) { throw std::runtime_error("EXL3 n-gram row has no hash head"); }
        const size_t head = it - begin - 1;
        if (uint64_t(row) >= uint64_t(hparams.ple_head_offsets[head]) + hparams.ple_head_vocab_sizes[head]) {
            throw std::runtime_error("EXL3 n-gram row is outside its hash head");
        }
        return head;
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });
    std::vector<int32_t> unique;
    unique.reserve(n_rows);
    for (size_t i : order) {
        if (unique.empty() || unique.back() != rows[i]) { head_of(rows[i]); unique.push_back(rows[i]); }
    }
    if (can_prefetch.count(table)) { llama_prefetch_rows(table, unique.data(), unique.size()); }
    // decodes the sorted entries [i0, i1), which start and end at row boundaries (head_of() has checked every row)
    std::atomic<bool> failed = false;
    auto decode = [&](size_t i0, size_t i1) {
        ggml_fp16_t decoded[256];
        for (size_t i = i0; i < i1;) {
            const int32_t row = rows[order[i]];
            const size_t head = head_of(row);
            if (!ggml_exl3_decode_ngram_row((const uint8_t *) table->data + size_t(row)*table->nb[1], row_bytes,
                    exl3_ngram_bits, dim, (const ggml_fp16_t *) bias->data + head*dim, dim, decoded, dim)) {
                failed = true;
                return;
            }
            do {
                std::memcpy(out + order[i]*dim, decoded, dim*sizeof(ggml_fp16_t));
                ++i;
            } while (i < i1 && rows[order[i]] == row);
        }
    };
    // a prefill ubatch gathers rows for thousands of tokens, mostly from pages of the table that are not resident: decode
    // them and take their page faults on several threads
    size_t n_threads = std::min<size_t>(unique.size()/2048 + 1, std::max(1u, std::thread::hardware_concurrency()/2));
    if (max_threads) {
        n_threads = std::min(n_threads, max_threads);
    }
    if (n_threads <= 1) {
        decode(0, order.size());
    } else {
        // split at row boundaries into about equal parts
        std::vector<size_t> bounds = { 0 };
        for (size_t t = 1; t < n_threads; ++t) {
            size_t b = std::max(bounds.back(), order.size()*t/n_threads);
            while (b > 0 && b < order.size() && rows[order[b]] == rows[order[b - 1]]) {
                ++b;
            }
            bounds.push_back(b);
        }
        bounds.push_back(order.size());
        std::vector<std::thread> workers;
        for (size_t t = 0; t + 1 < bounds.size(); ++t) {
            if (bounds[t] < bounds[t + 1]) {
                workers.emplace_back(decode, bounds[t], bounds[t + 1]);
            }
        }
        for (auto & w : workers) {
            w.join();
        }
    }
    if (failed) {
        throw std::runtime_error("EXL3 n-gram row decode failed");
    }
    return unique.size();
}
