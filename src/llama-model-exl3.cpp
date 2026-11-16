#include "llama-model.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "ggml-cpp.h"
#include "ggml-exl3.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

// the first device buffer type in list whose device runs an EXL3 projection of this shape, or null
static ggml_backend_buffer_type_t exl3_device_buft(const buft_list_t * list, int64_t k, int64_t n, int bits_x2, int64_t experts) {
    // LLAMA_EXL3_DENSE_HOST=1 keeps dense banks in host memory, to compare placements
    static const bool host = getenv("LLAMA_EXL3_DENSE_HOST") && atoi(getenv("LLAMA_EXL3_DENSE_HOST"));
    if (!list || host) {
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

    // dense banks and, with LLAMA_EXL3_MTP_DEVICE=1, the MTP experts run on the device; trunk experts stay in host
    // memory and are copied in when used
    static const bool mtp_device = [] {
        const char * value = getenv("LLAMA_EXL3_MTP_DEVICE");
        if (value && strcmp(value, "0") && strcmp(value, "1")) {
            throw std::invalid_argument("LLAMA_EXL3_MTP_DEVICE must be 0 or 1");
        }
        return value && !strcmp(value, "1");
    }();
    const bool mtp_experts = mtp_device && e > 1 && !(flags & TENSOR_SKIP) &&
        tn.bid >= (int32_t) hparams.n_layer() && tn.bid < (int32_t) hparams.n_layer_all;
    buft_list_t device_list;
    if (e == 1 || mtp_experts) {
        const llm_tensor_layer layer = llm_tensor_info_for(tn.tensor).layer;
        const buft_list_t * list = layer == LLM_TENSOR_LAYER_INPUT ? lists.input :
            layer == LLM_TENSOR_LAYER_OUTPUT ? lists.output : lists.layer;
        if (auto * buft = exl3_device_buft(list, k, n, int(rate), e)) {
            device_list.emplace_back(ggml_backend_buft_get_device(buft), buft);
        } else if (mtp_experts) {
            throw std::runtime_error("no device supports the resident EXL3 MTP bank: " + tn.str());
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

size_t llama_model::get_ngram_rows(const int32_t * rows, size_t n_rows, ggml_fp16_t * out, size_t out_elements) const {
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
    ggml_fp16_t decoded[256];
    for (size_t i = 0; i < order.size();) {
        const int32_t row = rows[order[i]];
        const size_t head = head_of(row);
        if (!ggml_exl3_decode_ngram_row((const uint8_t *) table->data + size_t(row)*table->nb[1], row_bytes,
                exl3_ngram_bits, dim, (const ggml_fp16_t *) bias->data + head*dim, dim, decoded, dim)) {
            throw std::runtime_error("EXL3 n-gram row decode failed");
        }
        do {
            std::memcpy(out + order[i]*dim, decoded, dim*sizeof(ggml_fp16_t));
            ++i;
        } while (i < order.size() && rows[order[i]] == row);
    }
    return unique.size();
}
