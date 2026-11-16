#include "llama-model.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "ggml-exl3.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

// An EXL3 weight is stored as three tensors: the packed trellis words (I16 [words, 1, experts]) and the F16 input and
// output scale vectors suh [k, 1, experts] and svh [n, 1, experts]. The GGUF marks it with a per-tensor rate key,
// exl3.<name>.bits_x2.
bool llama_model_base::create_tensor_exl3(llama_model_loader & ml, const LLM_TN_IMPL & tn,
        const std::initializer_list<int64_t> & ne, int flags, const exl3_loader_t & load, ggml_tensor *& packed) {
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
    const int exl3_flags = (flags & ~TENSOR_ALLOW_RESHAPE) | llama_model_loader::TENSOR_EXL3;
    packed = load(tn, {words, 1, e}, exl3_flags);
    auto * suh = load(su_name, {k, 1, e}, exl3_flags);
    auto * svh = load(sv_name, {n, 1, e}, exl3_flags);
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
