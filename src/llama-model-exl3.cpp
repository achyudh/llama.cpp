#include "llama-model.h"

#include "llama-impl.h"
#include "llama-model-loader.h"

#include "ggml-exl3.h"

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
