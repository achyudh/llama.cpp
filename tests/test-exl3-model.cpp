#undef NDEBUG
#include "llama.h"
#include "../src/llama-model.h"
#include "../src/llama-model-saver.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-exl3.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <vector>

// CPU storage and arithmetic with a separate device/buffer identity, to exercise real scheduler copies.
static ggml_backend_device test_device;
static ggml_backend_buffer_type test_buft;
static ggml_backend_dev_t cpu_device;
// set when the compressed fixture has an EXL3 n-gram table: lazy rows, and tokens that repeat so the hash windows differ
static bool ngram_inputs = false;
static const char * device_name(ggml_backend_dev_t) { return "EXL3-test-device"; }
static const char * buffer_name(ggml_backend_buffer_type_t) { return "EXL3-test-buffer"; }
static enum ggml_backend_dev_type device_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void device_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 1024*1024*1024; }
static void device_props(ggml_backend_dev_t, ggml_backend_dev_props * p) {
    ggml_backend_dev_get_props(cpu_device, p);
    p->name = "EXL3-test-device";
    p->description = "CPU cache integration test";
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    p->caps.buffer_from_host_ptr = false;
    p->caps.events = false;
}
static ggml_backend_buffer_type_t device_buft(ggml_backend_dev_t) { return &test_buft; }
static ggml_backend_buffer_type_t device_host_buft(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
static bool buffer_host(ggml_backend_buffer_type_t) { return false; }
static ggml_backend_buffer_t buffer_alloc(ggml_backend_buffer_type_t, size_t size) {
    auto * b = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (b) { b->buft = &test_buft; }
    return b;
}
static bool device_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &test_buft; }
static bool device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return ggml_backend_dev_supports_op(cpu_device, op);
}
static bool device_offload_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL_MAT_EXL3;
}
static ggml_backend_t device_init(ggml_backend_dev_t, const char *) {
    auto * b = ggml_backend_cpu_init();
    b->device = &test_device;
    ggml_backend_cpu_set_n_threads(b, 2);
    return b;
}
static void init_device() {
    cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu_device);
    test_device = *cpu_device;
    test_device.iface.get_name = device_name;
    test_device.iface.get_type = device_type;
    test_device.iface.get_memory = device_memory;
    test_device.iface.get_props = device_props;
    test_device.iface.get_buffer_type = device_buft;
    test_device.iface.get_host_buffer_type = device_host_buft;
    test_device.iface.init_backend = device_init;
    test_device.iface.supports_op = device_supports_op;
    test_device.iface.supports_buft = device_supports_buft;
    test_device.iface.offload_op = device_offload_op;
    test_buft = *ggml_backend_cpu_buffer_type();
    test_buft.device = &test_device;
    test_buft.iface.get_name = buffer_name;
    test_buft.iface.alloc_buffer = buffer_alloc;
    test_buft.iface.is_host = buffer_host;
}

static llama_model * load(const char * file, bool device) {
    auto p = llama_model_default_params();
    ggml_backend_dev_t devices[] = { device ? &test_device : nullptr, nullptr };
    p.devices = devices;
    p.n_gpu_layers = device ? 99 : 0;
    p.load_mtp = true;
    p.load_mode = LLAMA_LOAD_MODE_MMAP;
    p.check_tensors = true;
    if (ngram_inputs) { p.lazy_mode = LLAMA_LAZY_MODE_ON; }
    auto * m = llama_model_load_from_file(file, p);
    if (!m) { throw std::runtime_error("model load failed"); }
    return m;
}

static std::vector<float> run(llama_model * model, int rows, bool mtp, size_t cache) {
    auto p = llama_context_default_params();
    p.n_ctx = 128; p.n_batch = 32; p.n_ubatch = rows;
    p.n_threads = p.n_threads_batch = 2;
    p.ctx_type = mtp ? LLAMA_CONTEXT_TYPE_MTP : LLAMA_CONTEXT_TYPE_DEFAULT;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.moe_cache_size = cache;
    auto * ctx = llama_init_from_model(model, p);
    if (!ctx) { throw std::runtime_error("context init failed"); }
    auto * batch = llama_batch_ext_init(ctx);
    std::vector<float> h(llama_model_n_embd_out(model));
    for (size_t j = 0; j < h.size(); ++j) { h[j] = std::sin(float(j)*.03f)*.1f; }
    std::vector<float> result;
    for (int start = 0; start < 10; start += rows) {
        llama_batch_ext_clear(batch);
        const int count = std::min(rows, 10-start);
        for (int j = 0; j < count; ++j) {
            const int32_t tokens[] = {0,7,0,14,0,0,21,28,0,35};
            const int id = llama_batch_ext_add_token(batch, 0, ngram_inputs ? tokens[start+j] : (start+j)*7 % 128);
            const llama_pos pos[] = { start+j, start+j, start+j, 0 };
            assert(id >= 0 && llama_batch_ext_set_pos(batch, id, pos));
            if (mtp) { assert(llama_batch_ext_set_embd_state(batch, id, {h.data(), 1, h.size()})); }
            assert(llama_batch_ext_set_output_logits(batch, id, true));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { throw std::runtime_error("decode failed"); }
        for (int j = 0; j < count; ++j) {
            const float * y = llama_get_logits_ith(ctx, j);
            result.insert(result.end(), y, y+128);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return result;
}

static void compare(const std::vector<float> & ref, const std::vector<float> & got, bool exact) {
    assert(ref.size() == got.size());
    double sq = 0, error = 0, peak = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        assert(std::isfinite(ref[i]) && std::isfinite(got[i]));
        const double delta = double(ref[i])-got[i];
        error += delta*delta; sq += double(ref[i])*ref[i]; peak = std::max(peak, std::abs(delta));
    }
    const double rel = std::sqrt(error/std::max(sq, 1e-30));
    printf("full graph: exact=%d relative_rms=%.9g max_abs=%.9g\n", exact, rel, peak);
    if (exact) { assert(std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)) == 0); }
    else { assert(rel < 1e-4 && peak < 1e-4); }
}

static void compare_tensors(const ggml_tensor * a, const ggml_tensor * b) {
    assert(ggml_nbytes(a) == ggml_nbytes(b));
    std::vector<uint8_t> bytes(ggml_nbytes(b));
    ggml_backend_tensor_get(b, bytes.data(), 0, bytes.size());
    assert(!memcmp(a->data, bytes.data(), bytes.size()));
}

static int test_main(int argc, char ** argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s compressed.gguf reconstructed.gguf\n", argv[0]); return 1; }
    llama_backend_init();
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) { fputs(text, stderr); }
    }, nullptr);
    init_device();
    {
        gguf_context_ptr meta(gguf_init_from_file(argv[1], {true, nullptr}));
        ngram_inputs = meta && gguf_find_key(meta.get(), "exl3.ngram.bits") >= 0;
    }
    auto * quant = load(argv[1], false);
    auto * ref = load(argv[2], false);
    auto load_params = llama_model_default_params();
    load_params.n_gpu_layers = 0; load_params.load_mtp = true; load_params.no_alloc = true;
    load_params.load_mode = LLAMA_LOAD_MODE_NONE;
    auto * descriptor = llama_model_load_from_file(argv[1], load_params);
    assert(descriptor && descriptor->exl3.size() == quant->exl3.size());
    llama_model_free(descriptor);
    load_params.no_alloc = false; load_params.load_mtp = false;
    auto * trunk = llama_model_load_from_file(argv[1], load_params);
    assert(trunk && trunk->exl3.size() < quant->exl3.size() && !trunk->layers.back().nextn.fc_hidden);
    compare(run(quant, 4, false, 0), run(trunk, 4, false, 0), true);
    llama_model_free(trunk);
    gguf_context_ptr bad(gguf_init_from_file(argv[1], {true, nullptr}));
    assert(bad);
    load_params.no_alloc = true; load_params.load_mtp = true;
    gguf_set_val_u32(bad.get(), "exl3.version", 2);
    assert(!llama_model_init_from_user(bad.get(), nullptr, nullptr, load_params));
    gguf_set_val_u32(bad.get(), "exl3.version", 1);
    gguf_set_val_str(bad.get(), "exl3.codebook", "unknown");
    assert(!llama_model_init_from_user(bad.get(), nullptr, nullptr, load_params));
    gguf_set_val_str(bad.get(), "exl3.codebook", "mul1");
    gguf_set_val_str(bad.get(), "exl3.output.weight.bits_x2", "12");
    assert(!llama_model_init_from_user(bad.get(), nullptr, nullptr, load_params));
    for (bool mtp : {false, true}) {
        for (int rows : {1,4,5}) { compare(run(ref, rows, mtp, 0), run(quant, rows, mtp, 0), false); }
    }
    const std::string path = (std::filesystem::temp_directory_path() /
        ("test-exl3-model-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    {
        llama_model_saver saver(quant);
        saver.add_kv_from_model(); saver.add_tensors_from_model(); saver.save(path);
    }
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0; params.load_mtp = true; params.load_mode = LLAMA_LOAD_MODE_NONE;
    auto * roundtrip = llama_model_load_from_file(path.c_str(), params);
    assert(roundtrip && roundtrip->exl3.size() == quant->exl3.size());
    assert(roundtrip->exl3_ngram_bits == quant->exl3_ngram_bits);
    if (quant->exl3_ngram_bits) {
        compare_tensors(quant->per_layer_tok_embd, roundtrip->per_layer_tok_embd);
        compare_tensors(quant->per_layer_tok_embd_bias, roundtrip->per_layer_tok_embd_bias);
    }
    for (const auto & entry : quant->exl3) {
        const auto found = std::find_if(roundtrip->exl3.begin(), roundtrip->exl3.end(), [&](const auto & other) {
            return !strcmp(entry.first->name, other.first->name);
        });
        assert(found != roundtrip->exl3.end() && found->second.bits_x2 == entry.second.bits_x2);
        compare_tensors(entry.first, found->first);
        compare_tensors(entry.second.suh, found->second.suh);
        compare_tensors(entry.second.svh, found->second.svh);
    }
    compare(run(quant, 1, true, 0), run(roundtrip, 1, true, 0), true);
    llama_model_free(roundtrip);
    std::filesystem::remove(path);
    // on a device, with a MoE cache requested: llama_context disables the cache for EXL3 experts
    auto * cached = load(argv[1], true);
    for (bool mtp : {false, true}) {
        for (int rows : {1,4,5}) { compare(run(quant, rows, mtp, 0), run(cached, rows, mtp, 1280*1024), true); }
    }
    llama_model_free(cached); llama_model_free(ref); llama_model_free(quant);
    llama_backend_free();
    puts("EXL3 full-model graph integration passed (CPU test device, not ROCm qualification)");
    return 0;
}

int main(int argc, char ** argv) {
    try { return test_main(argc, argv); }
    catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
