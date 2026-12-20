#include "ggml-cuda/exl3.cuh"
#include "ggml-exl3.h"
#include "gguf.h"

#undef NDEBUG
#include <algorithm>
#include <array>
#include <cassert>
#include "test-moe-resolve.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static __global__ void codebook_kernel(uint16_t * dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = __half_as_ushort(ggml_cuda_exl3_mul1(i));
}

template<int bits>
static __global__ void tile_kernel(const uint32_t * p, uint16_t * dst) {
    const int i = threadIdx.x, lane = i / 8, j = i % 8;
    const int row = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
    const int col = lane / 4 + ((j & 4) ? 8 : 0);
    dst[row * 16 + col] = __half_as_ushort(ggml_cuda_exl3_weight<bits>(p, i));
}

template<int bits, bool pair = false>
static __global__ void fragment_kernel(const uint32_t * p, uint16_t * dst) {
    const int lane = threadIdx.x;
    half w[8];
    ggml_cuda_exl3_fragment<bits, pair>(p, lane, w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int col = lane / 4 + ((j & 4) ? 8 : 0);
        dst[row * 16 + col] = __half_as_ushort(w[j]);
    }
}

template<int bits>
static __global__ void fragment_register_kernel(const uint32_t * p, uint16_t * dst) {
    const int lane = threadIdx.x;
    const uint32_t word = lane < 4 * bits ? p[lane] : 0;
    half2 w[4];
    ggml_cuda_exl3_fragment2<bits, false, true>(&word, lane, w);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int col = lane / 4 + ((j & 4) ? 8 : 0);
        dst[row * 16 + col] = __half_as_ushort(j & 1 ? __high2half(w[j / 2]) : __low2half(w[j / 2]));
    }
}

static void codec(const char * path) {
    std::ifstream in(path, std::ios::binary);
    assert(in);
    uint16_t * device;
    uint32_t * packed;
    CUDA_CHECK(cudaMalloc((void **) &device, 65536 * 2));
    CUDA_CHECK(cudaMalloc((void **) &packed, 256));
    std::vector<uint16_t> expected(65536), actual(65536);
    assert(in.read((char *) expected.data(), 65536 * 2));
    codebook_kernel<<<256, 256>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(actual.data(), device, 65536 * 2, cudaMemcpyDeviceToHost));
    assert(actual == expected);
    unsigned bits, length, count = 0, pairs10 = 0, pairs12 = 0, pairs14 = 0, shuffled = 0;
    while (in.read((char *) &bits, 4)) {
        assert(in.read((char *) &length, 4));
        assert(length == ggml_exl3_tile_size(bits) && length <= 256);
        std::vector<char> p(length);
        assert(in.read(p.data(), length));
        assert(in.read((char *) expected.data(), 512));
        CUDA_CHECK(cudaMemcpy(packed, p.data(), length, cudaMemcpyHostToDevice));
#define TILE_CASE(b) case b: tile_kernel<b><<<1, 256>>>(packed, device); fragment_kernel<b><<<1, 32>>>(packed, device + 256); break
        switch (bits) {
            TILE_CASE(2); TILE_CASE(3); TILE_CASE(4); TILE_CASE(5); TILE_CASE(6); TILE_CASE(7);
            TILE_CASE(8); TILE_CASE(10); TILE_CASE(12); TILE_CASE(14); TILE_CASE(16);
            default: assert(false);
        }
#undef TILE_CASE
        if (bits == 7) { fragment_register_kernel<7><<<1, 32>>>(packed, device + 512); ++shuffled; }
        if (bits == 8) { fragment_register_kernel<8><<<1, 32>>>(packed, device + 512); ++shuffled; }
        if (bits == 10) { fragment_kernel<10, true><<<1, 32>>>(packed, device + 512); ++pairs10; }
        if (bits == 12) { fragment_kernel<12, true><<<1, 32>>>(packed, device + 512); ++pairs12; }
        if (bits == 14) { fragment_kernel<14, true><<<1, 32>>>(packed, device + 512); ++pairs14; }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(actual.data(), device, bits == 7 || bits == 8 || bits == 10 || bits == 12 || bits == 14 ? 1536 : 1024, cudaMemcpyDeviceToHost));
        assert(std::equal(actual.begin(), actual.begin() + 256, expected.begin()));
        assert(std::equal(actual.begin() + 256, actual.begin() + 512, expected.begin()));
        if (bits == 7 || bits == 8 || bits == 10 || bits == 12 || bits == 14) { assert(std::equal(actual.begin() + 512, actual.begin() + 768, expected.begin())); }
        ++count;
    }
    assert(in.eof() && in.gcount() == 0 && count > 0 && pairs10 > 0 && pairs12 > 0 && pairs14 > 0 && shuffled > 0);
    CUDA_CHECK(cudaFree(packed)); CUDA_CHECK(cudaFree(device));
    std::printf("{\"codebook_entries\":65536,\"exact_tiles\":%u,\"exact_fragments\":%u,\"paired_k5_tiles\":%u,\"paired_k6_tiles\":%u,\"paired_k7_tiles\":%u,\"shuffled_tiles\":%u}\n", count, count, pairs10, pairs12, pairs14, shuffled);
}

static void save_output(const std::string & path, ggml_tensor * out) {
    std::vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    std::ofstream f(path, std::ios::binary);
    assert(f.write((const char *) values.data(), ggml_nbytes(out)));
}

static double time_stage(const ggml_cuda_exl3_args & a, ggml_cuda_exl3_mode mode, ggml_cuda_exl3_stage stage, cudaStream_t stream) {
    hipEvent_t start, stop;
    CUDA_CHECK(hipEventCreate(&start)); CUDA_CHECK(hipEventCreate(&stop));
    for (int i = 0; i < 10; ++i) { ggml_cuda_exl3_launch(a, mode, stage, stream); }
    hipGraph_t graph;
    hipGraphExec_t executable;
    CUDA_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    for (int i = 0; i < 50; ++i) { ggml_cuda_exl3_launch(a, mode, stage, stream); }
    CUDA_CHECK(hipStreamEndCapture(stream, &graph));
    CUDA_CHECK(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    std::vector<double> samples;
    for (int group = 0; group < 7; ++group) {
        CUDA_CHECK(hipEventRecord(start, stream));
        CUDA_CHECK(hipGraphLaunch(executable, stream));
        CUDA_CHECK(hipEventRecord(stop, stream)); CUDA_CHECK(hipEventSynchronize(stop));
        float ms;
        CUDA_CHECK(hipEventElapsedTime(&ms, start, stop));
        samples.push_back(ms * 1000 / 50);
    }
    CUDA_CHECK(hipGraphExecDestroy(executable)); CUDA_CHECK(hipGraphDestroy(graph));
    CUDA_CHECK(hipEventDestroy(start)); CUDA_CHECK(hipEventDestroy(stop));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void projection(const char * bank, const char * input, const char * prefix) {
    ggml_context * weights = nullptr, * inputs = nullptr;
    auto * meta = gguf_init_from_file(bank, {false, &weights});
    auto * data = gguf_init_from_file(input, {false, &inputs});
    ggml_exl3_bundle b = {};
    assert(meta && data && ggml_exl3_load_bundle(meta, weights, &b));
    auto * backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> copies;
    auto copy = [&](ggml_tensor * source) -> ggml_tensor * {
        if (!source) { return nullptr; }
        auto * tensor = ggml_dup_tensor(ctx, source);
        copies.emplace_back(source, tensor);
        return tensor;
    };
    auto * p = copy(b.packed), * su = copy(b.suh), * sv = copy(b.svh);
    auto * x = copy(ggml_get_tensor(inputs, "input")), * ids = copy(ggml_get_tensor(inputs, "ids"));
    auto * out = ggml_mul_mat_exl3(ctx, p, su, sv, x, ids, b.bits_x2);
    assert(out && ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    for (auto & pair : copies) { ggml_backend_tensor_set(pair.second, pair.first->data, 0, ggml_nbytes(pair.first)); }
    const int assignments = out->ne[1] * out->ne[2];
    const int k = su->ne[0], n = sv->ne[0];
    void * xh;
    float * yh;
    CUDA_CHECK(cudaMalloc(&xh, size_t(assignments) * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &yh, size_t(assignments) * n * sizeof(float)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const ggml_cuda_exl3_args a = {(const uint32_t *) p->data, (const half *) su->data, (const half *) sv->data,
        (const float *) x->data, ids ? (const int32_t *) ids->data : nullptr, (float *) out->data, xh, yh,
        k, n, int(p->ne[2]), assignments, ids ? int(ids->ne[0]) : 1, int(x->ne[1]), b.bits_x2};
    std::printf("{\"k\":%d,\"n\":%d,\"assignments\":%d,\"timing_us\":{", k, n, assignments);
    for (auto mode : {GGML_EXL3_F32, GGML_EXL3_F16_DOT, GGML_EXL3_F32_FRAGMENT, GGML_EXL3_F32_ROWS}) {
        const char * name = mode == GGML_EXL3_F32 ? "f32" : mode == GGML_EXL3_F16_DOT ? "dot" :
            mode == GGML_EXL3_F32_FRAGMENT ? "fragment" : "rows";
        ggml_cuda_exl3_launch(a, mode, GGML_EXL3_ALL, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        save_output(std::string(prefix) + "." + name + ".bin", out);
        double times[4];
        for (int s = 0; s < 4; ++s) { times[s] = time_stage(a, mode, (ggml_cuda_exl3_stage) s, stream); }
        std::printf("%s\"%s\":{\"input\":%.6f,\"matrix\":%.6f,\"output\":%.6f,\"total\":%.6f}",
            mode == GGML_EXL3_F32 ? "" : ",", name, times[0], times[1], times[2], times[3]);
    }
    // Replay the real GGML graph with changed inputs and routing, then restore the fixture.
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    save_output(std::string(prefix) + ".graph.bin", out);
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<float> changed(ggml_nelements(x), 0.25f);
        ggml_backend_tensor_set(x, pass == 3 ? copies[3].first->data : changed.data(), 0, ggml_nbytes(x));
        if (ids) {
            const int32_t id = pass == 1 ? -1 : pass == 2 ? int(p->ne[2]) : int(p->ne[2] - 1);
            std::vector<int32_t> selected(ggml_nelements(ids), id);
            ggml_backend_tensor_set(ids, pass == 3 ? copies[4].first->data : selected.data(), 0, ggml_nbytes(ids));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        save_output(std::string(prefix) + ".replay-" + std::to_string(pass) + ".bin", out);
    }
    std::puts("}}");
    CUDA_CHECK(cudaStreamDestroy(stream)); CUDA_CHECK(cudaFree(xh)); CUDA_CHECK(cudaFree(yh));
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
    gguf_free(meta); gguf_free(data); ggml_free(weights); ggml_free(inputs);
}

// Grouped pairs against separate graphs; the flag is set here because without it both sides run separately.
static void split_bank_projection(bool slot_order = false, bool readthrough = false) {
    auto * backend = ggml_backend_cuda_init(0);
    assert(backend);
    bool exact = true;
    for (int k : slot_order ? std::vector<int>{640, 2560} : std::vector<int>{128}) {
        for (int rate : {7, 8, 10, 12, 14, 16}) {
            for (int rows : readthrough ? std::vector<int>{1, 2, 4, 5, 8} : slot_order ? std::vector<int>{1, 2, 3, 4, 5, 6, 8, 16, 32} : std::vector<int>{1, 2, 3, 4, 5, 8, 16, 32}) {
                const int experts = slot_order ? 12 : 5, used = slot_order ? 10 : 4, base_count = slot_order ? 5 : 2;
                auto * ctx = ggml_init({4*1024*1024, nullptr, true});
                auto make_bank = [&](int count) {
                    ggml_exl3_bundle b{};
                    b.packed = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, k/16*(256/16)*ggml_exl3_tile_size(rate)/2, 1, count);
                    b.suh = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, 1, count);
                    b.svh = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, 1, count);
                    return b;
                };
                auto full = make_bank(experts), rebased = make_bank(experts), base = make_bank(base_count), extra = make_bank(experts - base_count);
                auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, used, rows);
                auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, rows);
                auto * ordinary = ggml_mul_mat_exl3(ctx, full.packed, full.suh, full.svh, x, ids, rate);
                auto * mapped_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, rows);
                auto * permuted = ggml_mul_mat_exl3(ctx, rebased.packed, rebased.suh, rebased.svh, x, mapped_ids, rate);
                auto * split = ggml_mul_mat_exl3(ctx, base.packed, base.suh, base.svh, x, mapped_ids, rate);
                // the base and extension banks behind one slot table, as a MoE cache with a borrowed extension
                auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 3, experts);
                assert(ggml_exl3_set_slots(split, table));
                for (auto * op : {ordinary, permuted, split}) { assert(ggml_exl3_set_cache_order(op)); }
                auto fill_bank = readthrough ? make_bank(experts) : ggml_exl3_bundle{};
                ggml_tensor * destinations = nullptr;
                if (readthrough) {
                    auto * root = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 9, experts);
                    destinations = ggml_view_2d(ctx, root, 3, experts, root->nb[1], 3*sizeof(int64_t));
                    assert(ggml_exl3_set_readthrough(split, destinations));
                }
                auto * gfull = ggml_new_graph(ctx), * gsplit = ggml_new_graph(ctx), * gmapped = ggml_new_graph(ctx);
                ggml_build_forward_expand(gfull, ordinary); ggml_build_forward_expand(gmapped, permuted); ggml_build_forward_expand(gsplit, split);
                auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                assert(buffer && ggml_backend_dev_supports_op(ggml_backend_get_device(backend), split));
                {
                    std::vector<int64_t> addresses(3*experts);
                    for (int s = 0; s < experts; ++s) {
                        const auto & b = s < base_count ? base : extra;
                        const int local = s < base_count ? s : s - base_count;
                        const ggml_tensor * parts[3] = {b.packed, b.suh, b.svh};
                        for (int c = 0; c < 3; ++c) { addresses[3*s + c] = (int64_t) (intptr_t) ((const char *) parts[c]->data + size_t(local)*parts[c]->nb[2]); }
                    }
                    ggml_backend_tensor_set(table, addresses.data(), 0, ggml_nbytes(table));
                }
                for (auto banks : {std::array<ggml_tensor *, 4>{full.packed, base.packed, extra.packed, rebased.packed},
                                   std::array<ggml_tensor *, 4>{full.suh, base.suh, extra.suh, rebased.suh},
                                   std::array<ggml_tensor *, 4>{full.svh, base.svh, extra.svh, rebased.svh}}) {
                    std::vector<uint8_t> raw(ggml_nbytes(banks[0]));
                    if (banks[0]->type == GGML_TYPE_I16) {
                        for (size_t i = 0; i < raw.size(); ++i) { raw[i] = uint8_t(i*23+i/317); }
                    } else {
                        for (size_t i = 0; i < raw.size()/2; ++i) {
                            const auto v = ggml_fp32_to_fp16(float(int(i%11)-5)/8);
                            std::memcpy(raw.data()+i*2, &v, 2);
                        }
                    }
                    ggml_backend_tensor_set(banks[0], raw.data(), 0, raw.size());
                    std::vector<uint8_t> reordered(raw.size());
                    for (int expert = 0; expert < experts; ++expert) {
                        const int slot = slot_order ? experts - 1 - expert : expert;
                        std::memcpy(reordered.data() + slot*banks[0]->nb[2], raw.data() + expert*banks[0]->nb[2], banks[0]->nb[2]);
                    }
                    ggml_backend_tensor_set(banks[3], reordered.data(), 0, reordered.size());
                    ggml_backend_tensor_set(banks[1], reordered.data(), 0, ggml_nbytes(banks[1]));
                    ggml_backend_tensor_set(banks[2], reordered.data()+ggml_nbytes(banks[1]), 0, ggml_nbytes(banks[2]));
                }
                if (readthrough) {
                    std::vector<int64_t> addresses(9*experts);
                    const ggml_tensor * parts[] = {fill_bank.packed, fill_bank.suh, fill_bank.svh};
                    for (int e = 0; e < experts; e += 2) {
                        for (int ip = 0; ip < 3; ++ip) { addresses[9*e+3+ip] = (int64_t) (intptr_t) ((char *) parts[ip]->data + e*parts[ip]->nb[2]); }
                    }
                    ggml_backend_tensor_set(destinations->view_src, addresses.data(), 0, addresses.size()*sizeof(int64_t));
                }
                std::vector<float> input(ggml_nelements(x)), expected(ggml_nelements(ordinary)), actual(expected.size());
                std::vector<int32_t> selected(ggml_nelements(ids)), mapped(selected.size());
                for (int pass = 0; pass < 8; ++pass) {
                    for (size_t i = 0; i < input.size(); ++i) { input[i] = float(int((i+pass)%19)-9)/16; }
                    for (size_t i = 0; i < selected.size(); ++i) { selected[i] = pass == 1 ? 0 : pass == 2 ? experts - 1 : int((i*7+pass)%experts); }
                    if (pass == 4) { selected[0] = -1; }
                    if (pass == 5) { selected[0] = experts; }
                    if (pass == 6) { std::fill(selected.begin(), selected.end(), -1); }
                    if (pass == 7) { std::fill(selected.begin(), selected.end(), experts); }
                    for (size_t i = 0; i < selected.size(); ++i) { mapped[i] = slot_order && selected[i] >= 0 && selected[i] < experts ? experts - 1 - selected[i] : selected[i]; }
                    ggml_backend_tensor_set(mapped_ids, mapped.data(), 0, ggml_nbytes(mapped_ids));
                    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
                    ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
                    assert(ggml_backend_graph_compute(backend, gfull) == GGML_STATUS_SUCCESS);
                    assert(ggml_backend_graph_compute(backend, gmapped) == GGML_STATUS_SUCCESS);
                    if (readthrough) {
                        for (auto * part : {fill_bank.packed, fill_bank.suh, fill_bank.svh}) {
                            std::vector<uint8_t> empty(ggml_nbytes(part), 0xa5);
                            ggml_backend_tensor_set(part, empty.data(), 0, empty.size());
                        }
                    }
                    assert(ggml_backend_graph_compute(backend, gsplit) == GGML_STATUS_SUCCESS);
                    if (readthrough) {
                        const ggml_tensor * sources[] = {rebased.packed, rebased.suh, rebased.svh};
                        const ggml_tensor * targets[] = {fill_bank.packed, fill_bank.suh, fill_bank.svh};
                        for (int ip = 0; ip < 3; ++ip) {
                            std::vector<uint8_t> source(ggml_nbytes(sources[ip])), target(ggml_nbytes(targets[ip]));
                            ggml_backend_tensor_get(sources[ip], source.data(), 0, source.size());
                            ggml_backend_tensor_get(targets[ip], target.data(), 0, target.size());
                            const size_t stride = targets[ip]->nb[2];
                            for (int e = 0; e < experts; ++e) {
                                const bool filled = e%2 == 0 && std::find(mapped.begin(), mapped.end(), e) != mapped.end();
                                for (size_t j = 0; j < stride; ++j) { assert(target[e*stride+j] == (filled ? source[e*stride+j] : 0xa5)); }
                            }
                        }
                    }
                    ggml_backend_tensor_get(ordinary, expected.data(), 0, ggml_nbytes(ordinary));
                    ggml_backend_tensor_get(split, actual.data(), 0, ggml_nbytes(split));
                    std::vector<float> relocated(actual.size());
                    ggml_backend_tensor_get(permuted, relocated.data(), 0, ggml_nbytes(permuted));
                    assert(std::memcmp(relocated.data(), actual.data(), ggml_nbytes(split)) == 0);
                    size_t changed = 0;
                    float max_delta = 0;
                    for (size_t i = 0; i < expected.size(); ++i) {
                        changed += std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0;
                        max_delta = std::max(max_delta, std::abs(expected[i] - actual[i]));
                    }
                    if (changed) {
                        std::printf("slot order: k=%d rate=%d rows=%d pass=%d changed=%zu/%zu max_delta=%g\n", k, rate, rows, pass, changed, expected.size(), max_delta);
                        exact = false;
                    }
                }
                ggml_backend_buffer_free(buffer); ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
    std::fflush(stdout);
    assert(exact);
    std::puts("split EXL3 banks: exact GEMV/GEMM, changing captured routes and invalid-ID bounds");
}

static void grouped_projections() {
    setenv("GGML_CUDA_EXL3_GROUP_PAIR", "1", 1);
    setenv("GGML_CUDA_EXL3_UNEQUAL_PAIR", "1", 1);
    auto * backend = ggml_backend_cuda_init(0);
    assert(backend);
    for (int rate : {7, 8, 10, 12, 14}) {
        for (int rows : {1, 2, 3, 4, 5, 6}) {
            for (int control = 0; control < 5; ++control) {
                auto * ctx = ggml_init({4*1024*1024, nullptr, true});
                auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, rows);
                auto * other = control == 1 ? ggml_dup_tensor(ctx, input) : input;
                std::array<ggml_tensor *, 2> outputs;
                std::vector<ggml_tensor *> parts;
                for (int bank = 0; bank < 2; ++bank) {
                    const int bits = control == 2 && bank ? (rate == 7 ? 8 : 7) : rate;
                    const int n = bank && control == 3 ? 128 : bank && control == 4 ? 512 : 256;
                    auto * p = ggml_new_tensor_1d(ctx, GGML_TYPE_I16, 16*(n/16)*ggml_exl3_tile_size(bits)/2);
                    auto * su = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256);
                    auto * sv = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n);
                    parts.insert(parts.end(), {p, su, sv});
                    auto * x = ggml_reshape_2d(ctx, bank ? other : input, 256, rows);
                    outputs[bank] = ggml_mul_mat_exl3(ctx, p, su, sv, x, nullptr, bits);
                }
                auto * combined = ggml_new_graph(ctx);
                std::array<ggml_cgraph *, 2> separate;
                for (int bank = 0; bank < 2; ++bank) {
                    separate[bank] = ggml_new_graph(ctx);
                    ggml_build_forward_expand(separate[bank], outputs[bank]);
                    ggml_build_forward_expand(combined, outputs[bank]);
                }
                auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                assert(buffer);
                for (size_t i = 0; i < parts.size(); ++i) {
                    auto * t = parts[i];
                    std::vector<uint8_t> bytes(ggml_nbytes(t));
                    if (t->type == GGML_TYPE_I16) {
                        for (size_t j = 0; j < bytes.size(); ++j) { bytes[j] = uint8_t(j*23 + j/317 + i); }
                    } else {
                        for (size_t j = 0; j < bytes.size()/2; ++j) {
                            const auto v = ggml_fp32_to_fp16(float(int((j + i)%11) - 5)/8);
                            std::memcpy(bytes.data() + j*2, &v, 2);
                        }
                    }
                    ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
                }
                for (int pass = 0; pass < 3; ++pass) {
                    std::vector<float> x(256*rows), expected(ggml_nelements(outputs[0]) + ggml_nelements(outputs[1])), actual(expected.size());
                    for (size_t j = 0; j < x.size(); ++j) { x[j] = pass == 1 ? -0.0f : std::ldexp(float(int(j%19) - 9), int((j + pass)%8) - 10); }
                    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
                    if (other != input) {
                        for (auto & v : x) { v = -v; }
                        ggml_backend_tensor_set(other, x.data(), 0, ggml_nbytes(other));
                    }
                    for (int bank = 0; bank < 2; ++bank) {
                        assert(ggml_backend_graph_compute(backend, separate[bank]) == GGML_STATUS_SUCCESS);
                        ggml_backend_tensor_get(outputs[bank], expected.data() + (bank ? ggml_nelements(outputs[0]) : 0), 0, ggml_nbytes(outputs[bank]));
                    }
                    assert(ggml_backend_graph_compute(backend, combined) == GGML_STATUS_SUCCESS);
                    for (int bank = 0; bank < 2; ++bank) { ggml_backend_tensor_get(outputs[bank], actual.data() + (bank ? ggml_nelements(outputs[0]) : 0), 0, ggml_nbytes(outputs[bank])); }
                    for (float v : actual) { assert(std::isfinite(v)); }
                    assert(std::memcmp(actual.data(), expected.data(), actual.size()*sizeof(float)) == 0);
                }
                ggml_backend_buffer_free(buffer);
                ggml_free(ctx);
            }
        }
    }
    ggml_backend_free(backend);
    std::puts("grouped projections: exact equal/unequal outputs, distinct input/rate and wide-row fallbacks");
}

int main(int argc, char ** argv) {
    CUDA_CHECK(cudaSetDevice(0));
    hipDeviceProp_t prop;
    CUDA_CHECK(hipGetDeviceProperties(&prop, 0));
    assert(std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
    int wall_clock_khz = 0;
    CUDA_CHECK(hipDeviceGetAttribute(&wall_clock_khz, hipDeviceAttributeWallClockRate, 0));
    std::printf("gpu_wall_clock_khz=%d\n", wall_clock_khz);
    if (argc == 2 && std::strcmp(argv[1], "--resolver") == 0) {
        ggml_backend_load_all();
        auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        assert(backend);
        test_moe_resolve(backend);
        ggml_backend_free(backend);
    }
    else if (argc == 2 && std::strcmp(argv[1], "--grouped") == 0) { grouped_projections(); }
    else if (argc == 2 && std::strcmp(argv[1], "--split-banks") == 0) { split_bank_projection(); }
    else if (argc == 2 && std::strcmp(argv[1], "--readthrough") == 0) { split_bank_projection(true, true); }
    else if (argc == 2 && std::strcmp(argv[1], "--slot-order") == 0) { split_bank_projection(true); }
    else if (argc == 3 && std::strcmp(argv[1], "--codec") == 0) { codec(argv[2]); }
    else if (argc == 5) { projection(argv[2], argv[3], argv[4]); }
    else { std::fprintf(stderr, "usage: %s --resolver | --grouped | --split-banks | --readthrough | --slot-order | --codec FIXTURE | --bundle BANK INPUT OUTPUT_PREFIX\n", argv[0]); return 1; }
    return 0;
}
