#pragma once

#include "ggml-exl3.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-moe-resolve.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>

static void test_moe_resolve_width(ggml_backend_t backend, int rows) {
    auto * ctx = ggml_init({2*1024*1024, nullptr, true});
    assert(ctx);
    auto * sources = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 9, 512);
    auto * ready = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 10, 81);
    auto * history = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 3, 512);
    auto * records = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_MOE_RESOLVE_RECORDS);
    auto * dest = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 9, 512);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, rows);
    auto * op = ggml_moe_resolve(ctx, ids, sources, ready, history, records, dest);
    assert(op && ggml_backend_supports_op(backend, op));
    auto * graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(graph, op);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    std::vector<int64_t> src(9*512), tickets(10*81), hist(3*512), expected(9*512), actual(expected.size());
    std::vector<int32_t> selected(10*rows), result(GGML_MOE_RESOLVE_RECORDS);
    for (size_t i = 0; i < src.size(); ++i) { src[i] = 1000000 + i*8; }
    ggml_backend_tensor_set(sources, src.data(), 0, ggml_nbytes(sources));
    for (int trial = 0; trial < 76; ++trial) {
        const int counts[] = {0, 1, 5, 16, 64, 80};
        const int count = counts[trial%6];
        const int recent = trial%2 ? 8 : 0;
        tickets[0] = count; tickets[1] = recent; tickets[2] = 1234567890123; tickets[3] = trial;
        for (int i = 0; i < 80; ++i) {
            if (i < (int) selected.size()) { selected[i] = trial%3 ? (i*37 + trial*3)%512 : i%7; }
            for (int j = 0; j < 10; ++j) { tickets[10*(i+1)+j] = 2000000 + i*128 + j*8; }
        }
        std::vector<int> frequency(512);
        std::vector<float> heat(512);
        for (int e = 0; e < 512; ++e) {
            float prior = trial%3 ? float((e*13 + trial)%73)*0.03125f : 0.0f;
            if (trial >= 52) {
                prior = trial%4 == 0 ? 16777216.0f : trial%4 == 1 ? std::nextafter(1.0f, 2.0f) : trial%4 == 2 ? -32.0f : 0.0f;
            }
            uint32_t bits; std::memcpy(&bits, &prior, 4);
            hist[3*e] = bits; hist[3*e+1] = trial >= 52 ? 8 : (e+trial)%13; hist[3*e+2] = e%11 == 0;
            volatile float decayed = prior*0.90f;
            heat[e] = decayed;
        }
        const bool invalid = trial >= 44 && trial < 52;
        if (trial >= 44 && trial < 48) { selected[selected.size()/2] = trial%2 ? -1 : 512; }
        if (trial == 48) { tickets[0] = -1; }
        if (trial == 49) { tickets[0] = 81; }
        if (trial == 50 || trial == 51) { tickets[1] = 7; }
        for (int e : selected) {
            if (e >= 0 && e < 512) { ++frequency[e]; heat[e] += 1.0f; }
        }
        std::vector<int> candidates;
        for (int e = 0; e < 512; ++e) {
            if (frequency[e] && !hist[3*e+2] && (!recent || hist[3*e+1] <= recent)) { candidates.push_back(e); }
        }
        std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
            if (frequency[a] != frequency[b]) { return frequency[a] > frequency[b]; }
            if (heat[a] != heat[b]) { return heat[a] > heat[b]; }
            if (hist[3*a+1] != hist[3*b+1]) { return hist[3*a+1] < hist[3*b+1]; }
            return a < b;
        });
        std::fill(expected.begin(), expected.end(), 0);
        if (!invalid) {
            for (int i = 0; i < count && i < (int) candidates.size(); ++i) {
                std::copy_n(tickets.data() + 10*(i+1), 9, expected.data() + 9*candidates[i]);
            }
        }
        ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(ready, tickets.data(), 0, ggml_nbytes(ready));
        ggml_backend_tensor_set(history, hist.data(), 0, ggml_nbytes(history));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(dest, actual.data(), 0, ggml_nbytes(dest));
        ggml_backend_tensor_get(records, result.data(), 0, ggml_nbytes(records));
        assert(actual == expected && std::equal(selected.begin(), selected.end(), result.begin()));
        assert(result[160] == int(invalid));
        assert(std::memcmp(result.data() + 161, tickets.data() + 2, 16) == 0);
        if (!invalid) {
            for (int i = 0; i < count; ++i) { assert(result[80+i] == (i < (int) candidates.size() ? candidates[i] : -1)); }
        }
        std::vector<int64_t> untouched(src.size());
        ggml_backend_tensor_get(sources, untouched.data(), 0, ggml_nbytes(sources));
        assert(untouched == src);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::puts("current-route resolver: independent ranking, recent gate, duplicates, graph reuse and invalid IDs passed");
}

static void test_moe_resolve(ggml_backend_t backend) {
    for (int rows : {1,2,4,5,8}) { test_moe_resolve_width(backend, rows); }
}
