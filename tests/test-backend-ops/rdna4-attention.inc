// RDNA4 and EXL3 test cases of the attention group, included by attention.cpp after the test structs they use

// flash attention over cell lists (ggml_flash_attn_ext_set_cells) instead of a mask
struct test_flash_attn_ext_cells : public test_flash_attn_ext {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_ATTENTION; }

    const int64_t n_list;
    const bool correlated; // rows in groups of 16 share a base list and redraw a quarter of it (prefill lists of a model)

    test_flash_attn_ext_cells(int64_t hsk, int64_t hsv, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb,
            ggml_type type_K, ggml_type type_V, int64_t n_list, bool correlated = false)
        : test_flash_attn_ext(hsk, hsv, nh, nr23, kv, nb, false, false, 0.0f, 0.0f, GGML_PREC_F32, type_K, type_V,
                              {0, 1, 2, 3}, true, false, n_list), n_list(n_list), correlated(correlated) {}

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",cells=1" + (correlated ? ",correlated=1" : "");
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * out = test_flash_attn_ext::build_graph(ctx);
        ggml_tensor * cells = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_list, nb, 1, nr23[1]);
        ggml_set_name(cells, "cells");
        ggml_flash_attn_ext_set_cells(out, cells);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext::initialize_tensors(ctx);
        ggml_tensor * t = ggml_get_tensor(ctx, "cells");
        // ascending distinct cells, at least one per row, then -1
        std::mt19937 gen(0x5A18);
        std::vector<int32_t> order(kv);
        std::vector<int32_t> data(ggml_nelements(t), -1);
        std::vector<int32_t> base(kv);
        for (int64_t row = 0; row < ggml_nrows(t); ++row) {
            const int64_t count = std::max<int64_t>(1, std::min(kv, n_list) - row % 17);
            if (!correlated || row % 16 == 0) {
                for (int64_t i = 0; i < kv; ++i) {
                    base[i] = i;
                }
                std::shuffle(base.begin(), base.end(), gen);
            }
            order = base;
            if (correlated) {
                // swap a quarter of the first count cells for cells past them
                for (int64_t i = 0; i < count && count < kv; i += 4) {
                    std::swap(order[i], order[count + gen() % (kv - count)]);
                }
            }
            std::sort(order.begin(), order.begin() + count);
            std::copy(order.begin(), order.begin() + count, data.begin() + row*n_list);
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(int32_t));
    }
};

struct test_flash_attn_ext_cells_equal : public test_flash_attn_ext_cells {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_ATTENTION; }

    const bool empty;

    test_flash_attn_ext_cells_equal(int64_t kv, int64_t n_list, ggml_type type, bool empty = false)
        : test_flash_attn_ext_cells(256, 256, 2, {12, 1}, kv, 1, type, type, n_list), empty(empty) {}

    std::string op_desc(ggml_tensor *) override { return "FLASH_ATTN_EXT"; }
    std::string vars() override { return test_flash_attn_ext_cells::vars() + ",mask_cells_equal=1,empty=" + std::to_string(empty); }
    bool run_whole_graph() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * lists = test_flash_attn_ext_cells::build_graph(ctx);
        auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, nb, 1, nr23[1]);
        ggml_set_name(mask, "mask_cells");
        auto * full = ggml_flash_attn_ext(ctx, lists->src[0], lists->src[1], lists->src[2], mask,
                                        1.0f/sqrtf(hsk), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(full, n_list);
        ggml_prec_set_acc(full, GGML_PREC_F32);
        return ggml_concat(ctx, full, lists, 3);
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_flash_attn_ext_cells::initialize_tensors(ctx);
        auto * cells = ggml_get_tensor(ctx, "cells");
        std::vector<int32_t> ids(ggml_nelements(cells));
        ggml_backend_tensor_get(cells, ids.data(), 0, ids.size()*sizeof(int32_t));
        if (empty) {
            std::fill(ids.begin(), ids.end(), -1);
            ggml_backend_tensor_set(cells, ids.data(), 0, ids.size()*sizeof(int32_t));
        }
        auto * mask = ggml_get_tensor(ctx, "mask_cells");
        std::vector<ggml_fp16_t> data(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
        for (int64_t r = 0; r < ggml_nrows(cells); ++r) {
            for (int64_t j = 0; j < n_list && ids[r*n_list + j] >= 0; ++j) {
                data[r*kv + ids[r*n_list + j]] = ggml_fp32_to_fp16(0.0f);
            }
        }
        ggml_backend_tensor_set(mask, data.data(), 0, data.size()*sizeof(ggml_fp16_t));
    }

    double err(const float * a, const float * b, size_t n) override {
        if (memcmp(a, a + n/2, n/2*sizeof(float)) || memcmp(b, b + n/2, n/2*sizeof(float))) {
            return INFINITY;
        }
        return test_flash_attn_ext::err(a, b, n);
    }
};

// ggml_top_k_cells: the cells ggml_top_k_mask keeps with a finite mask value, as ascending lists
struct test_top_k_cells : public test_top_k_mask {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_ATTENTION; }

    test_top_k_cells(ggml_type type, int64_t n_kv, int64_t n_blk, int64_t n_pick, int64_t n_top, int64_t n_extra, bool score,
            int64_t nb, int64_t nh, int64_t ns, bool real)
        : test_top_k_mask(type, n_kv, n_blk, n_pick, n_top, n_extra, score, nb, nh, ns, real) {}

    std::string op_desc(ggml_tensor *) override { return "TOP_K_MASK"; }
    std::string vars() override { return test_top_k_mask::vars() + ",cells=1"; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * full = test_top_k_mask::build_graph(ctx);
        ggml_tensor * out = ggml_top_k_cells(ctx, full->src[0], full->src[1], full->src[2], full->src[3], full->src[4]);
        ggml_set_name(out, "cells");
        return out;
    }
};

static void add_eval_cases_rdna4_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        // as cell lists: picks as cells, broadcast rows, and more cells than one chunk (2^18)
        test_cases.emplace_back(new test_top_k_cells(type,    256, 4,     64,  16, 3, true,  32, 1, 1, false));
        test_cases.emplace_back(new test_top_k_cells(type,   1001, 4,     70,  16, 3, true,   7, 1, 1, false));
        test_cases.emplace_back(new test_top_k_cells(type,   4096, 4,   1024, 512, 3, true,  64, 1, 2, true));
        test_cases.emplace_back(new test_top_k_cells(type,   1001, 0,      0,  64, 0, false,  7, 1, 3, false));
        test_cases.emplace_back(new test_top_k_cells(type,    512, 16,    32,   4, 0, true,   6, 4, 1, false));
        test_cases.emplace_back(new test_top_k_cells(type, 300000, 4,  75000, 512, 3, true,   3, 1, 1, false));
        test_cases.emplace_back(new test_top_k_cells(type, 300000, 4,  75000, 512, 3, true,   3, 1, 1, true));
        for (int64_t n_kv : {16384, 16385, 32768, 32769, 131072, 131073}) {
            test_cases.emplace_back(new test_top_k_cells(type, n_kv, 4, n_kv/4, 512, 3, true, 5, 1, 1, true));
        }
    }

    // cell lists instead of a mask: decode, the dense fallback below the prefill threshold, sparse prefill, short K/V
    for (int nb : { 1, 5, 67 }) {
        test_cases.emplace_back(new test_flash_attn_ext_cells(256, 256, 2, {12, 1}, 32768, nb, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2051));
    }

    test_cases.emplace_back(new test_flash_attn_ext_cells(256, 256, 2, {12, 1}, 4096,  64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2051));

    test_cases.emplace_back(new test_flash_attn_ext_cells(256, 256, 2, {12, 1}, 1024,   4, GGML_TYPE_F16,  GGML_TYPE_F16,  2051));

    test_cases.emplace_back(new test_flash_attn_ext_cells(256, 256, 2, {12, 2}, 32768, 64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2051));

    for (int64_t kv : {256, 512, 1024, 2048}) {
        test_cases.emplace_back(new test_flash_attn_ext_cells_equal(kv, kv + 3, GGML_TYPE_Q8_0));
        test_cases.emplace_back(new test_flash_attn_ext_cells_equal(kv, 2051, GGML_TYPE_F16));
    }

    test_cases.emplace_back(new test_flash_attn_ext_cells_equal(1024, 2051, GGML_TYPE_Q8_0, true));
}

static void add_perf_cases_rdna4_attention(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // prefill: sparse attention over cell lists (Flash-Next: 24 heads, 2 KV heads, ~2050 cells a row) at 16k
    test_cases.emplace_back(new test_flash_attn_ext_cells(256, 256, 2, {12, 1}, 16384, 4096, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2051, true));
}
