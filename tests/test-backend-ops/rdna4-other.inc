// RDNA4 and EXL3 test cases of the other group, included by other.cpp after the test structs they use

// The down projection of a Flash-Next hyper-connection mix with its scale and SiLU, and the inject projection of the same
// input, in the node order graph_optimize gives them (MUL_MAT, MUL_MAT, SCALE, UNARY)
struct test_hc_down_inject : public test_case {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const ggml_type type_down;
    const int64_t n_inject;
    const int64_t n_tokens;

    std::vector<ggml_tensor *> checked;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "HC_DOWN_INJECT";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return checked; }

    double max_nmse_err() override { return 5e-4; }

    std::string vars() override {
        return VARS_TO_STR3(type_down, n_inject, n_tokens);
    }

    test_hc_down_inject(ggml_type type_down = GGML_TYPE_F16, int64_t n_inject = 4, int64_t n_tokens = 5)
        : type_down(type_down), n_inject(n_inject), n_tokens(n_tokens) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10240, n_tokens);
        ggml_set_name(x, "x");
        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_down, 10240, 320);
        ggml_set_name(w_down, "w_down");
        ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 10240, n_inject);
        ggml_set_name(w_inject, "w_inject");

        ggml_tensor * down = ggml_mul_mat(ctx, w_down, x);
        ggml_set_name(down, "down");
        ggml_tensor * inject = ggml_mul_mat(ctx, w_inject, x);
        ggml_set_name(inject, "inject");
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, down);
            ggml_build_forward_expand(gf, inject);
        }
        ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, down, 0.25f));
        ggml_set_name(lo, "lo");

        ggml_tensor * out = ggml_concat(ctx, lo, inject, 0);
        ggml_set_name(out, "out");

        checked = { lo, inject };
        return out;
    }
};

// A Flash-Next hyper-connection mix at prefill widths: [the combine hc_post ->] RMS_NORM -> MUL (xn), the down projection
// with its scale and SiLU, the up projection into the gated dsv4_hc_pre, and the inject projection. On RDNA4 the up
// projection runs with dsv4_hc_pre in its epilogue.
struct test_hc_mix : public test_case {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const ggml_type type_w;
    const int64_t n_tokens;
    const bool combine;

    std::vector<ggml_tensor *> checked;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "HC_MIX";
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return checked; }

    double max_nmse_err() override { return 5e-4; }

    std::string vars() override {
        return VARS_TO_STR3(type_w, n_tokens, combine);
    }

    test_hc_mix(ggml_type type_w, int64_t n_tokens, bool combine) : type_w(type_w), n_tokens(n_tokens), combine(combine) {}

    // seeded by name, so that runs (and builds) can be compared bit for bit
    static void init_seeded(ggml_tensor * t, float lo, float hi) {
        std::mt19937 rng(std::hash<std::string>{}(ggml_get_name(t)));
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<float> f(ggml_nelements(t));
        for (float & v : f) { v = dist(rng); }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
            return;
        }
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            if (ggml_is_view_op(t->op) || t->op != GGML_OP_NONE) { continue; }
            // projections small enough that the SiLU and the sigmoid gate are not saturated
            if (name == "w_down" || name == "w_inject") {
                init_seeded(t, -0.02f, 0.02f);
            } else if (name == "w_up") {
                init_seeded(t, -0.2f, 0.2f);
            } else if (name == "post") {
                init_seeded(t, 0.0f, 2.0f);
            } else {
                init_seeded(t, -1.0f, 1.0f);
            }
        }
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_embd = 2560, hc = 4;
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");
        ggml_tensor * sum = residual;
        if (combine) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
            ggml_set_name(x, "x");
            ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
            ggml_set_name(post, "post");
            sum = ggml_dsv4_hc_post(ctx, x, residual, post, nullptr);
            ggml_set_name(sum, "sum");
        }
        ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
        ggml_set_name(w_norm, "w_norm");
        ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, sum, 1e-6f), w_norm);
        xn = ggml_reshape_2d(ctx, xn, n_embd * hc, n_tokens);

        ggml_tensor * w_down = ggml_new_tensor_2d(ctx, type_w, n_embd * hc, 320);
        ggml_set_name(w_down, "w_down");
        ggml_tensor * lo = ggml_silu(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / hc));
        ggml_set_name(lo, "lo");
        ggml_tensor * w_up = ggml_new_tensor_2d(ctx, type_w, 320, n_embd * hc);
        ggml_set_name(w_up, "w_up");
        ggml_tensor * gate = ggml_mul_mat(ctx, w_up, lo);
        ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens), 1.0f / hc);
        ggml_set_name(mixed, "mixed");
        ggml_tensor * w_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_embd * hc, hc);
        ggml_set_name(w_inject, "w_inject");
        ggml_tensor * inject = ggml_scale(ctx, ggml_mul_mat(ctx, w_inject, xn), 1.0f / hc);
        ggml_set_name(inject, "inject");

        ggml_tensor * out = ggml_concat(ctx, mixed, inject, 0);
        ggml_set_name(out, "out");
        checked = { lo, mixed, inject };
        if (combine) {
            checked.push_back(sum);
        }
        return out;
    }
};

// ADD(other, MUL(x, SIGMOID(g))) with one g per row: the gate of a shared expert added to the routed output
struct test_sigmoid_mul_add : public test_case {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const int64_t ncols;
    const int64_t nrows;
    const bool swap; // the gated product is the first ADD operand

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "SIGMOID_MUL_ADD";
    }

    bool run_whole_graph() override { return true; }

    std::string vars() override {
        return VARS_TO_STR3(ncols, nrows, swap);
    }

    test_sigmoid_mul_add(int64_t ncols, int64_t nrows, bool swap = false)
        : ncols(ncols), nrows(nrows), swap(swap) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
        ggml_set_name(x, "x");
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nrows);
        ggml_set_name(g, "g");
        ggml_tensor * other = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
        ggml_set_name(other, "other");
        ggml_tensor * gated = ggml_mul(ctx, x, ggml_sigmoid(ctx, g));
        ggml_tensor * out = swap ? ggml_add(ctx, gated, other) : ggml_add(ctx, other, gated);
        ggml_set_name(out, "out");
        return out;
    }
};

// DSV4_HC_POST (identity or full comb) -> RMS_NORM -> MUL by the [n_embd, hc] weight, the combine of one block and the
// grouped norm of the next mix (qwen4exp); RDNA4 prefill batches fuse it. gate: 0 none, 1 sigmoid -> scale (the
// qwen4exp graph), 2 scale -> sigmoid -> scale
struct test_dsv4_hc_post_norm : public test_dsv4_hc {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const int64_t n_embd;
    const int64_t n_tokens;
    const int     gate;
    const bool    expose_norm;
    const bool    identity;
    std::vector<ggml_tensor *> checked;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "DSV4_HC_POST_NORM";
    }

    std::string vars() override {
        return VARS_TO_STR5(n_embd, n_tokens, gate, expose_norm, identity);
    }

    bool run_whole_graph() override { return true; }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return checked; }

    test_dsv4_hc_post_norm(int64_t n_embd, int64_t n_tokens, int gate, bool expose_norm = false, bool identity = true)
        : n_embd(n_embd), n_tokens(n_tokens), gate(gate), expose_norm(expose_norm), identity(identity) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_name(x, "x");
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_name(residual, "residual");
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_set_name(post, "post");
        if (gate == 1) {
            post = ggml_scale(ctx, ggml_sigmoid(ctx, post), 2.0f);
        } else if (gate == 2) {
            post = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, post, 1.0f / hc)), 2.0f);
        }
        ggml_tensor * comb = identity ? nullptr : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);
        if (comb) {
            ggml_set_name(comb, "comb");
        }
        ggml_tensor * sum = ggml_dsv4_hc_post(ctx, x, residual, post, comb);
        ggml_set_name(sum, "sum");
        ggml_tensor * norm = ggml_rms_norm(ctx, sum, 1e-6f);
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
        ggml_set_name(weight, "weight");
        ggml_tensor * out = ggml_mul(ctx, norm, weight);
        ggml_set_name(out, "out");
        checked = { sum, out };
        if (expose_norm) {
            ggml_set_output(norm);
            checked.push_back(norm);
        }
        return out;
    }
};

extern "C" bool ggml_exl3_set_swiglu(ggml_tensor * op, ggml_tensor * gate, ggml_tensor * up);
extern "C" ggml_tensor * ggml_mul_mat_exl3_pair(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);

struct test_mul_mat_exl3 : public test_case {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const int bits_x2;
    const int rows;
    const bool routed;
    const int n;
    const int k;
    const int experts; // routed only
    const int used;
    const int slots;   // input rows per token: 1 (gate/up) or used (down)
    const int swiglu;  // the input is a SwiGLU: 1 of separate gate and up, 2 of the halves of one tensor (reshaped);
                       // 3: a sigmoid gate x * sigmoid(g) (reshaped); 4: a split SwiGLU the projection reads itself
                       // (ggml_exl3_set_swiglu, routed above 8 rows)

    test_mul_mat_exl3(int bits_x2, int rows, bool routed, int n = 256, int k = 128, int experts = 2, int used = 4, int slots = 1,
                      int swiglu = 0)
        : bits_x2(bits_x2), rows(rows), routed(routed), n(n), k(k), experts(routed ? experts : 1), used(used), slots(slots),
          swiglu(swiglu) {}

    std::string vars() override {
        return VARS_TO_STR8(bits_x2, rows, routed, n, k, experts, used, slots) + (swiglu ? ",swiglu=" + std::to_string(swiglu) : "");
    }

    uint64_t op_flops(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return 2ull * k * n * rows * (routed ? used : 1);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int count = experts;
        auto * p = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, (int64_t) (k / 16) * (n / 16) * 8 * bits_x2, 1, count);
        auto * su = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, count);
        auto * sv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, count);
        const int64_t xk = swiglu == 2 ? 2 * k : k;
        auto * x = routed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, xk, slots, rows) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, xk, rows);
        ggml_tensor * gate = x, * up = nullptr;
        if (swiglu == 1 || swiglu == 4) {
            up = routed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, slots, rows) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            x = ggml_swiglu_split(ctx, x, up);
        } else if (swiglu == 2) {
            x = ggml_swiglu(ctx, x);
            x = routed ? ggml_reshape_3d(ctx, x, k, slots, rows) : ggml_reshape_2d(ctx, x, k, rows);
        } else if (swiglu == 3) {
            auto * g = routed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, slots, rows) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            x = ggml_mul(ctx, x, ggml_sigmoid(ctx, g));
            x = routed ? ggml_reshape_3d(ctx, x, k, slots, rows) : ggml_reshape_2d(ctx, x, k, rows);
        }
        auto * ids = routed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, rows) : nullptr;
        if (ids) { ggml_set_name(ids, "exl3_test_ids"); }
        auto * out = ggml_mul_mat_exl3(ctx, p, su, sv, x, ids, bits_x2);
        if (swiglu == 4) {
            GGML_ASSERT(ggml_exl3_set_swiglu(out, gate, up));
        }

        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        test_case::initialize_tensors(ctx);
        auto * ids = ggml_get_tensor(ctx, "exl3_test_ids");
        if (ids) {
            std::vector<int32_t> data(ggml_nelements(ids));
            if (experts == 2) {
                for (size_t i = 0; i < data.size(); ++i) { data[i] = i % 2; }
            } else {
                // distinct experts per token; expert 0 takes most tokens, so its rows span several GEMM tiles
                std::mt19937 rng(1234);
                std::vector<int32_t> order(experts);
                for (int t = 0; t < rows; ++t) {
                    std::iota(order.begin(), order.end(), 0);
                    std::shuffle(order.begin(), order.end(), rng);
                    if (rng() % 4 != 0) { std::swap(order[0], *std::find(order.begin(), order.end(), 0)); }
                    std::copy(order.begin(), order.begin() + used, data.begin() + size_t(t) * used);
                }
            }
            ggml_backend_tensor_set(ids, data.data(), 0, ggml_nbytes(ids));
        }
    }
};

// two adjacent dense projections of one input (a GDN layer's qkv and z), concatenated: above 8 rows the ROCm backend
// rotates the input once for both (ggml_cuda_op_exl3_dense_pair)
struct test_mul_mat_exl3_dense_pair : public test_case {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    const int bits_x2, rows, n0, n1, k;

    test_mul_mat_exl3_dense_pair(int bits_x2, int rows, int n0, int n1, int k) : bits_x2(bits_x2), rows(rows), n0(n0), n1(n1), k(k) {}

    std::string vars() override { return VARS_TO_STR5(bits_x2, rows, n0, n1, k); }

    uint64_t op_flops(ggml_tensor * t) override { GGML_UNUSED(t); return 2ull * k * (n0 + n1) * rows; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * out[2];
        for (int i = 0; i < 2; ++i) {
            const int n = i ? n1 : n0;
            auto * p = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, (int64_t) (k / 16) * (n / 16) * 8 * bits_x2, 1, 1);
            auto * su = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, 1);
            auto * sv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, 1);
            out[i] = ggml_mul_mat_exl3(ctx, p, su, sv, x, nullptr, bits_x2);
        }
        return ggml_concat(ctx, out[0], out[1], 0);
    }
};

// a MoE layer's routed gate and up projections of one input and routing as one paired op (ggml_mul_mat_exl3_pair)
struct test_mul_mat_exl3_routed_pair : public test_mul_mat_exl3 {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_OTHER; }

    test_mul_mat_exl3_routed_pair(int bits_x2, int rows, int n, int k, int experts, int used)
        : test_mul_mat_exl3(bits_x2, rows, true, n, k, experts, used, 1) {}

    std::string vars() override { return test_mul_mat_exl3::vars() + ",pair=1"; }

    uint64_t op_flops(ggml_tensor * t) override { return 2 * test_mul_mat_exl3::op_flops(t); }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, rows);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, rows);
        ggml_set_name(ids, "exl3_test_ids");
        ggml_tensor * out[2];
        for (auto & o : out) {
            auto * p = ggml_new_tensor_3d(ctx, GGML_TYPE_I16, (int64_t) (k / 16) * (n / 16) * 8 * bits_x2, 1, experts);
            auto * su = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, experts);
            auto * sv = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, experts);
            o = ggml_mul_mat_exl3(ctx, p, su, sv, x, ids, bits_x2);
        }
        auto * pair = ggml_mul_mat_exl3_pair(ctx, out[0], out[1]);
        GGML_ASSERT(pair);
        return pair;
    }
};

static void add_eval_cases_rdna4_other(std::vector<std::unique_ptr<test_case>> & test_cases) {
    for (int bits_x2 : {7, 8, 10, 12, 14, 16}) {
        for (int rows : {1, 4, 5}) {
            for (bool routed : {false, true}) {
                test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, routed));
            }
        }
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 8, false));
    }

    // Qwen4-35B-A3B EXL3 6.08 bpw: K8 dense projections of a 2048-wide model (attention, GDN, shared experts) at decode
    // and prefill widths, and its K6 routed experts (256 of them, 8 used, 2048 x 512)
    for (int rows : {1, 5, 8, 33}) {
        test_cases.emplace_back(new test_mul_mat_exl3(16, rows, false, 4096, 2048));
        test_cases.emplace_back(new test_mul_mat_exl3(16, rows, false, 2048, 4096));
        test_cases.emplace_back(new test_mul_mat_exl3(16, rows, false, 512, 2048));
        test_cases.emplace_back(new test_mul_mat_exl3(12, rows, true, 512, 2048, 32, 8, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(12, rows, true, 2048, 512, 32, 8, 8));
    }

    // Small routed groups, including the 64-assignment dispatch boundary and its fallback.
    for (int bits_x2 : {7, 8}) {
        for (int rows : {2, 3, 6}) {
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, true));
        }
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 5, true, 640, 2560, 16, 10, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 5, true, 2560, 640, 16, 10, 10));
        // a SwiGLU input, which the projections above 8 rows compute in their input transform
        for (int swiglu : {1, 2, 3}) {
            for (int rows : {5, 33}) {
                test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, true, 2560, 640, 16, 10, 10, swiglu));
                test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, false, 2560, 640, 1, 4, 1, swiglu));
            }
        }
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 33, true, 2560, 640, 16, 10, 10, 4));
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 8, true, 256, 128, 16, 8, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 5, true, 256, 128, 16, 13, 13));
    }

    for (int rows : {1, 4, 5, 8}) {
        test_cases.emplace_back(new test_mul_mat_exl3(10, rows, false, 2560, 2560));
    }

    // the vocabulary head is wider than any layer projection
    for (int rows : {1, 4, 5, 8}) {
        test_cases.emplace_back(new test_mul_mat_exl3(12, rows, false, 248320, 2560));
    }

    // dense banks above 8 rows: FP16 GEMM, at 2560 inputs and 16384 outputs in two decode chunks
    for (int bits_x2 : {7, 8, 12, 16}) {
        for (int rows : {9, 64, 300}) {
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, false));
        }
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 33, false, 640, 2560));
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 33, false, 2560, 640));
    }

    test_cases.emplace_back(new test_mul_mat_exl3(7, 17, false, 16384, 2560));

    // routed banks above 8 rows: FP16 GEMM decoding the banks over tiles of one expert's rows; expert 0 spans several
    // tiles, and down projections read one input row per slot
    for (int bits_x2 : {7, 8, 12, 16}) {
        for (int rows : {9, 300}) {
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, true, 256, 128, 16, 4, 1));
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, true, 256, 128, 16, 4, 4));
        }
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 33, true, 640, 2560, 32, 10, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, 33, true, 2560, 640, 32, 10, 10));
    }

    test_cases.emplace_back(new test_mul_mat_exl3(8, 64, true));

    test_cases.emplace_back(new test_mul_mat_exl3(14, 33, true, 640, 2560, 32, 10, 1));

    // 7000 assignments of 2560 inputs are two chunks of rotated rows, with expert 0's rows in both
    test_cases.emplace_back(new test_mul_mat_exl3(7, 700, true, 640, 2560, 64, 10, 1));

    // a MoE cache bank as the routed bank: thousands of slots (the routing plan's threads take several experts each)
    test_cases.emplace_back(new test_mul_mat_exl3(8, 16, true, 256, 128, 3000, 10, 1));

    test_cases.emplace_back(new test_mul_mat_exl3(8, 300, true, 256, 128, 3000, 10, 10));

    // routed up and gate as one op: rates staged in registers and in LDS, 2 chunks of rotated rows (7000 assignments),
    // a 128-column-group input (k 256) and thousands of slots
    for (int bits_x2 : {7, 8, 12}) {
        test_cases.emplace_back(new test_mul_mat_exl3_routed_pair(bits_x2, 33, 640, 2560, 32, 10));
    }

    test_cases.emplace_back(new test_mul_mat_exl3_routed_pair(8, 700, 640, 2560, 64, 10));

    test_cases.emplace_back(new test_mul_mat_exl3_routed_pair(16, 300, 256, 128, 16, 4));

    test_cases.emplace_back(new test_mul_mat_exl3_routed_pair(8, 300, 256, 128, 3000, 10));

    for (int rows : {9, 300, 4096}) {
        test_cases.emplace_back(new test_mul_mat_exl3_dense_pair(8, rows, 256, 256, 256));
        test_cases.emplace_back(new test_mul_mat_exl3_dense_pair(7, rows, 384, 128, 640));
    }

    for (int bits_x2 : {12, 16}) {
        test_cases.emplace_back(new test_mul_mat_exl3_dense_pair(bits_x2, 33, 256, 512, 256));
    }

    for (int64_t nrows : {1, 5, 8, 9}) {
        test_cases.emplace_back(new test_sigmoid_mul_add(2560, nrows));
        test_cases.emplace_back(new test_sigmoid_mul_add(2560, nrows, true));
    }

    // the combine and the next mix's grouped norm: fused on RDNA4 at the Flash-Next and Qwen4 widths, not for a comb, an
    // exposed norm or other widths
    for (int gate : {0, 1, 2}) {
        for (int64_t n_embd : {2560, 2048}) {
            for (int64_t rows : {1, 5, 21, 520}) {
                test_cases.emplace_back(new test_dsv4_hc_post_norm(n_embd, rows, gate));
            }
        }
        test_cases.emplace_back(new test_dsv4_hc_post_norm(2560, 21, gate, true));
        test_cases.emplace_back(new test_dsv4_hc_post_norm(2560, 21, gate, false, false));
        test_cases.emplace_back(new test_dsv4_hc_post_norm(128, 21, gate));
    }

    // the indexer selection of verify batches
    for (int64_t cols : {4096, 8192, 22528, 32768}) {
        for (int64_t rows : {2, 5, 8}) {
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, rows, 1, 1}, 512));
            test_cases.emplace_back(new test_top_k(GGML_TYPE_F32, {cols, rows, 1, 1}, 512, true));
        }
    }

    for (ggml_type type_down : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t n_tokens : {1, 2, 3, 4, 5, 6}) {
            test_cases.emplace_back(new test_hc_down_inject(type_down, 4, n_tokens));
        }
    }

    for (ggml_type type_w : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        for (int64_t n_tokens : {128, 200}) {
            for (bool combine : {true, false}) {
                test_cases.emplace_back(new test_hc_mix(type_w, n_tokens, combine));
            }
        }
    }
}

static void add_perf_cases_rdna4_other(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // EXL3 projections of a 2560-wide MoE: one expert's gate/up and down, and 256 experts' gate as one matrix
    for (int bits_x2 : {7, 8}) {
        for (int rows : {1, 8}) {
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, false, 640, 2560));
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, false, 2560, 640));
            test_cases.emplace_back(new test_mul_mat_exl3(bits_x2, rows, false, 640*256, 2560));
        }
    }

    // prefill: the widest dense projections (attention q and GDN qkv in, attention and GDN out)
    for (int rows : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 12288, 2560));
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 10240, 2560));
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 2560, 6144));
    }

    // prefill: routed gate/up and down over 512 experts, 10 per token
    for (int rows : {512, 4096, 8192, 16384}) {
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, true, 640, 2560, 512, 10, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, true, 2560, 640, 512, 10, 10));
    }

    // prefill: the small dense shapes (shared expert gate/up and down, attention k/v and indexer q)
    for (int rows : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 640, 2560, 1, 4, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 2560, 640, 1, 4, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(8, rows, false, 512, 2560, 1, 4, 1));
        test_cases.emplace_back(new test_mul_mat_exl3_dense_pair(8, rows, 640, 640, 2560));
    }

    // prefill: routed gate and up as one paired op
    for (int rows : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat_exl3_routed_pair(8, rows, 640, 2560, 512, 10));
    }

    // prefill: the routed down projection and the dense FFN's down projection (6144 -> 2560) of a SwiGLU
    for (int rows : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat_exl3(7, rows, true, 2560, 640, 512, 10, 10, 1));
        test_cases.emplace_back(new test_mul_mat_exl3(7, rows, true, 2560, 640, 512, 10, 10, 4));
        test_cases.emplace_back(new test_mul_mat_exl3(14, rows, false, 2560, 6144, 1, 4, 1, 2));
        test_cases.emplace_back(new test_mul_mat_exl3(14, rows, false, 2560, 6144, 1, 4, 1, 3));
    }
}
