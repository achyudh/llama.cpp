// RDNA4 and EXL3 test cases of the fusion group, included by fusion.cpp after the test structs they use

// the routed reduction, the shared expert's ADD and the combine's hc_post [-> the next mix's RMS norm]: one kernel on
// RDNA4 prefill batches (G2) at the Flash-Next and Qwen4 widths
struct test_moe_hc : public test_moe_reduce {
    test_group group(ggml_tensor * out) override { GGML_UNUSED(out); return TEST_GROUP_FUSION; }

    const bool norm;
    const bool gated;
    const bool expose_reduction;
    const bool nonadjacent;
    std::vector<ggml_tensor *> checked;

    test_moe_hc(int64_t n_embd, int64_t n_expert_used, int rows, bool norm, bool gated, bool expose_reduction = false, bool nonadjacent = false)
        : test_moe_reduce(n_embd, n_expert_used, rows, false, true), norm(norm), gated(gated),
          expose_reduction(expose_reduction), nonadjacent(nonadjacent) {}

    std::string op_desc(ggml_tensor * t) override { GGML_UNUSED(t); return "MOE_HC"; }

    std::string vars() override { return test_moe_reduce::vars() + "," + VARS_TO_STR4(norm, gated, expose_reduction, nonadjacent); }

    std::vector<ggml_tensor *> fusion_test_nodes() override { return checked; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * reduced = test_moe_reduce::build_graph(ctx);
        ggml_tensor * shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        if (nonadjacent) { shared = ggml_silu(ctx, shared); }
        ggml_tensor * x = ggml_add(ctx, reduced, shared);
        ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 4, n_tokens);
        ggml_tensor * post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n_tokens);
        if (nonadjacent) { post = ggml_add(ctx, post, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n_tokens)); }
        if (gated) {
            post = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, post, 0.25f)), 2.0f);
        }
        ggml_tensor * sum = ggml_dsv4_hc_post(ctx, x, residual, post, nullptr);
        ggml_tensor * out = sum;
        checked = { sum };
        if (norm) {
            ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 4);
            out = ggml_mul(ctx, ggml_rms_norm(ctx, sum, 1e-6f), weight);
            checked.push_back(out);
        }
        if (expose_reduction) {
            ggml_set_output(reduced);
            checked.push_back(reduced);
        }
        return out;
    }
};

static void add_eval_cases_rdna4_fusion(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // the indexer selection of verify batches
    for (int64_t cols : {4096, 8192, 22528, 32768}) {
        for (int64_t rows : {2, 5, 8}) {
            test_cases.emplace_back(new test_top_k_inf({cols, rows, 1, 1}, 512));
        }
    }

    for (auto [n_embd, n_used] : { std::pair<int64_t, int64_t>{ 2560, 10 }, { 2048, 8 } }) {
        for (int rows : { 5, 21, 128 }) {
            for (bool norm : { false, true }) {
                for (bool gated : { false, true }) {
                    test_cases.emplace_back(new test_moe_hc(n_embd, n_used, rows, norm, gated));
                }
            }
        }
    }

    test_cases.emplace_back(new test_moe_hc(2560, 10, 21, true, true, true));

    test_cases.emplace_back(new test_moe_hc(2560, 10, 21, true, true, false, true));

    // conv state + store + ssm_conv + silu: replay fuses any width (prefill in token blocks), the state form up to 32
    // tokens (the upstream cases' "with 40 tokens it is not fused" holds for the state form only).
    // prefill: the token-blocked form (65 tokens: a partial block; 4096: the GDN conv of a Flash-Next ubatch)
    test_cases.emplace_back(new test_ssm_conv_state(1024, 65, 2, true, false));

    test_cases.emplace_back(new test_ssm_conv_state(8192, 4096, 1, true, false));
}
