// RDNA4 and EXL3 test cases of the recurrent group, included by recurrent.cpp after the test structs they use

static void add_perf_cases_rdna4_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // Flash-Next / Qwen3.5-27B-like: 16 key heads, 48 value heads (the RDNA4 chunked path)
    for (int n_tokens : { 512, 1024, 2048, 4096 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n_tokens, 1, 3));
    }
}
