// RDNA4 and EXL3 test cases of the gemm group, included by gemm.cpp after the test structs they use

static void add_eval_cases_rdna4_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // F16 weights with 64 or more rows on RDNA4 (the EXL3 WMMA GEMM with a plain epilogue): outputs that are not a
    // multiple of 128 and partial row blocks
    for (int64_t n : {64, 129, 300}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 320, n, 640, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 200, n, 320, {1, 1}, {1, 1}));
    }

    // narrow outputs of long K: the Flash-Next hyper-connection and gate projections
    for (int64_t n : {129, 300}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 320, n, 10240, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   4, n, 10240, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,  48, n,  2560, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32,   1, n,  2560, {1, 1}, {1, 1}));
    }

    // the Flash-Next hyper-connection projections at decode widths: expansion 320 -> 10240 and reduction 10240 -> 320
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 10240, n, 320, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 320, n, 10240, {1, 1}, {1, 1}));
    }

    // the same projections with Q8_0 weights (LLAMA_HC_Q8): the HC mat-vec kernels to 5 columns, F16 copies above
    for (int64_t n : {1, 2, 3, 4, 5, 6, 8, 129}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 10240, n, 320, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 320, n, 10240, {1, 1}, {1, 1}));
    }
}

static void add_perf_cases_rdna4_gemm(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // prefill: the F16 hyper-connection projections (10240 -> 320 -> 10240)
    for (int64_t rows : {512, 4096}) {
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 320, rows, 10240, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(GGML_TYPE_F16, GGML_TYPE_F32, 10240, rows, 320, {1, 1}, {1, 1}));
    }
}
