// The RDNA4 and EXL3 fusions of the CUDA backend: part of fusion.cu, which includes this file where its own helpers
// are defined (ggml_cuda_check_fusion_memory_ranges, the MoE reduction match and others), and calls the hooks at the end.
#pragma once

#include "moe-hc.cuh"
#include "mul-mat-wmma.cuh"
#include "sigmoid-mul-add.cuh"

// The EXL3 projection that reads node p as its only use, directly or through one reshape, with only views and no-ops
// in between; -1 if there is none.
static int ggml_cuda_exl3_input_consumer(const ggml_cgraph * cgraph, int p) {
    const ggml_tensor * producer = cgraph->nodes[p];
    if ((producer->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, p) != 1) {
        return -1;
    }
    const ggml_tensor * input = producer;
    for (int j = p + 1; j < cgraph->n_nodes && j <= p + 4; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL_MAT_EXL3) {
            return t->src[1] == input ? j : -1;
        }
        if (t->op == GGML_OP_RESHAPE && t->src[0] == producer && input == producer && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_node_get_use_count(cgraph, j) == 1) {
            input = t;
            continue;
        }
        if (!ggml_cuda_is_view_or_noop(t)) {
            return -1;
        }
    }
    return -1;
}

// the EXL3 projection fed by the SwiGLU at node i, or -1
static int ggml_cuda_exl3_swiglu_consumer(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * glu = cgraph->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return -1;
    }
    return ggml_cuda_exl3_input_consumer(cgraph, i);
}

// the dense EXL3 projection fed by x * sigmoid(g), a SIGMOID at node i and the MUL right after it, or -1
static int ggml_cuda_exl3_sigmoid_gate_consumer(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * unary = cgraph->nodes[i];
    if (unary->op != GGML_OP_UNARY || ggml_get_unary_op(unary) != GGML_UNARY_OP_SIGMOID || i + 1 >= cgraph->n_nodes ||
            (unary->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1) {
        return -1;
    }
    const ggml_tensor * mul = cgraph->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || (mul->src[0] != unary && mul->src[1] != unary) || mul->src[0] == mul->src[1]) {
        return -1;
    }
    const int j = ggml_cuda_exl3_input_consumer(cgraph, i + 1);
    return j >= 0 && !cgraph->nodes[j]->src[4] ? j : -1;
}

static void ggml_cuda_mark_exl3_f16_experts(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i);

// the EXL3 projections whose input transform takes a SwiGLU or a sigmoid gate: above 8 rows
static bool ggml_cuda_exl3_gate_rows(const ggml_tensor * mm) {
    return mm->src[4] ? mm->ne[2] > 8 : ggml_nrows(mm) > 8;
}

// A fusion below matched the graph, but the memory layout of its tensors (an overlap, an alignment) sends the nodes to
// their unfused kernels, which round differently: the output then depends on the allocation and the node order.
// GGML_CUDA_FUSION_STRICT=1 (the default in debug builds) aborts here, so that such a change shows in validation runs.
static int ggml_cuda_fusion_layout_fallback(const char * fusion, const ggml_tensor * node, const char * reason,
                                            const ggml_tensor * a = nullptr, const ggml_tensor * b = nullptr) {
    if (ggml_cuda_get_env_settings().fusion_strict) {
        GGML_ABORT("%s fusion at %s (%s) runs unfused: %s%s%s%s%s", fusion, node->name, ggml_op_desc(node), reason,
                   a ? " " : "", a ? a->name : "", b ? " / " : "", b ? b->name : "");
    }
    return 0;
}

// SwiGLU -> EXL3 projection above 8 rows: the projection's input transform computes the SwiGLU
static int ggml_cuda_try_fuse_exl3_swiglu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int j = ggml_cuda_exl3_swiglu_consumer(cgraph, i);
    if (j < 0) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, &j, 1)) {
        return ggml_cuda_exl3_gate_rows(cgraph->nodes[j]) ? ggml_cuda_fusion_layout_fallback("EXL3 SwiGLU", cgraph->nodes[i], "memory ranges") : 0;
    }
    ggml_cuda_mark_exl3_f16_experts(cuda_ctx, cgraph, j);
    if (ggml_cuda_op_mul_mat_exl3_swiglu(*cuda_ctx, cgraph->nodes[j], cgraph->nodes[i])) {
        return j - i;
    }
    cuda_ctx->rdna4.exl3_f16_out.erase(cgraph->nodes[j]);
    return 0;
}

// SIGMOID -> MUL -> dense EXL3 projection above 8 rows: the projection's input transform computes the gated input
static int ggml_cuda_try_fuse_exl3_sigmoid_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!cuda_ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int j = ggml_cuda_exl3_sigmoid_gate_consumer(cgraph, i);
    if (j < 0) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, j - i + 1, &j, 1)) {
        return ggml_cuda_exl3_gate_rows(cgraph->nodes[j]) ? ggml_cuda_fusion_layout_fallback("EXL3 sigmoid gate", cgraph->nodes[i], "memory ranges") : 0;
    }
    return ggml_cuda_op_mul_mat_exl3_sigmoid_gate(*cuda_ctx, cgraph->nodes[j], cgraph->nodes[i], cgraph->nodes[i + 1]) ? j - i : 0;
}

// whether ggml_cuda_mul_mat(ctx, src0, src1, dst) runs the matmul as mmvf (its checks before the mmvf call, in order)
static bool ggml_cuda_mul_mat_takes_mmvf(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (ggml_cuda_is_hc_q8_0_weight(src0)) {
        // runs as its F16 weights would (ggml_cuda_mul_mat)
        const ggml_tensor w = ggml_cuda_hc_q8_0_as_f16(src0, nullptr);
        return ggml_cuda_mul_mat_takes_mmvf(ctx, &w, src1, dst);
    }
    if (ggml_cuda_op_mul_mat_use_fwht(dst) || ggml_get_src_scale(dst, 0) || ggml_get_src_scale(dst, 1)) {
        return false;
    }
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    return !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc) &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, src1->ne[1], /*mul_mat_id =*/ false);
}

// whether ggml_cuda_mul_mat(ctx, src0, src1, dst) runs the matmul as ggml_cuda_mul_mat_wmma (its checks before, in order)
static bool ggml_cuda_mul_mat_takes_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (ggml_cuda_is_hc_q8_0_weight(src0)) {
        if (src1->ne[1] <= 5) {
            return false; // the HC mat-vec kernels
        }
        // runs as its F16 weights would (ggml_cuda_mul_mat)
        const ggml_tensor w = ggml_cuda_hc_q8_0_as_f16(src0, nullptr);
        return ggml_cuda_mul_mat_takes_wmma(ctx, &w, src1, dst);
    }
    if (ggml_cuda_op_mul_mat_use_fwht(dst) || ggml_get_src_scale(dst, 0) || ggml_get_src_scale(dst, 1)) {
        return false;
    }
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[1] == 1) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const bool mmvf = !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc) &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, src1->ne[1], /*mul_mat_id =*/ false, src1->ne[2]*src1->ne[3]);
    return !mmvf && ggml_cuda_should_use_mul_mat_wmma(src0, src1, dst, cc);
}

// The hyper-connection mix of qwen4exp at WMMA widths (GGML_CUDA_MUL_MAT_WMMA_MIN_ROWS rows or more):
//   xn    = RMS_NORM(sum) * w                     the combine kernel writes sum and xn (hc_post_rms_norm, moe_hc)
//   lo    = SILU(MUL_MAT(w_down, xn) / hc)        and the inject projection MUL_MAT(w_inject, xn)
//   mixed = dsv4_hc_pre(xn, MUL_MAT(w_up, lo))    gated
// The up projection runs with dsv4_hc_pre in its epilogue, so the gate is never written (ggml_cuda_try_fuse_hc_mix),
// bit-identical: the epilogue repeats dsv4_hc_pre's expressions.

// the up projection of a mix at i and the gated dsv4_hc_pre that reads it (through at most one view) at pre
static bool ggml_cuda_match_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int & pre_idx) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 ||
            !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    const ggml_tensor * gate = mm;
    pre_idx = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 4; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_DSV4_HC_PRE) {
            pre_idx = t->src[1] == gate ? j : -1;
            break;
        }
        if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
        if (t->src[0] == mm && gate == mm && t->data == mm->data && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_node_get_use_count(cgraph, j) == 1) {
            gate = t;
        }
    }
    if (pre_idx < 0) {
        return false;
    }
    const ggml_tensor * pre = cgraph->nodes[pre_idx];
    const ggml_tensor * x   = pre->src[0];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * lo  = mm->src[1];
    const int64_t n = w->ne[1], n_embd = n / 4, rows = lo->ne[1];
    if (ggml_get_op_params_i32(pre, 1) == 0 || pre->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            n % 128 != 0 || rows < GGML_CUDA_MUL_MAT_WMMA_MIN_ROWS || rows > INT_MAX / 4 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(pre) || !ggml_is_contiguous(lo) ||
            x->ne[0] != n_embd || x->ne[1] != 4 || x->ne[2] != rows || x->ne[3] != 1 ||
            gate->ne[0] != n_embd || gate->ne[1] != 4 || gate->ne[2] != rows || gate->ne[3] != 1 ||
            pre->ne[0] != n_embd || pre->ne[1] != rows || pre->ne[2] != 1 || pre->ne[3] != 1 ||
            !ggml_cuda_mul_mat_takes_wmma(ctx, w, lo, mm)) {
        return false;
    }
    return true;
}

static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    int pre_idx;
    if (!ggml_cuda_match_hc_mix(ctx, cgraph, i, pre_idx)) {
        return 0;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor *       pre = cgraph->nodes[pre_idx];
    // the mixed rows may take the memory of lo, dead after the matmul in graph order: the kernel then writes them
    // elsewhere first (ggml_cuda_hc_mix_wmma)
    if (ggml_cuda_tensors_overlap(pre, pre->src[0]) || ggml_cuda_tensors_overlap(pre, mm->src[0])) {
        return ggml_cuda_fusion_layout_fallback("HC mix", mm, "the mixed rows overlap an input");
    }
    ggml_cuda_hc_mix_wmma(ctx, mm->src[0], mm->src[1], pre->src[0], pre, ggml_get_op_params_f32(pre, 0));
    return pre_idx - i;
}

// The down projection of a Flash-Next hyper-connection mix, MUL_MAT(w_down, x) -> SCALE -> UNARY(SILU), and the inject
// projection MUL_MAT(w_inject, x) of the same normed input in one launch at 1-5 columns (ggml_cuda_op_hc_down_inject).
// The model builds the inject projection after the gated mix; graph_optimize moves it in after the down projection,
// before allocation, so the node order is MUL_MAT, MUL_MAT, SCALE, UNARY.

// down is the down projection of a hyper-connection mix and inject the inject projection of its input
static bool ggml_cuda_is_hc_down_inject(const ggml_tensor * down, const ggml_tensor * inject) {
    if (down->op != GGML_OP_MUL_MAT || inject->op != GGML_OP_MUL_MAT || inject->src[1] != down->src[1]) {
        return false;
    }
    const ggml_tensor * wd = down->src[0];
    const ggml_tensor * wi = inject->src[0];
    const ggml_tensor * x  = down->src[1];
    return (wd->type == GGML_TYPE_F16 || wd->type == GGML_TYPE_Q8_0) && wi->type == GGML_TYPE_F16 && wd->ne[0] == 10240 && wd->ne[1] == 320 &&
        wi->ne[0] == 10240 && wi->ne[1] >= 1 && wi->ne[1] <= 8 && x->ne[1] >= 1 && x->ne[1] <= 5 && x->ne[2] == 1 &&
        x->ne[3] == 1;
}

static int ggml_cuda_try_fuse_hc_down_inject(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
    constexpr int n_ops = sizeof(ops) / sizeof(ops[0]);
    const int outputs[] = { i + 1, i + 3 };
    if (!ctx.stream_context().concurrent_events.empty() ||
            !ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, outputs, 2)) {
        return 0;
    }
    const ggml_tensor * down   = cgraph->nodes[i];
    ggml_tensor       * inject = cgraph->nodes[i + 1];
    const ggml_tensor * scale  = cgraph->nodes[i + 2];
    ggml_tensor       * silu   = cgraph->nodes[i + 3];
    if (!ggml_cuda_is_hc_down_inject(down, inject) || scale->src[0] != down || silu->src[0] != scale ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || !ggml_are_same_shape(down, silu) ||
            ggml_prec_get_acc(down) != GGML_PREC_UNDEFINED || ggml_prec_get_acc(inject) != GGML_PREC_UNDEFINED ||
            !ggml_cuda_mul_mat_takes_mmvf(ctx, down->src[0], down->src[1], down) ||
            !ggml_cuda_mul_mat_takes_mmvf(ctx, inject->src[0], inject->src[1], inject)) {
        return 0;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, outputs, 2)) {
        return ggml_cuda_fusion_layout_fallback("HC down + inject", down, "memory ranges");
    }
    float factor, bias;
    memcpy(&factor, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bias,   (const float *) scale->op_params + 1, sizeof(float));
    return ggml_cuda_op_hc_down_inject(ctx, down->src[0], inject->src[0], down->src[1], factor, bias, silu, inject) ? n_ops - 1 : 0;
}

// G2, prefill batches on RDNA4: the routed MoE reduction, the ADD of the shared expert and the hc_post of the combine
// [-> RMS_NORM -> MUL, the next mix's norm] in one kernel (ggml_cuda_op_moe_hc). graph_optimize groups the chain: the nodes
// the model builds between the reduction and the hc_post that the chain does not use (the shared expert) move before it.
static bool ggml_cuda_moe_hc_shape(const ggml_cuda_moe_weighted_reduction_match & reduction) {
    const ggml_tensor * e = reduction.experts;
    return ggml_cuda_moe_hc_supported(e->ne[0], e->ne[1]) && e->ne[2] > 8 && e->ne[2] <= INT_MAX / 8 && e->ne[3] == 1;
}

static int ggml_cuda_group_moe_hc(ggml_cgraph * graph, int i, const ggml_cuda_moe_weighted_reduction_match & reduction) {
    if (!ggml_cuda_moe_hc_shape(reduction)) {
        return i;
    }
    const int limit = std::min(graph->n_nodes, i + 256);
    int ia = i + reduction.node_count;
    for (; ia < limit; ++ia) {
        const ggml_tensor * t = graph->nodes[ia];
        if (t->op == GGML_OP_ADD && t->src[0] == reduction.dst) { break; }
    }
    int ip = ia + 1;
    for (; ip < limit; ++ip) {
        const ggml_tensor * t = graph->nodes[ip];
        if (t->op == GGML_OP_DSV4_HC_POST && !t->src[3] && t->src[0] == graph->nodes[ia]) { break; }
    }
    if (ip >= limit) {
        return i;
    }

    std::vector<int> indices;
    for (int j = i; j < i + reduction.node_count; ++j) { indices.push_back(j); }
    indices.push_back(ia);
    const ggml_tensor * scale_out = graph->nodes[ip]->src[2];
    if (scale_out->op == GGML_OP_SCALE && scale_out->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(scale_out->src[0]) == GGML_UNARY_OP_SIGMOID &&
            scale_out->src[0]->src[0]->op == GGML_OP_SCALE) {
        std::vector<int> gates;
        const ggml_tensor * tensors[] = { scale_out->src[0]->src[0], scale_out->src[0], scale_out };
        for (const ggml_tensor * t : tensors) {
            for (int j = i + reduction.node_count; j < ip; ++j) {
                if (graph->nodes[j] == t) { gates.push_back(j); break; }
            }
        }
        if (gates.size() == 3) { indices.insert(indices.end(), gates.begin(), gates.end()); }
    }
    indices.push_back(ip);
    std::vector<ggml_op> ops;
    for (int j : indices) { ops.push_back(graph->nodes[j]->op); }
    if (!ggml_can_fuse_subgraph_ext(graph, indices.data(), indices.size(), ops.data(), &ip, 1)) {
        return i;
    }
    // move only the nodes outside the closed chain, and none that update a view in place
    std::vector<ggml_tensor *> ordered;
    for (int j = i; j <= ip; ++j) {
        if (std::find(indices.begin(), indices.end(), j) != indices.end()) { continue; }
        ggml_tensor * node = graph->nodes[j];
        if (node->view_src && !ggml_cuda_is_view_or_noop(node)) { return i; }
        ordered.push_back(node);
    }
    const int start = i + (int) ordered.size();
    for (int j : indices) { ordered.push_back(graph->nodes[j]); }
    std::copy(ordered.begin(), ordered.end(), graph->nodes + i);
    return start;
}

// the nodes after the reduction at i that the fused kernel covers, or 0
static int ggml_cuda_match_moe_hc(const ggml_cgraph * graph, int i, const ggml_cuda_moe_weighted_reduction_match & reduction,
                                  ggml_cuda_moe_hc_args & a) {
    const int ia = i + reduction.node_count;
    if (ia + 1 >= graph->n_nodes || !ggml_cuda_moe_hc_shape(reduction)) {
        return 0;
    }
    const ggml_tensor * add = graph->nodes[ia];
    if (add->op != GGML_OP_ADD || add->src[0] != reduction.dst) {
        return 0;
    }
    const bool gated = graph->nodes[ia + 1]->op == GGML_OP_SCALE;
    const int  ip    = ia + (gated ? 4 : 1);
    if (ip >= graph->n_nodes || graph->nodes[ip]->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }
    ggml_tensor * sum = graph->nodes[ip];
    if (sum->src[0] != add || sum->src[3]) {
        return 0;
    }
    a = { reduction.experts, reduction.expert_scale, reduction.weights, add->src[1], sum->src[1], sum->src[2],
          nullptr, sum, nullptr, 0.0f, 1.0f, 1.0f, gated };
    if (gated) {
        const ggml_tensor * scale     = graph->nodes[ia + 1];
        const ggml_tensor * sig       = graph->nodes[ia + 2];
        const ggml_tensor * scale_out = graph->nodes[ia + 3];
        if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != scale ||
                scale_out->op != GGML_OP_SCALE || scale_out->src[0] != sig || sum->src[2] != scale_out ||
                ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale_out, 1) != 0.0f) {
            return 0;
        }
        a.post     = scale->src[0];
        a.gate_in  = ggml_get_op_params_f32(scale, 0);
        a.gate_out = ggml_get_op_params_f32(scale_out, 0);
    }
    const int64_t ncols  = reduction.experts->ne[0];
    const int64_t tokens = reduction.experts->ne[2];
    const int64_t hc     = sum->ne[1];
    if (!ggml_are_same_shape(a.shared, add) || !ggml_are_same_shape(reduction.dst, add) ||
            sum->ne[0] != ncols || hc < 1 || hc > 8 || sum->ne[2] != tokens || sum->ne[3] != 1 ||
            !ggml_are_same_shape(a.residual, sum) || a.post->ne[0] != hc || a.post->ne[1] != tokens ||
            a.post->ne[2] != 1 || a.post->ne[3] != 1) {
        return 0;
    }
    // the next mix's norm may be in another split: then the hc_post alone
    for (bool norm : { true, false }) {
        int end = ip;
        a.dst = nullptr;
        a.norm_weight = nullptr;
        if (norm) {
            if (ip + 2 >= graph->n_nodes) {
                continue;
            }
            const ggml_tensor * rms = graph->nodes[ip + 1];
            ggml_tensor *       mul = graph->nodes[ip + 2];
            if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != sum ||
                    (mul->src[0] != rms && mul->src[1] != rms) || !ggml_are_same_shape(sum, rms) ||
                    !ggml_are_same_shape(sum, mul)) {
                continue;
            }
            a.norm_weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
            a.eps = ggml_get_op_params_f32(rms, 0);
            if (!(a.eps >= 0.0f) || a.norm_weight->ne[0] != ncols || a.norm_weight->ne[1] != hc ||
                    a.norm_weight->ne[2] != 1 || a.norm_weight->ne[3] != 1) {
                continue;
            }
            a.dst = mul;
            end += 2;
        }
        const int outputs[] = { ip, end };
        std::vector<ggml_op> ops;
        for (int j = i; j <= end; ++j) { ops.push_back(graph->nodes[j]->op); }
        if (!ggml_can_fuse_subgraph(graph, i, end - i + 1, ops.data(), outputs, norm ? 2 : 1)) {
            continue;
        }
        return end - i;
    }
    return 0;
}

static bool ggml_cuda_moe_hc_memory_ok(const ggml_cuda_moe_hc_args & a) {
    const ggml_tensor * tensors[] = { a.experts, a.expert_scale, a.weights, a.shared, a.residual, a.post,
                                      a.norm_weight, a.sum, a.dst };
    for (const ggml_tensor * t : tensors) {
        const size_t alignment = t == a.expert_scale || t == a.weights || t == a.post ? 4 : 16;
        if (t && (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_cuda_is_aligned(t, alignment))) {
            return false;
        }
    }
    for (const ggml_tensor * out : { a.sum, a.dst }) {
        if (!out) { continue; }
        if (out->data != a.residual->data && ggml_cuda_tensors_overlap(out, a.residual)) { return false; }
        for (const ggml_tensor * t : { a.experts, a.expert_scale, a.weights, a.shared, a.post, a.norm_weight }) {
            if (t && ggml_cuda_tensors_overlap(out, t)) { return false; }
        }
    }
    return !a.dst || !ggml_cuda_tensors_overlap(a.sum, a.dst);
}

// hc_post with an identity comb [behind its sigmoid gate chain] -> RMS_NORM -> MUL by the [ncols, hc] weight, the
// combine of one block and the grouped norm of the next mix (qwen4exp), on RDNA4 prefill batches
static int ggml_cuda_try_fuse_hc_post_rms_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    // gate chain length before the hc_post: SCALE -> SIGMOID -> SCALE, or SIGMOID -> SCALE, or none
    int n_gate = 0;
    if (node->op == GGML_OP_SCALE) {
        n_gate = 3;
    } else if (node->op == GGML_OP_UNARY) {
        n_gate = 2;
    } else if (node->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }
    if (!ggml_cuda_hc_post_fusion_enabled(cuda_ctx->device)) {
        return 0;
    }
    const int ip = i + n_gate;
    const bool match =
        n_gate == 3 ? ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                                                           GGML_OP_RMS_NORM, GGML_OP_MUL }, { ip, ip + 2 }) :
        n_gate == 2 ? ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                                                           GGML_OP_RMS_NORM, GGML_OP_MUL }, { ip, ip + 2 }) :
                      ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL }, { ip, ip + 2 });
    if (!match) {
        return 0;
    }
    ggml_tensor *       sum = cgraph->nodes[ip];
    const ggml_tensor * rms = cgraph->nodes[ip + 1];
    ggml_tensor *       mul = cgraph->nodes[ip + 2];
    if (sum->src[3] || rms->src[0] != sum || (mul->src[0] != rms && mul->src[1] != rms)) {
        return 0;
    }
    const ggml_tensor * x        = sum->src[0];
    const ggml_tensor * residual = sum->src[1];
    const ggml_tensor * post     = sum->src[2];
    const ggml_tensor * weight   = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    float gate_in = 1.0f, gate_out = 1.0f;
    if (n_gate > 0) {
        const ggml_tensor * scale_in  = n_gate == 3 ? cgraph->nodes[i] : nullptr;
        const ggml_tensor * sig       = cgraph->nodes[ip - 2];
        const ggml_tensor * scale_out = cgraph->nodes[ip - 1];
        if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || scale_out->src[0] != sig || post != scale_out ||
                ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
                (scale_in && (sig->src[0] != scale_in || ggml_get_op_params_f32(scale_in, 1) != 0.0f))) {
            return 0;
        }
        gate_in  = scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f;
        gate_out = ggml_get_op_params_f32(scale_out, 0);
        post     = scale_in ? scale_in->src[0] : sig->src[0];
    }
    for (const ggml_tensor * t : { x, residual, post, weight, (const ggml_tensor *) sum, rms, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    const int64_t ncols  = sum->ne[0];
    const int64_t hc     = sum->ne[1];
    const int64_t tokens = sum->ne[2];
    if (!ggml_cuda_hc_post_rms_norm_supported(ncols) || sum->ne[3] != 1 || tokens * hc > INT_MAX ||
            !ggml_are_same_shape(sum, residual) || !ggml_are_same_shape(sum, rms) || !ggml_are_same_shape(sum, mul) ||
            x->ne[0] != ncols || x->ne[1] != tokens || x->ne[2] != 1 || x->ne[3] != 1 ||
            post->ne[0] != hc || post->ne[1] != tokens || post->ne[2] != 1 || post->ne[3] != 1 ||
            weight->ne[0] != ncols || weight->ne[1] != hc || weight->ne[2] != 1 || weight->ne[3] != 1) {
        return 0;
    }
    const float eps = ggml_get_op_params_f32(rms, 0);
    if (!(eps >= 0.0f)) {
        return 0;
    }
    for (const ggml_tensor * t : { x, residual, post, weight, (const ggml_tensor *) sum, rms, (const ggml_tensor *) mul }) {
        if (!ggml_cuda_is_aligned(t, 16)) {
            return ggml_cuda_fusion_layout_fallback("hc_post + RMS norm", sum, "not 16-byte aligned:", t);
        }
    }
    // an output on an input's memory goes through a copy (ggml_cuda_op_hc_post_rms_norm); the two outputs are both
    // live after the chain, so they never overlap in a valid allocation
    if (ggml_cuda_tensors_overlap(sum, mul)) {
        return ggml_cuda_fusion_layout_fallback("hc_post + RMS norm", sum, "overlap:", sum, mul);
    }
    ggml_cuda_op_hc_post_rms_norm(*cuda_ctx, x, residual, post, weight, sum, mul, eps, n_gate > 0, gate_in, gate_out);
    return n_gate + 2;
}

// GGML_CUDA_EXL3_F16_EXPERTS=1 (off by default: it rounds the expert outputs): a routed EXL3 projection above 8 rows
// whose only reader is the fused MoE reduction + hyper-connection (moe_hc) writes its rows as FP16 into the first half
// of its output, which moe_hc then reads as such; half the bytes written and read. Called before the projection runs,
// with the checks moe_hc's fusion makes at its first node.
static bool ggml_cuda_exl3_f16_experts_enabled() {
    return ggml_cuda_get_env_settings().exl3_f16_experts;
}

static void ggml_cuda_mark_exl3_f16_experts(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_exl3_f16_experts_enabled() || mm->op != GGML_OP_MUL_MAT_EXL3 || !mm->src[4] || mm->ne[2] <= 8 ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1 ||
            !ggml_cuda_hc_post_fusion_enabled(cuda_ctx->device) || !cuda_ctx->stream_context().concurrent_events.empty()) {
        return;
    }
    for (int c = i + 1; c < cgraph->n_nodes && c <= i + 64; ++c) {
        const ggml_tensor * t = cgraph->nodes[c];
        if (t->src[0] != mm && t->src[1] != mm) {
            continue;
        }
        ggml_cuda_moe_weighted_reduction_match match;
        ggml_cuda_moe_hc_args args;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, c, match) && match.experts == mm &&
                ggml_cuda_match_moe_hc(cgraph, c, match, args) > 0 && ggml_cuda_moe_hc_memory_ok(args)) {
            cuda_ctx->rdna4.exl3_f16_out.insert(mm);
        }
        return;
    }
}

// the first node of a MoE reduction whose experts were written as FP16: only the fused moe_hc reads them correctly
static int ggml_cuda_try_fuse_f16_experts(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * f16 = nullptr;
    for (const ggml_tensor * src : { node->src[0], node->src[1] }) {
        if (src && cuda_ctx->rdna4.exl3_f16_out.count(src)) {
            f16 = src;
        }
    }
    if (!f16) {
        return 0;
    }
    cuda_ctx->rdna4.exl3_f16_out.erase(f16);
    ggml_cuda_moe_weighted_reduction_match match;
    ggml_cuda_moe_hc_args args;
    int n_fused = 0;
    if (node->op == GGML_OP_MUL && ggml_cuda_match_moe_weighted_reduction(cgraph, i, match) && match.experts == f16 &&
            (n_fused = ggml_cuda_match_moe_hc(cgraph, i, match, args)) > 0 && ggml_cuda_moe_hc_memory_ok(args)) {
        args.experts_f16 = true;
        ggml_cuda_op_moe_hc(*cuda_ctx, args);
        return n_fused;
    }
    GGML_ABORT("FP16 EXL3 experts read outside their fused MoE reduction (%s)", node->name);
}

// The hooks of ggml_cuda_try_fuse and ggml_cuda_fusion_add_alloc_deps, in their order there.

// first: the FP16 outputs of routed EXL3 projections for moe_hc
static int ggml_cuda_try_fuse_rdna4_first(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!cuda_ctx->rdna4.exl3_f16_out.empty()) {
        if (int n = ggml_cuda_try_fuse_f16_experts(cuda_ctx, cgraph, i)) {
            return n;
        }
    }
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_EXL3) {
        ggml_cuda_mark_exl3_f16_experts(cuda_ctx, cgraph, i);
    }
    return 0;
}

// before upstream's matmul fusions
static int ggml_cuda_try_fuse_rdna4_matmul(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];

    // two adjacent dense EXL3 projections of one input, separated only by views (build_lora_mm reshapes), run grouped;
    // above 8 rows with one input pass for both
    const bool wide = node->op == GGML_OP_MUL_MAT_EXL3 && node->ne[1] > 8;
    if (node->op == GGML_OP_MUL_MAT_EXL3 && !node->src[4] &&
            ((node->ne[1] >= 1 && node->ne[1] <= 5) || wide) && node->ne[2] == 1 && node->ne[3] == 1 &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        int next = i + 1;
        while (next < cgraph->n_nodes && next <= i + 6 && ggml_cuda_is_view_or_noop(cgraph->nodes[next])) { ++next; }
        if (next < cgraph->n_nodes && cgraph->nodes[next]->op == GGML_OP_MUL_MAT_EXL3) {
            const int outputs[] = { i, next };
            const ggml_op ops[] = { GGML_OP_MUL_MAT_EXL3, GGML_OP_MUL_MAT_EXL3 };
            if (ggml_can_fuse_subgraph_ext(cgraph, outputs, 2, ops, outputs, 2) &&
                    node->src[1]->data == cgraph->nodes[next]->src[1]->data) {
                if (ggml_cuda_tensors_overlap(node, cgraph->nodes[next]) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, next - i + 1, outputs, 2)) {
                    return ggml_cuda_fusion_layout_fallback("EXL3 pair", node, "overlap or memory ranges");
                }
                if (wide ? ggml_cuda_op_exl3_dense_pair(*cuda_ctx, node, cgraph->nodes[next]) :
                           ggml_cuda_op_exl3_pair(*cuda_ctx, node, cgraph->nodes[next])) {
                    return next - i;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (int n = ggml_cuda_try_fuse_hc_mix(*cuda_ctx, cgraph, i)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_hc_down_inject(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

// before the MoE reduction
static int ggml_cuda_try_fuse_rdna4_gates(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GLU) {
        if (int n = ggml_cuda_try_fuse_exl3_swiglu(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_UNARY) {
        if (int n = ggml_cuda_try_fuse_exl3_sigmoid_gate(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

// the MoE reduction that match found at i, with the shared expert's ADD and the hc_post after it (G2)
static int ggml_cuda_try_fuse_moe_hc(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                     const ggml_cuda_moe_weighted_reduction_match & match) {
    if (ggml_cuda_hc_post_fusion_enabled(cuda_ctx->device) && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_cuda_moe_hc_args args;
        const int n_fused = ggml_cuda_match_moe_hc(cgraph, i, match, args);
        if (n_fused > 0) {
            if (!ggml_cuda_moe_hc_memory_ok(args)) {
                return ggml_cuda_fusion_layout_fallback("MoE reduction + hc_post", args.sum, "type, alignment or overlap");
            }
            ggml_cuda_op_moe_hc(*cuda_ctx, args);
            return n_fused;
        }
    }
    return 0;
}

static int ggml_cuda_try_fuse_sigmoid_mul_add(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    // the gate of a shared expert at decode widths: one launch for SIGMOID, the broadcast MUL and the ADD
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && node->ne[1] <= 8) {
        if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 }) &&
                ggml_cuda_op_sigmoid_mul_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            return 2;
        }
    }
    return 0;
}

static void ggml_cuda_rdna4_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    // a SwiGLU fused into the EXL3 projection after it: its inputs are read until the projection has written its output
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const int js = ggml_cuda_exl3_swiglu_consumer(cgraph, i);
        const int jg = js < 0 ? ggml_cuda_exl3_sigmoid_gate_consumer(cgraph, i) : -1;
        const int j = js >= 0 ? js : jg;
        if (j < 0) {
            continue;
        }
        const ggml_tensor * mm = cgraph->nodes[j];
        if (!ggml_cuda_exl3_gate_rows(mm)) {
            continue;
        }
        // the SwiGLU's gate and up, or the sigmoid's input and the MUL's other operand
        const ggml_tensor * inputs[2] = { cgraph->nodes[i]->src[0], cgraph->nodes[i]->src[1] };
        if (jg >= 0) {
            const ggml_tensor * mul = cgraph->nodes[i + 1];
            inputs[1] = mul->src[0] == cgraph->nodes[i] ? mul->src[1] : mul->src[0];
        }
        for (const ggml_tensor * t : inputs) {
            if (t) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), cgraph->nodes[j]);
            }
        }
    }
    // the inject projection of a hyper-connection mix in after its down projection (ggml_cuda_try_fuse_hc_down_inject).
    // The model builds it just before the combine, after the whole attention or FFN block; it only reads the normed
    // input, so it may run earlier unless a node in between writes into that input. The search ends at the next mix.
    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        const ggml_tensor * down = cgraph->nodes[i];
        if (down->op != GGML_OP_MUL_MAT || down->src[0]->ne[0] != 10240 || down->src[0]->ne[1] != 320) {
            continue;
        }
        const ggml_tensor * x_base = down->src[1]->view_src ? down->src[1]->view_src : down->src[1];
        for (int j = i + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (ggml_cuda_is_hc_down_inject(down, t)) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                break;
            }
            if ((!ggml_cuda_is_view_or_noop(t) && (t == x_base || t->view_src == x_base)) ||
                    (t->op == GGML_OP_MUL_MAT && t->src[0]->ne[0] == 10240 && t->src[0]->ne[1] == 320)) {
                break;
            }
        }
    }
}

// the MoE reduction that match found at i, grouped with the nodes moe_hc fuses; returns its new index
static int ggml_cuda_moe_hc_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                           const ggml_cuda_moe_weighted_reduction_match & match,
                                           ggml_backend_graph_optimize_params * params) {
    if (ggml_cuda_hc_post_fusion_enabled(cuda_ctx->device)) {
        i = ggml_cuda_group_moe_hc(cgraph, i, match);
        ggml_cuda_moe_hc_args args;
        const int n_fused = ggml_cuda_match_moe_hc(cgraph, i, match, args);
        if (n_fused > 0) {
            // the kernel reads its inputs until it writes the last output. For the experts the dep holds the last product
            // experts * [expert_scale *] weights, which the kernel does not compute, so that the allocator can put the
            // products in place over the experts (their only reader) rather than give them memory of their own
            // ([n_embd, n_expert_used, n_tokens], 1.6 GB at 16k rows); holding them holds the experts' memory
            ggml_tensor * until = cgraph->nodes[i + n_fused];
            const ggml_tensor * products = cgraph->nodes[i + (match.expert_scale ? 1 : 0)];
            for (const ggml_tensor * t : { products, args.expert_scale, args.weights, args.shared,
                                           args.post, args.norm_weight }) {
                if (t) { params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), until); }
            }
        }
    }
    return i;
}
