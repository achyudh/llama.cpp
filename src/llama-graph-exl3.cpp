#include "llama-graph.h"

#include "llama-env-settings.h"
#include "llama-exl3-runtime.h"
#include "llama-model.h"

#include "ggml-exl3.h"

#include <stdexcept>

// EXL3 projections: packed weights with their two F16 scale vectors behind GGML_OP_MUL_MAT_EXL3 (see llama_model::exl3)

ggml_tensor * llm_graph_context::build_exl3_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    const auto & b = model.exl3.at(w);

    ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
    const int64_t rows = cur->ne[1]*cur->ne[2]*cur->ne[3];
    x = ggml_reshape_2d(ctx0, x, cur->ne[0], rows);

    // the GDN projections of an EXL3 checkpoint keep the source's interleaved value heads; the graph uses them tiled
    const int64_t nk = hparams.ssm_n_group, nv = hparams.ssm_dt_rank, hd = hparams.ssm_d_state;
    const bool reorder_heads = b.gdn && !b.tiled && nk != nv;
    auto reorder = [&](ggml_tensor * t, bool to_tiled) {
        t = ggml_reshape_4d(ctx0, t, hd, to_tiled ? nv/nk : nk, to_tiled ? nk : nv/nk, rows);
        t = ggml_cont(ctx0, ggml_permute(ctx0, t, 0, 2, 1, 3));
        return ggml_reshape_2d(ctx0, t, hd*nv, rows);
    };

    if (reorder_heads && b.tensor == LLM_TENSOR_SSM_OUT) {
        x = reorder(x, false);
    }
    if (x->type != GGML_TYPE_F32) {
        x = ggml_cast(ctx0, x, GGML_TYPE_F32);
    }

    ggml_tensor * res = ggml_mul_mat_exl3(ctx0, w, b.suh, b.svh, x, nullptr, b.bits_x2);
    if (!res) {
        throw std::runtime_error("invalid EXL3 projection graph");
    }

    if (reorder_heads && b.tensor == LLM_TENSOR_ATTN_GATE) {
        res = reorder(res, true);
    } else if (reorder_heads && b.tensor == LLM_TENSOR_ATTN_QKV) {
        const int64_t qk = 2*nk*hd;
        ggml_tensor * qk_rows = ggml_view_2d(ctx0, res, qk,    rows, res->nb[1], 0);
        ggml_tensor * v_rows  = ggml_view_2d(ctx0, res, nv*hd, rows, res->nb[1], qk*sizeof(float));
        res = ggml_concat(ctx0, ggml_cont(ctx0, qk_rows), reorder(ggml_cont(ctx0, v_rows), true), 0);
    }

    return ggml_reshape_4d(ctx0, res, b.svh->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

ggml_tensor * llm_graph_context::build_exl3_mm_id(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * ids,
          ggml_tensor * slots) const {
    // EXL3 weights carry their scales in the trellis
    GGML_ASSERT(get_weight_scale(w) == nullptr && get_input_scale(w) == nullptr);
    if (slots != nullptr) {
        GGML_ASSERT(exl3 != nullptr);
        return exl3->build_mm_id(*this, w, cur, slots);
    }

    const auto & b = model.exl3.at(w);

    ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
    if (x->type != GGML_TYPE_F32) {
        x = ggml_cast(ctx0, x, GGML_TYPE_F32);
    }
    ids = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids);

    ggml_tensor * res = ggml_mul_mat_exl3(ctx0, w, b.suh, b.svh, x, ids, b.bits_x2);
    if (!res) {
        throw std::runtime_error("invalid EXL3 expert graph");
    }
    return res;
}

// The scheduler splits the graph at each node's expert copies, so gate and up reach the backend together only as one
// node holding both banks (ggml_mul_mat_exl3_pair). Without slot tables only, as the routed GEMM above 8 rows runs it.
void llm_graph_context::build_exl3_pair(ggml_tensor *& gate, ggml_tensor *& up, int il) const {
    if (!llama_get_env_settings().exl3_routed_pair || gate->op != GGML_OP_MUL_MAT_EXL3 || up->op != GGML_OP_MUL_MAT_EXL3 ||
            gate->ne[2] <= 8) {
        return;
    }
    ggml_tensor * pair = ggml_mul_mat_exl3_pair(ctx0, gate, up);
    if (!pair) {
        return;
    }
    cb(pair, "ffn_moe_gate_up", il);
    gate = ggml_view_3d(ctx0, pair, pair->ne[0], pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], 0);
    up   = ggml_view_3d(ctx0, pair, pair->ne[0], pair->ne[1], pair->ne[2], pair->nb[1], pair->nb[2], pair->nb[3]);
    cb(gate, "ffn_moe_gate", il);
    cb(up, "ffn_moe_up", il);
}
