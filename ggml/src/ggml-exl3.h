#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Internal EXL3 mul1 reference codec. Rates are expressed as twice the bits per weight.
GGML_API size_t ggml_exl3_tile_size(int bits_x2);
GGML_API ggml_fp16_t ggml_exl3_mul1(uint16_t state);
// Output is one row-major 16 x 16 tile in the rotated basis, without suh/svh scales.
GGML_API bool ggml_exl3_decode_tile(const void * packed, size_t packed_bytes, int bits_x2, ggml_fp16_t dst[256]);

// LSB-first embedding ring, FP16 scale then packed symbols; no Hadamard or projection scales.
GGML_API size_t ggml_exl3_ngram_row_size(int bits, int dim);
// ExLlamaV3 1.7 token embedding rows: groups 256-wide rings (the n-gram codec), each rotated by an orthonormal Walsh-Hadamard
// transform and multiplied by its sign vector: group g = signs[g] * hadamard(decode_mul1(states) * scale), rounded to F16
// as ExLlamaV3 does; dst gets the first dst_elements values of the row (the width of the model)
GGML_API bool ggml_exl3_decode_embd_row(const void * packed, size_t packed_bytes, int bits, int groups,
                                        const ggml_fp16_t * signs, float * dst, size_t dst_elements);
GGML_API bool ggml_exl3_decode_ngram_row(const void * packed, size_t packed_bytes, int bits, int dim,
                                       const ggml_fp16_t * bias, size_t bias_elements,
                                       ggml_fp16_t * dst, size_t dst_elements);

struct ggml_exl3_matrix {
    int64_t ne0;
    int64_t ne1;
    int bits_x2;
    const void * packed;
    size_t packed_bytes;
    const ggml_fp16_t * suh;
    size_t suh_elements;
    const ggml_fp16_t * svh;
    size_t svh_elements;
};

// Reference only: contiguous FP32 [rows, ne0] -> [rows, ne1], with FP64 transforms/accumulation and no bias.
GGML_API bool ggml_exl3_mul_mat_ref(const struct ggml_exl3_matrix * matrix, int64_t rows,
                                  const float * x, size_t x_elements, float * dst, size_t dst_elements);

struct gguf_context;
struct ggml_exl3_bundle {
    struct ggml_tensor * packed;
    struct ggml_tensor * suh;
    struct ggml_tensor * svh;
    int bits_x2;
};

// The caller owns both contexts and their tensor storage. No allocation or data conversion.
GGML_API bool ggml_exl3_load_bundle(const struct gguf_context * metadata, struct ggml_context * tensors,
                                   struct ggml_exl3_bundle * bundle);
GGML_API bool ggml_exl3_op_supported(const struct ggml_tensor * op);
// Cache projections keep K order independent of physical slot placement.
// A routed projection above 8 rows whose input is the split SwiGLU of gate and up reads them itself (src[1] = gate,
// src[7] = up); gate and up stay live until it runs.
GGML_API bool ggml_exl3_set_swiglu(struct ggml_tensor * op, struct ggml_tensor * gate, struct ggml_tensor * up);
GGML_API bool ggml_exl3_set_cache_order(struct ggml_tensor * op);
// Two routed projections of the same input and routing with banks of the same shape and rate (a MoE layer's gate and up)
// as one op: the second bank in src[7..9], op param 2 set, and the output's planes ne[3] = 0 and 1 the products of a and
// b. NULL if they do not qualify (slot tables, fills and SwiGLU inputs do not). Both banks are inputs of the one node, so
// a scheduler split holds both.
GGML_API struct ggml_tensor * ggml_mul_mat_exl3_pair(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b);
GGML_API bool ggml_exl3_is_pair(const struct ggml_tensor * op);
// Cache slots anywhere in memory: an I64 table [3, n_slots] of each slot's byte addresses of its packed weights, suh and
// svh, in the layout of the base bank src[0] (a view with a row stride is allowed). Expert IDs index the table. No
// allocation; the addresses must stay valid while the op may run.
GGML_API bool ggml_exl3_set_slots(struct ggml_tensor * op, struct ggml_tensor * slots);
// Decode-only ROCm fill destinations, I64 [3, n_experts]. Zero rows disable filling. Storage is caller-owned;
// source and destination tables stay fixed through execution. CPU execution does not implement these writes.
GGML_API bool ggml_exl3_set_readthrough(struct ggml_tensor * op, struct ggml_tensor * destinations);
// Resolve current routes into a caller-owned destination table. Sources stay immutable; records are written once per layer.
GGML_API struct ggml_tensor * ggml_moe_resolve(struct ggml_context * ctx, struct ggml_tensor * ids,
        struct ggml_tensor * sources, struct ggml_tensor * ready, struct ggml_tensor * history,
        struct ggml_tensor * records, struct ggml_tensor * destinations);
GGML_API bool ggml_moe_resolve_supported(const struct ggml_tensor * op);
GGML_API bool ggml_moe_resolve_compute(struct ggml_tensor * op);
GGML_API bool ggml_exl3_compute_forward(struct ggml_tensor * op);
// Thread ith of nth computes its share of the output; results do not depend on nth.
GGML_API bool ggml_exl3_compute_forward_part(struct ggml_tensor * op, int ith, int nth);

struct ggml_backend;

// Internal byte-copy plan. Sources and destinations stay valid until the copy backend completes.
struct ggml_exl3_stream_copy {
    const void * src;
    void * dst;
    uint32_t vectors;
    uint32_t reserved;
};

struct ggml_exl3_stream_group {
    size_t first;
    uint32_t count;
    uint32_t vectors;
    const void * aux_src[2];
    struct ggml_tensor * aux_dst[2];
};

typedef bool (*ggml_exl3_stream_upload_t)(struct ggml_backend * backend, const struct ggml_tensor * table,
        const struct ggml_exl3_stream_group * group, int blocks);

#ifdef __cplusplus
}
#endif
