// EXL3 packing, permutation and mul1 codebook adapted from ExLlamaV3.
// Copyright (c) 2025 Turboderp
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "ggml-exl3.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "ggml-moe-resolve.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

bool ggml_moe_resolve_supported(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MOE_RESOLVE || op->type != GGML_TYPE_I64 || op->ne[0] != 9 ||
            op->ne[1] < 1 || op->ne[1] > 512 || ggml_n_dims(op) > 2 || !ggml_is_contiguous(op)) { return false; }
    for (int i = 0; i < 6; ++i) {
        if (!op->src[i] || !ggml_is_contiguous(op->src[i])) { return false; }
    }
    const struct ggml_tensor * ids = op->src[0], * ready = op->src[2], * history = op->src[3], * records = op->src[4];
    const struct ggml_tensor * source_root = op->src[1]->view_src ? op->src[1]->view_src : op->src[1];
    const struct ggml_tensor * dest_root = op->view_src ? op->view_src : op;
    if (source_root == dest_root && op->src[1]->view_offs < op->view_offs + ggml_nbytes(op) &&
            op->view_offs < op->src[1]->view_offs + ggml_nbytes(op->src[1])) { return false; }
    return ids->type == GGML_TYPE_I32 && ids->ne[0] >= 1 && ids->ne[0] <= 10 && ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
        ids->ne[2] == 1 && ids->ne[3] == 1 && op->src[1]->type == GGML_TYPE_I64 && ggml_are_same_shape(op, op->src[1]) &&
        ready->type == GGML_TYPE_I64 && ready->ne[0] == 10 && ready->ne[1] == GGML_MOE_RESOLVE_MAX_IDS + 1 && ggml_n_dims(ready) <= 2 &&
        history->type == GGML_TYPE_I64 && history->ne[0] == 3 && history->ne[1] == op->ne[1] && ggml_n_dims(history) <= 2 &&
        records->type == GGML_TYPE_I32 && ggml_nelements(records) == GGML_MOE_RESOLVE_RECORDS &&
        op->src[5]->type == GGML_TYPE_I64 && ggml_are_same_shape(op, op->src[5]);
}

struct ggml_tensor * ggml_moe_resolve(struct ggml_context * ctx, struct ggml_tensor * ids,
        struct ggml_tensor * sources, struct ggml_tensor * ready, struct ggml_tensor * history,
        struct ggml_tensor * records, struct ggml_tensor * destinations) {
    if (!ctx || !destinations) { return NULL; }
    struct ggml_tensor * op = ggml_view_tensor(ctx, destinations);
    op->op = GGML_OP_MOE_RESOLVE;
    op->src[0] = ids; op->src[1] = sources; op->src[2] = ready;
    op->src[3] = history; op->src[4] = records; op->src[5] = destinations;
    return ggml_moe_resolve_supported(op) ? op : NULL;
}

bool ggml_moe_resolve_compute(struct ggml_tensor * op) {
    if (!ggml_moe_resolve_supported(op)) { return false; }
    const int32_t * ids = op->src[0]->data;
    const int64_t * ready = op->src[2]->data, * history = op->src[3]->data;
    int32_t * records = op->src[4]->data;
    int64_t * dst = op->data;
    memset(dst, 0, ggml_nbytes(op));
    for (int i = 0; i < GGML_MOE_RESOLVE_RECORDS; ++i) { records[i] = -1; }
    memcpy(records, ids, ggml_nbytes(op->src[0]));
    memcpy(records + 161, ready + 2, 2*sizeof(int64_t));
    memset(records + 165, 0, sizeof(int64_t));
    records[160] = ready[0] < 0 || ready[0] > GGML_MOE_RESOLVE_MAX_IDS || (ready[1] != 0 && ready[1] != 8) ? 1 :
        ggml_moe_resolve_select(ids, ggml_nelements(op->src[0]), op->ne[1], history, ready[0], ready[1], records + 80);
    if (records[160]) { return true; }
    for (int i = 0; i < ready[0]; ++i) {
        if (records[80+i] >= 0) { memcpy(dst + 9*records[80+i], ready + 10*(i+1), 9*sizeof(int64_t)); }
    }
    return true;
}

size_t ggml_exl3_tile_size(int bits_x2) {
    if (bits_x2 < 2 || bits_x2 > 16 || ((bits_x2 & 1) && bits_x2 > 7)) {
        return 0;
    }
    return 16 * bits_x2;
}

ggml_fp16_t ggml_exl3_mul1(uint16_t state) {
    const uint32_t product = (uint32_t) state * UINT32_C(0x83dcd12d);
    const int sum = (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + (product >> 24);
    const float scale = ggml_fp16_to_fp32(0x1eee);
    const float bias  = ggml_fp16_to_fp32(0xc931);
    return ggml_fp32_to_fp16(fmaf(1024.0f + sum, scale, bias));
}

size_t ggml_exl3_ngram_row_size(int bits, int dim) {
    return bits >= 1 && bits <= 8 && dim >= 16 && dim <= 256 && dim % 16 == 0 ? 2 + dim * bits / 8 : 0;
}

bool ggml_exl3_decode_ngram_row(const void * packed, size_t packed_bytes, int bits, int dim,
                               const ggml_fp16_t * bias, size_t bias_elements,
                               ggml_fp16_t * dst, size_t dst_elements) {
    const size_t bytes = ggml_exl3_ngram_row_size(bits, dim);
    if (!packed || !dst || !bytes || packed_bytes != bytes || dst_elements != (size_t) dim ||
        !bias || bias_elements != (size_t) dim) {
        return false;
    }
    const uint8_t * src = packed;
    const float scale = ggml_fp16_to_fp32((ggml_fp16_t) (src[0] | (src[1] << 8)));
    for (int i = 0; i < dim; ++i) {
        uint16_t state = 0;
        if (bits == 8) {
            state = src[2+i] | (src[2+(i+dim-1)%dim] << 8);
        } else {
            for (int m = 0; m < 16; ++m) {
                const int pos = (i - m / bits + dim) % dim;
                const int bit = pos * bits + m % bits;
                state |= ((src[2 + bit / 8] >> (bit & 7)) & 1) << m;
            }
        }
        const float value = ggml_fp16_to_fp32(ggml_exl3_mul1(state));
        dst[i] = ggml_fp32_to_fp16(fmaf(value, scale, ggml_fp16_to_fp32(bias[i])));
    }
    return true;
}

bool ggml_exl3_decode_embd_row(const void * packed, size_t packed_bytes, int bits, int groups,
                               const ggml_fp16_t * signs, float * dst, size_t dst_elements) {
    enum { dim = 256 };
    const size_t group_bytes = ggml_exl3_ngram_row_size(bits, dim);
    if (!packed || !signs || !dst || !group_bytes || groups <= 0 || packed_bytes != group_bytes * (size_t) groups ||
        dst_elements == 0 || dst_elements > (size_t) groups * dim) {
        return false;
    }
    float v[dim];
    for (int g = 0; g < groups && (size_t) g * dim < dst_elements; ++g) {
        const uint8_t * src = (const uint8_t *) packed + group_bytes * (size_t) g;
        const float scale = ggml_fp16_to_fp32((ggml_fp16_t) (src[0] | (src[1] << 8)));
        for (int i = 0; i < dim; ++i) {
            uint16_t state = 0;
            if (bits == 8) {
                state = src[2+i] | (src[2+(i+dim-1)%dim] << 8);
            } else {
                for (int m = 0; m < 16; ++m) {
                    const int pos = (i - m / bits + dim) % dim;
                    const int bit = pos * bits + m % bits;
                    state |= ((src[2 + bit / 8] >> (bit & 7)) & 1) << m;
                }
            }
            v[i] = ggml_fp16_to_fp32(ggml_exl3_mul1(state)) * scale;
        }
        // in-place butterflies over pairs (j, j + h) of each 2h block, as ExLlamaV3's hadamard_rotate
        for (int h = 1; h < dim; h *= 2) {
            for (int b = 0; b < dim; b += 2 * h) {
                for (int j = b; j < b + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        const size_t n = dst_elements - (size_t) g * dim < (size_t) dim ? dst_elements - (size_t) g * dim : (size_t) dim;
        for (size_t i = 0; i < n; ++i) {
            const float x = v[i] * (1.0f / 16.0f) * ggml_fp16_to_fp32(signs[(size_t) g * dim + i]);
            dst[(size_t) g * dim + i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
        }
    }
    return true;
}

static uint32_t ggml_exl3_load_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

bool ggml_exl3_decode_tile(const void * packed, size_t packed_bytes, int bits_x2, ggml_fp16_t dst[256]) {
    const size_t size = ggml_exl3_tile_size(bits_x2);
    if (!packed || !dst || !size || packed_bytes != size) {
        return false;
    }

    const uint8_t * bytes = packed;
    const int ring_bits = (int) size * 8;
    const int words = (int) size / 4;
    int end = 0;
    for (int i = 0; i < 256; ++i) {
        end += bits_x2 / 2 + ((bits_x2 & 1) && (i & 1));
        const int start = (end + ring_bits - 16) % ring_bits;
        const int word = start / 32;
        const uint32_t a = ggml_exl3_load_u32(bytes + 4 * word);
        const uint32_t b = ggml_exl3_load_u32(bytes + 4 * ((word + 1) % words));
        const uint16_t state = (uint16_t) ((((uint64_t) a << 32) | b) >> (48 - (start & 31)));

        const int lane = i / 8;
        const int j = i & 7;
        const int row = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
        const int col = lane / 4 + ((j & 4) ? 8 : 0);
        dst[row * 16 + col] = ggml_exl3_mul1(state);
    }
    return true;
}

static bool ggml_exl3_mul_size(size_t a, size_t b, size_t * result) {
    if (a && b > SIZE_MAX / a) {
        return false;
    }
    *result = a * b;
    return true;
}

static void ggml_exl3_had_128(double * x) {
    for (int step = 1; step < 128; step *= 2) {
        for (int base = 0; base < 128; base += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const double a = x[base + j];
                const double b = x[base + j + step];
                x[base + j] = a + b;
                x[base + j + step] = a - b;
            }
        }
    }
    for (int j = 0; j < 128; ++j) {
        x[j] *= 0.08838834764831844055;
    }
}

// Output columns [c0, c1) of the reference product, in 128-column Hadamard blocks. Every output element accumulates in
// the same order as the full product, so any column partition reproduces it bit for bit.
static bool ggml_exl3_mul_mat_cols(const struct ggml_exl3_matrix * matrix, int64_t rows,
                                   const float * x, size_t x_elements, float * dst, size_t dst_elements,
                                   size_t c0, size_t c1) {
    if (!matrix || !x || !dst || !matrix->packed || !matrix->suh || !matrix->svh ||
        matrix->ne0 <= 0 || matrix->ne1 <= 0 || rows <= 0 || matrix->ne0 % 128 || matrix->ne1 % 128 ||
        (uint64_t) matrix->ne0 > SIZE_MAX || (uint64_t) matrix->ne1 > SIZE_MAX || (uint64_t) rows > SIZE_MAX ||
        c0 % 128 || c1 % 128 || c0 >= c1 || c1 > (uint64_t) matrix->ne1) {
        return false;
    }
    const size_t k = (size_t) matrix->ne0;
    const size_t n = (size_t) matrix->ne1;
    const size_t m = (size_t) rows;
    const size_t width = c1 - c0;
    const size_t tile_size = ggml_exl3_tile_size(matrix->bits_x2);
    size_t tiles, packed_bytes, nx, ny, x_bytes, y_bytes;
    if (!tile_size || !ggml_exl3_mul_size(k / 16, n / 16, &tiles) ||
        !ggml_exl3_mul_size(tiles, tile_size, &packed_bytes) || matrix->packed_bytes != packed_bytes ||
        matrix->suh_elements != k || matrix->svh_elements != n ||
        !ggml_exl3_mul_size(m, k, &nx) || !ggml_exl3_mul_size(m, n, &ny) ||
        x_elements != nx || dst_elements != ny ||
        !ggml_exl3_mul_size(nx, sizeof(double), &x_bytes) || !ggml_exl3_mul_size(m, width, &ny) ||
        !ggml_exl3_mul_size(ny, sizeof(double), &y_bytes)) {
        return false;
    }
    double * xh = malloc(x_bytes);
    double * yh = calloc(1, y_bytes);
    if (!xh || !yh) {
        free(xh);
        free(yh);
        return false;
    }
    for (size_t r = 0; r < m; ++r) {
        for (size_t i = 0; i < k; ++i) {
            xh[r * k + i] = (double) x[r * k + i] * (double) ggml_fp16_to_fp32(matrix->suh[i]);
        }
        for (size_t i = 0; i < k; i += 128) {
            ggml_exl3_had_128(xh + r * k + i);
        }
    }
    ggml_fp16_t tile[256];
    for (size_t ki = 0; ki < k; ki += 16) {
        for (size_t ni = c0; ni < c1; ni += 16) {
            const size_t offset = (ki / 16 * (n / 16) + ni / 16) * tile_size;
            if (!ggml_exl3_decode_tile((const uint8_t *) matrix->packed + offset, tile_size, matrix->bits_x2, tile)) {
                free(xh);
                free(yh);
                return false;
            }
            for (size_t i = 0; i < 16; ++i) {
                for (size_t j = 0; j < 16; ++j) {
                    const double w = ggml_fp16_to_fp32(tile[i * 16 + j]);
                    for (size_t r = 0; r < m; ++r) {
                        yh[r * width + ni - c0 + j] += xh[r * k + ki + i] * w;
                    }
                }
            }
        }
    }
    for (size_t r = 0; r < m; ++r) {
        for (size_t j = 0; j < width; j += 128) {
            ggml_exl3_had_128(yh + r * width + j);
        }
        for (size_t j = 0; j < width; ++j) {
            dst[r * n + c0 + j] = (float) (yh[r * width + j] * (double) ggml_fp16_to_fp32(matrix->svh[c0 + j]));
        }
    }
    free(xh);
    free(yh);
    return true;
}

bool ggml_exl3_mul_mat_ref(const struct ggml_exl3_matrix * matrix, int64_t rows,
                          const float * x, size_t x_elements, float * dst, size_t dst_elements) {
    return matrix && matrix->ne1 > 0 &&
        ggml_exl3_mul_mat_cols(matrix, rows, x, x_elements, dst, dst_elements, 0, (size_t) matrix->ne1);
}

static bool ggml_exl3_bank_valid(const struct ggml_tensor * packed, const struct ggml_tensor * suh,
                                 const struct ggml_tensor * svh, int bits_x2) {
    const uint16_t little_endian = 1;
    // GGUF I16 storage is native-endian in memory; the reference codec consumes little-endian bytes.
    if (*(const uint8_t *) &little_endian != 1) { return false; }
    if (!packed || !suh || !svh || packed->type != GGML_TYPE_I16 ||
        suh->type != GGML_TYPE_F16 || svh->type != GGML_TYPE_F16 ||
        !ggml_is_contiguous(packed) || !ggml_is_contiguous(suh) || !ggml_is_contiguous(svh) ||
        packed->ne[1] != 1 || packed->ne[3] != 1 || packed->ne[2] <= 0 ||
        suh->ne[3] != 1 || svh->ne[3] != 1 ||
        suh->ne[0] <= 0 || svh->ne[0] <= 0 || suh->ne[0] % 128 || svh->ne[0] % 128 ||
        !((suh->ne[1] == packed->ne[2] && suh->ne[2] == 1) || (suh->ne[1] == 1 && suh->ne[2] == packed->ne[2])) ||
        !((svh->ne[1] == packed->ne[2] && svh->ne[2] == 1) || (svh->ne[1] == 1 && svh->ne[2] == packed->ne[2]))) {
        return false;
    }
    const size_t tile_size = ggml_exl3_tile_size(bits_x2);
    size_t count, bytes, all_bytes;
    return tile_size && ggml_exl3_mul_size(suh->ne[0] / 16, svh->ne[0] / 16, &count) &&
        ggml_exl3_mul_size(count, tile_size, &bytes) && bytes / 2 == (uint64_t) packed->ne[0] &&
        ggml_exl3_mul_size(bytes, packed->ne[2], &all_bytes) && all_bytes <= INT64_MAX;
}

static bool ggml_exl3_inputs_valid(const struct ggml_tensor * packed, const struct ggml_tensor * suh,
                                   const struct ggml_tensor * svh, const struct ggml_tensor * x,
                                   const struct ggml_tensor * ids, int bits_x2) {
    if (!ggml_exl3_bank_valid(packed, suh, svh, bits_x2) || !x || x->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || x->ne[0] != suh->ne[0] || x->ne[3] != 1) {
        return false;
    }
    // Empty batches are valid, as for other matrix operations: a layer may have no output rows.
    size_t rows, elements, bytes, input_rows;
    if (x->ne[1] < 0 || x->ne[2] < 0 ||
        !ggml_exl3_mul_size(x->ne[1], x->ne[2], &input_rows) ||
        !ggml_exl3_mul_size(input_rows, x->ne[0], &elements) ||
        !ggml_exl3_mul_size(elements, sizeof(float), &bytes) || bytes > INT64_MAX) {
        return false;
    }
    if (ids) {
        if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || ids->ne[0] <= 0 || ids->ne[1] < 0 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->ne[1] != x->ne[2] || x->ne[1] <= 0 || ids->ne[0] % x->ne[1] ||
            !ggml_exl3_mul_size(ids->ne[0], ids->ne[1], &rows)) {
            return false;
        }
    } else {
        if (packed->ne[2] != 1 || x->ne[2] != 1) {
            return false;
        }
        rows = x->ne[1];
    }
    return ggml_exl3_mul_size(rows, svh->ne[0], &elements) &&
        ggml_exl3_mul_size(elements, sizeof(float), &bytes) && bytes <= INT64_MAX;
}

struct ggml_tensor * ggml_mul_mat_exl3(struct ggml_context * ctx, struct ggml_tensor * packed,
                                      struct ggml_tensor * suh, struct ggml_tensor * svh,
                                      struct ggml_tensor * x, struct ggml_tensor * ids, int bits_x2) {
    if (!ctx || !ggml_exl3_inputs_valid(packed, suh, svh, x, ids, bits_x2)) {
        return NULL;
    }
    const int64_t ne[3] = {svh->ne[0], ids ? ids->ne[0] : x->ne[1], ids ? ids->ne[1] : 1};
    struct ggml_tensor * out = ggml_new_tensor(ctx, GGML_TYPE_F32, 3, ne);
    out->op = GGML_OP_MUL_MAT_EXL3;
    out->src[0] = packed;
    out->src[1] = x;
    out->src[2] = suh;
    out->src[3] = svh;
    out->src[4] = ids;
    ggml_set_op_params_i32(out, 0, bits_x2);
    return out;
}

static bool ggml_exl3_slots_valid(const struct ggml_tensor * slots) {
    return slots->type == GGML_TYPE_I64 && slots->ne[0] == 3 && slots->ne[1] >= 1 && slots->ne[1] <= INT32_MAX &&
        slots->ne[2] == 1 && slots->ne[3] == 1 && slots->nb[0] == sizeof(int64_t) &&
        slots->nb[1] % sizeof(int64_t) == 0 && slots->nb[1] >= 3*sizeof(int64_t);
}

// the rates whose fills while decoding have a device kernel: K3.5/K4 and K5..K8
static bool ggml_exl3_readthrough_rate(int bits_x2) {
    return bits_x2 == 7 || bits_x2 == 8 || bits_x2 == 10 || bits_x2 == 12 || bits_x2 == 14 || bits_x2 == 16;
}

bool ggml_exl3_is_pair(const struct ggml_tensor * op) {
    return op && op->op == GGML_OP_MUL_MAT_EXL3 && ggml_get_op_params_i32(op, 2) == 1;
}

bool ggml_exl3_op_supported(const struct ggml_tensor * op) {
    // a pair (ggml_mul_mat_exl3_pair): src[7..9] a second bank of the first's shape and rate, routed, no slot tables
    const bool pair = ggml_exl3_is_pair(op);
    if (pair && (!op->src[4] || op->src[5] || op->src[6] || !op->src[7] || !op->src[8] || !op->src[9] ||
            !ggml_exl3_bank_valid(op->src[7], op->src[8], op->src[9], ggml_get_op_params_i32(op, 0)) ||
            !ggml_are_same_shape(op->src[7], op->src[0]) || !ggml_are_same_shape(op->src[8], op->src[2]) ||
            !ggml_are_same_shape(op->src[9], op->src[3]))) {
        return false;
    }
    // src[7]: the up input of a SwiGLU input, gate in src[1] (ggml_exl3_set_swiglu)
    if (op && !pair && op->src[7] && (!op->src[1] || !op->src[4] || op->ne[2] <= 8 || op->src[7]->type != GGML_TYPE_F32 ||
            op->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[1]) || !ggml_is_contiguous(op->src[7]) ||
            !ggml_are_same_shape(op->src[1], op->src[7]))) {
        return false;
    }
    if (op && (op->src[5] || op->src[6])) {
        if (!op->src[0] || !op->src[2] || !op->src[3] || !op->src[4] || !op->src[5] ||
            !ggml_exl3_slots_valid(op->src[5])) {
            return false;
        }
        if (op->src[6] && (!ggml_exl3_slots_valid(op->src[6]) || op->src[6]->nb[1]/sizeof(int64_t) > INT32_MAX ||
                op->src[6]->ne[1] != op->src[5]->ne[1] ||
                op->ne[2] > 8 || ggml_get_op_params_i32(op, 1) != 1 ||
                !ggml_exl3_readthrough_rate(ggml_get_op_params_i32(op, 0)))) {
            return false;
        }
    }
    return op && op->op == GGML_OP_MUL_MAT_EXL3 &&
        (ggml_get_op_params_i32(op, 1) == 0 || ggml_get_op_params_i32(op, 1) == 1) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        ggml_exl3_inputs_valid(op->src[0], op->src[2], op->src[3], op->src[1], op->src[4], ggml_get_op_params_i32(op, 0)) &&
        op->ne[0] == op->src[3]->ne[0] && op->ne[1] == (op->src[4] ? op->src[4]->ne[0] : op->src[1]->ne[1]) &&
        op->ne[2] == (op->src[4] ? op->src[4]->ne[1] : 1) && op->ne[3] == (pair ? 2 : 1);
}

struct ggml_tensor * ggml_mul_mat_exl3_pair(struct ggml_context * ctx, struct ggml_tensor * a, struct ggml_tensor * b) {
    if (!ctx || !ggml_exl3_op_supported(a) || !ggml_exl3_op_supported(b) || ggml_exl3_is_pair(a) || ggml_exl3_is_pair(b) ||
            !a->src[4] || a->src[1] != b->src[1] || a->src[4] != b->src[4] ||
            a->src[5] || b->src[5] || a->src[6] || b->src[6] || a->src[7] || b->src[7] || !ggml_are_same_shape(a, b) ||
            !ggml_are_same_shape(a->src[0], b->src[0]) || !ggml_are_same_shape(a->src[2], b->src[2]) ||
            !ggml_are_same_shape(a->src[3], b->src[3]) || ggml_get_op_params_i32(a, 0) != ggml_get_op_params_i32(b, 0) ||
            ggml_get_op_params_i32(a, 1) != ggml_get_op_params_i32(b, 1)) {
        return NULL;
    }
    const int64_t ne[4] = {a->ne[0], a->ne[1], a->ne[2], 2};
    struct ggml_tensor * out = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    out->op = GGML_OP_MUL_MAT_EXL3;
    for (int i = 0; i < 5; ++i) {
        out->src[i] = a->src[i];
    }
    out->src[7] = b->src[0];
    out->src[8] = b->src[2];
    out->src[9] = b->src[3];
    ggml_set_op_params_i32(out, 0, ggml_get_op_params_i32(a, 0));
    ggml_set_op_params_i32(out, 1, ggml_get_op_params_i32(a, 1));
    ggml_set_op_params_i32(out, 2, 1);
    return out;
}

bool ggml_exl3_set_swiglu(struct ggml_tensor * op, struct ggml_tensor * gate, struct ggml_tensor * up) {
    if (!ggml_exl3_op_supported(op) || !op->src[4] || op->ne[2] <= 8 || op->src[7] || !gate || !up ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) ||
            !ggml_are_same_shape(gate, op->src[1]) || !ggml_are_same_shape(up, gate)) {
        return false;
    }
    op->src[1] = gate;
    op->src[7] = up;
    return true;
}

bool ggml_exl3_set_cache_order(struct ggml_tensor * op) {
    if (!ggml_exl3_op_supported(op) || !op->src[4]) { return false; }
    ggml_set_op_params_i32(op, 1, 1);
    return true;
}

bool ggml_exl3_set_slots(struct ggml_tensor * op, struct ggml_tensor * slots) {
    if (!ggml_exl3_op_supported(op) || !op->src[4] || op->src[5] || !slots || slots->type != GGML_TYPE_I64 ||
        slots->ne[0] != 3 || slots->ne[1] < 1 || slots->ne[1] > INT32_MAX || slots->ne[2] != 1 || slots->ne[3] != 1 ||
        slots->nb[0] != sizeof(int64_t) || slots->nb[1] % sizeof(int64_t) || slots->nb[1] < 3*sizeof(int64_t)) {
        return false;
    }
    op->src[5] = slots;
    return true;
}

bool ggml_exl3_set_readthrough(struct ggml_tensor * op, struct ggml_tensor * destinations) {
    if (!ggml_exl3_op_supported(op) || !op->src[5] || op->src[6] || !destinations ||
            !ggml_exl3_slots_valid(destinations) || destinations->nb[1]/sizeof(int64_t) > INT32_MAX ||
            destinations->ne[1] != op->src[5]->ne[1] || op->ne[2] > 8 ||
            ggml_get_op_params_i32(op, 1) != 1 ||
            !ggml_exl3_readthrough_rate(ggml_get_op_params_i32(op, 0))) {
        return false;
    }
    op->src[6] = destinations;
    return true;
}

bool ggml_exl3_compute_forward_part(struct ggml_tensor * op, int ith, int nth) {
    if (!ggml_exl3_op_supported(op) || op->src[6] || ith < 0 || nth <= 0 || ith >= nth) {
        return false;
    }
    if (ggml_exl3_is_pair(op)) {
        // the two projections into the output's planes
        struct ggml_tensor first = *op, second = *op;
        first.ne[3] = second.ne[3] = 1;
        ggml_set_op_params_i32(&first, 2, 0);
        ggml_set_op_params_i32(&second, 2, 0);
        second.src[0] = op->src[7];
        second.src[2] = op->src[8];
        second.src[3] = op->src[9];
        second.data = op->data ? (char *) op->data + op->nb[3] : NULL;
        first.src[7] = first.src[8] = first.src[9] = second.src[7] = second.src[8] = second.src[9] = NULL;
        return ggml_exl3_compute_forward_part(&first, ith, nth) && ggml_exl3_compute_forward_part(&second, ith, nth);
    }
    if (ggml_is_empty(op)) {
        return true;
    }
    if (!op->data) {
        return false;
    }
    for (int i = 0; i < 8; ++i) {
        if (op->src[i] && !op->src[i]->data) {
            return false;
        }
    }
    const struct ggml_tensor * p = op->src[0], * x = op->src[1], * su = op->src[2], * sv = op->src[3], * ids = op->src[4];
    struct ggml_exl3_matrix matrix = {su->ne[0], sv->ne[0], ggml_get_op_params_i32(op, 0),
        p->data, p->nb[2], su->data, su->ne[0], sv->data, sv->ne[0]};
    // Threads take contiguous ranges of 128-column blocks (dense) or of (expert, block) items (routed).
    const size_t blocks = (size_t) matrix.ne1 / 128;
    if (!ids) {
        const size_t b0 = blocks * ith / nth, b1 = blocks * (ith + 1) / nth;
        return b0 == b1 || ggml_exl3_mul_mat_cols(&matrix, x->ne[1], x->data, ggml_nelements(x), op->data,
            ggml_nelements(op), b0 * 128, b1 * 128);
    }
    const int32_t * selected = ids->data;
    const size_t slots = ids->ne[0], total = (size_t) ids->ne[0] * ids->ne[1];
    const struct ggml_tensor * table = op->src[5];
    const int64_t experts = table ? table->ne[1] : p->ne[2];
    for (size_t i = 0; i < total; ++i) {
        if (selected[i] < 0 || selected[i] >= experts) {
            return false;
        }
    }
    size_t * counts = calloc((size_t) experts, sizeof(size_t));
    if (!counts) { return false; }
    size_t active = 0;
    for (size_t i = 0; i < total; ++i) { active += counts[selected[i]]++ == 0; }
    const size_t items = active * blocks, t0 = items * ith / nth, t1 = items * (ith + 1) / nth;
    if (t0 == t1) { free(counts); return true; }
    bool ok = true;
    size_t item = 0;
    for (int64_t expert = 0; ok && expert < experts && item < t1; ++expert) {
        const size_t count = counts[expert];
        if (!count) { continue; }
        const size_t first = item;
        item += blocks;
        if (item <= t0) { continue; }
        const size_t b0 = (t0 > first ? t0 - first : 0), b1 = (t1 < item ? t1 - first : blocks);
        if (b0 == b1) { continue; }
        size_t nx, ny, bx, by;
        if (!ggml_exl3_mul_size(count, matrix.ne0, &nx) || !ggml_exl3_mul_size(count, matrix.ne1, &ny) ||
            !ggml_exl3_mul_size(nx, sizeof(float), &bx) || !ggml_exl3_mul_size(ny, sizeof(float), &by)) {
            ok = false;
            break;
        }
        float * gathered = malloc(bx), * result = malloc(by);
        if (!gathered || !result) { free(gathered); free(result); ok = false; break; }
        size_t row = 0;
        for (size_t i = 0; i < total; ++i) {
            if (selected[i] != expert) { continue; }
            const size_t input = i / slots * x->ne[1] + i % slots % x->ne[1];
            float * dst = gathered + row++ * matrix.ne0;
            const float * gate = (const float *) x->data + input * matrix.ne0;
            if (op->src[7]) {
                const float * up = (const float *) op->src[7]->data + input * matrix.ne0;
                for (int64_t j = 0; j < matrix.ne0; ++j) { dst[j] = (gate[j] / (1.0f + expf(-gate[j]))) * up[j]; }
            } else {
                memcpy(dst, gate, matrix.ne0 * sizeof(float));
            }
        }
        if (table) {
            const int64_t * slot = (const int64_t *) ((const char *) table->data + expert * table->nb[1]);
            matrix.packed = (const void *) (intptr_t) slot[0];
            matrix.suh = (const ggml_fp16_t *) (intptr_t) slot[1];
            matrix.svh = (const ggml_fp16_t *) (intptr_t) slot[2];
        } else {
            matrix.packed = (const uint8_t *) p->data + expert * p->nb[2];
            matrix.suh = (const ggml_fp16_t *) su->data + expert * matrix.ne0;
            matrix.svh = (const ggml_fp16_t *) sv->data + expert * matrix.ne1;
        }
        ok = ggml_exl3_mul_mat_cols(&matrix, count, gathered, nx, result, ny, b0 * 128, b1 * 128);
        if (ok) {
            row = 0;
            for (size_t i = 0; i < total; ++i) {
                if (selected[i] == expert) {
                    memcpy((float *) op->data + i * matrix.ne1 + b0 * 128, result + row++ * matrix.ne1 + b0 * 128,
                           (b1 - b0) * 128 * sizeof(float));
                }
            }
        }
        free(gathered);
        free(result);
    }
    free(counts);
    return ok;
}

bool ggml_exl3_compute_forward(struct ggml_tensor * op) {
    return ggml_exl3_compute_forward_part(op, 0, 1);
}

static int64_t ggml_exl3_key(const struct gguf_context * ctx, const char * key, enum gguf_type type) {
    const int64_t id = gguf_find_key(ctx, key);
    return id >= 0 && gguf_get_kv_type(ctx, id) == type ? id : -1;
}

bool ggml_exl3_load_bundle(const struct gguf_context * metadata, struct ggml_context * tensors,
                          struct ggml_exl3_bundle * bundle) {
    if (!metadata || !tensors || !bundle || gguf_get_n_tensors(metadata) != 3) { return false; }
    const int64_t arch = ggml_exl3_key(metadata, "general.architecture", GGUF_TYPE_STRING);
    const int64_t version = ggml_exl3_key(metadata, "exl3.version", GGUF_TYPE_UINT32);
    const int64_t codebook = ggml_exl3_key(metadata, "exl3.codebook", GGUF_TYPE_STRING);
    const int64_t rate = ggml_exl3_key(metadata, "exl3.bits_x2", GGUF_TYPE_UINT32);
    const int64_t k = ggml_exl3_key(metadata, "exl3.input_features", GGUF_TYPE_UINT64);
    const int64_t n = ggml_exl3_key(metadata, "exl3.output_features", GGUF_TYPE_UINT64);
    const int64_t e = ggml_exl3_key(metadata, "exl3.expert_count", GGUF_TYPE_UINT32);
    if (arch < 0 || version < 0 || codebook < 0 || rate < 0 || k < 0 || n < 0 || e < 0 ||
        strcmp(gguf_get_val_str(metadata, arch), "exl3_projection") || gguf_get_val_u32(metadata, version) != 1 ||
        strcmp(gguf_get_val_str(metadata, codebook), "mul1") || gguf_get_val_u32(metadata, rate) > 16) {
        return false;
    }
    struct ggml_exl3_bundle found = {ggml_get_tensor(tensors, "exl3.packed"),
        ggml_get_tensor(tensors, "exl3.suh"), ggml_get_tensor(tensors, "exl3.svh"), (int) gguf_get_val_u32(metadata, rate)};
    if (!ggml_exl3_bank_valid(found.packed, found.suh, found.svh, found.bits_x2) ||
        gguf_get_val_u64(metadata, k) != (uint64_t) found.suh->ne[0] ||
        gguf_get_val_u64(metadata, n) != (uint64_t) found.svh->ne[0] ||
        gguf_get_val_u32(metadata, e) != (uint64_t) found.packed->ne[2]) {
        return false;
    }
    struct ggml_tensor * values[] = {found.packed, found.suh, found.svh};
    for (int i = 0; i < 3; ++i) {
        const int64_t id = gguf_find_tensor(metadata, ggml_get_name(values[i]));
        if (id < 0 || gguf_get_tensor_type(metadata, id) != values[i]->type ||
            memcmp(gguf_get_tensor_ne(metadata, id), values[i]->ne, sizeof(values[i]->ne))) {
            return false;
        }
    }
    *bundle = found;
    return true;
}
