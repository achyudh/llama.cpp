#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-cells.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_CELLS_BLOCK_SIZE 512

// ggml_top_k_cells: one block per row; per chunk of TOP_K_CELLS_CHUNK cells, the kept cells with a finite mask value set
// their bits in an LDS bitmap (an OR, so the result does not depend on the order), then a scan of the words' counts
// writes them in ascending order after those of the earlier chunks; the rest of the row is -1
#define TOP_K_CELLS_CHUNK (1 << 18)

template <typename T, int CHUNK>
static __global__ void top_k_cells_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra,
        int32_t * dst, const int64_t n_kv, const int64_t n_list, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    constexpr int WORDS = CHUNK/32;
    constexpr int WORDS_PER_THREAD = WORDS/CUDA_TOP_K_CELLS_BLOCK_SIZE;
    static_assert(WORDS % CUDA_TOP_K_CELLS_BLOCK_SIZE == 0, "whole words per thread");
    constexpr int nw = CUDA_TOP_K_CELLS_BLOCK_SIZE/WARP_SIZE;

    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    int32_t       * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    __shared__ uint32_t bits[WORDS];
    __shared__ int      warp_sum[nw];

    ggml_cuda_pdl_sync();

    const int     tid  = threadIdx.x;
    const int     lane = tid % WARP_SIZE;
    const int     warp = tid / WARP_SIZE;

    int64_t base = 0; // cells written by the earlier chunks
    for (int64_t c0 = 0; c0 < n_kv; c0 += CHUNK) {
        for (int i = tid; i < WORDS; i += CUDA_TOP_K_CELLS_BLOCK_SIZE) {
            bits[i] = 0;
        }
        __syncthreads();

        auto keep = [&](const int32_t c) {
            if (c >= c0 && c < c0 + CHUNK && c < n_kv && isfinite(ggml_cuda_cast<float>(mask_row[c]))) {
                atomicOr(&bits[(c - c0)/32], 1u << ((c - c0) % 32));
            }
        };

        for (int64_t i = tid; i < n_top + n_extra; i += CUDA_TOP_K_CELLS_BLOCK_SIZE) {
            if (i >= n_top) {
                keep(extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3]);
                continue;
            }
            const int32_t p = top_k_row[i*sk0];
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
                continue;
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(blocks[k*sb0 + p*sb1]);
            }
        }
        __syncthreads();

        // the thread's words are consecutive, so the scan of the threads' counts orders the cells
        int cnt = 0;
#pragma unroll
        for (int w = 0; w < WORDS_PER_THREAD; ++w) {
            cnt += __popc(bits[tid*WORDS_PER_THREAD + w]);
        }
        int incl = cnt;
#pragma unroll
        for (int o = 1; o < WARP_SIZE; o *= 2) {
            const int t = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, incl, o, WARP_SIZE);
            if (lane >= o) {
                incl += t;
            }
        }
        if (lane == WARP_SIZE - 1) {
            warp_sum[warp] = incl;
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < nw; ++w) {
            before += w < warp ? warp_sum[w] : 0;
            total  += warp_sum[w];
        }
        int64_t pos = base + before + incl - cnt;
        for (int w = 0; w < WORDS_PER_THREAD; ++w) {
            uint32_t b = bits[tid*WORDS_PER_THREAD + w];
            while (b) {
                const int j = __ffs(b) - 1;
                b &= b - 1;
                if (pos < n_list) {
                    dst_row[pos] = (int32_t) (c0 + (int64_t) (tid*WORDS_PER_THREAD + w)*32 + j);
                }
                ++pos;
            }
        }
        base += total;
        __syncthreads();
    }

    for (int64_t i = base + tid; i < n_list; i += CUDA_TOP_K_CELLS_BLOCK_SIZE) {
        dst_row[i] = -1;
    }
}

template <typename T, int CHUNK = TOP_K_CELLS_CHUNK>
static void top_k_cells_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv   = ggml_get_op_params_i32(dst, 0);
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    GGML_ASSERT(dst->nb[0] == sizeof(int32_t) && mask->nb[0] == sizeof(T));

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);
    const size_t st = sizeof(T);

    const dim3 block_dims(CUDA_TOP_K_CELLS_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_cells_kernel<T, CHUNK>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (int32_t *) dst->data,
            n_kv, dst->ne[0], dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/st, mask->nb[2]/st, mask->nb[3]/st,
            dst->nb[1]/si,  dst->nb[2]/si,  dst->nb[3]/si,
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_cells(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    // a few rows (decode and verify) take bitmaps of the context length instead of the 256k-cell chunks, which fill
    // fewer words of LDS and leave room for more blocks
    const int64_t n_kv = ggml_get_op_params_i32(dst, 0);
    if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) &&
            ggml_nrows(dst) <= 8 && n_kv <= 131072) {
#define CELLS_COMPACT_CASE(size) \
        if (n_kv <= size) { \
            if (dst->src[0]->type == GGML_TYPE_F16) { top_k_cells_cuda<half, size>(ctx, dst); } \
            else { top_k_cells_cuda<float, size>(ctx, dst); } \
            return; \
        }
        CELLS_COMPACT_CASE(16384)
        CELLS_COMPACT_CASE(32768)
        CELLS_COMPACT_CASE(131072)
#undef CELLS_COMPACT_CASE
    }
#endif

    if (dst->src[0]->type == GGML_TYPE_F16) {
        top_k_cells_cuda<half>(ctx, dst);
    } else {
        top_k_cells_cuda<float>(ctx, dst);
    }
}
