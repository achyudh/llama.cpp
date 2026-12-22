// Part of top-k.cu, included after its radix helpers: the RDNA4 few-row top-k
#pragma once

// the few-row path: one block per row runs the radix passes and the gather (same selection and tie order as the
// multi-block radix path)
template<int BLOCK_SIZE>
static __device__ __forceinline__ int top_k_block_scan(int v, int * warp_sums, int & total) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int inclusive = warp_prefix_inclusive_sum(v);
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = inclusive;
    }
    __syncthreads();
    int before = 0;
    total = 0;
#pragma unroll
    for (int w = 0; w < BLOCK_SIZE / WARP_SIZE; ++w) {
        before += w < warp ? warp_sums[w] : 0;
        total  += warp_sums[w];
    }
    __syncthreads();
    return before + inclusive - v;
}

template<int BLOCK_SIZE>
static __global__ void top_k_few_rows(const float * src, int * dst, int ncols, int k) {
    static_assert(BLOCK_SIZE >= 256 && BLOCK_SIZE <= WARP_SIZE*WARP_SIZE, "one scan lane per radix bin or block warp");
    __shared__ int histogram[BLOCK_SIZE / WARP_SIZE][256];
    __shared__ int warp_sums[BLOCK_SIZE / WARP_SIZE];
    __shared__ top_k_radix_state state;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    src += size_t(row)*ncols;
    dst += size_t(row)*k;
    if (tid == 0) { state = {0, 0, k}; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < BLOCK_SIZE / WARP_SIZE*256; i += BLOCK_SIZE) { histogram[i / 256][i % 256] = 0; }
        __syncthreads();
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(src[col]);
            if ((key & state.prefix_mask) == state.prefix) {
                atomicAdd(&histogram[tid / WARP_SIZE][(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        int count = 0;
#pragma unroll
        for (int w = 0; w < BLOCK_SIZE / WARP_SIZE; ++w) {
            if (tid < 256) { count += histogram[w][tid]; }
        }
        int total;
        const int before = top_k_block_scan<BLOCK_SIZE>(count, warp_sums, total);
        const int greater = total - before - count;
        const int rank = state.rank;
        __syncthreads();
        if (tid < 256 && rank > greater && rank <= greater + count) {
            state.prefix |= uint32_t(tid) << shift;
            state.prefix_mask |= uint32_t(255) << shift;
            state.rank = rank - greater;
        }
        __syncthreads();
    }
    const int width = (ncols + BLOCK_SIZE - 1)/BLOCK_SIZE;
    const int first = tid*width, last = min(first + width, ncols);
    int greater = 0, equal = 0;
    for (int col = first; col < last; ++col) {
        const uint32_t key = top_k_float_to_ordered(src[col]);
        greater += key > state.prefix;
        equal += key == state.prefix;
    }
    int total;
    int pos_greater = top_k_block_scan<BLOCK_SIZE>(greater, warp_sums, total);
    int pos_equal = top_k_block_scan<BLOCK_SIZE>(equal, warp_sums, total);
    for (int col = first; col < last; ++col) {
        const uint32_t key = top_k_float_to_ordered(src[col]);
        if (key > state.prefix) { dst[pos_greater++] = col; }
        else if (key == state.prefix) {
            if (pos_equal < state.rank) { dst[k - state.rank + pos_equal] = col; }
            ++pos_equal;
        }
    }
}

// a selection of 1-8 rows above the bitonic width (the indexer of a draft or verify) in one block per row on RDNA4; false
// (nothing launched) otherwise
static bool ggml_cuda_top_k_few_rows(int device, const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) &&
            nrows >= 1 && nrows <= 8 && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= 32768 && k <= ncols) {
        if (ncols <= 8192) { top_k_few_rows<256><<<nrows, 256, 0, stream>>>(src, dst, ncols, k); }
        else { top_k_few_rows<1024><<<nrows, 1024, 0, stream>>>(src, dst, ncols, k); }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif
    GGML_UNUSED_VARS(device, src, dst, ncols, nrows, k, stream);
    return false;
}
