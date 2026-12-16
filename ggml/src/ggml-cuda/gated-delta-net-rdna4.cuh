#pragma once

#include "gated-delta-net-mma.cuh"

#if defined(GGML_USE_HIP)
// RDNA4 chunked gated delta net (gated-delta-net-rdna4.cu), chosen by ggml_cuda_gdn_mma_launch on RDNA4: device scratch
// for the per-chunk terms of a, and the launch of the terms pre-pass and the chunk scan
size_t ggml_cuda_gdn_rdna4_scratch_size(const ggml_cuda_gdn_mma_args<float> & a);
void   ggml_cuda_gdn_rdna4_launch(void * scratch, const ggml_cuda_gdn_mma_args<float> & a, cudaStream_t stream);
#endif // defined(GGML_USE_HIP)
