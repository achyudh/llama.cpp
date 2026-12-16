// Part of ggml-cuda.cu, included after ggml_cuda_parse_id
#pragma once

// HIP opens a device's hardware queues lazily, and each queue is placed on a compute pipe when it first gets work, so the
// order in which threads first use their streams decides whether two busy streams end up sharing a pipe. On RDNA4 that
// leaves some processes in a state where prompt processing runs 6-10% slower. Opening two queues in a fixed order before
// any stream exists avoids it; the runtime keeps the queues after the streams are destroyed. (Strata found this on gfx12.)
// It runs when the library is loaded, before the program's main() or any of its threads can use a stream.
#if defined(__linux__)
__attribute__((constructor)) static void ggml_cuda_prime_hw_queues() {
    // before the first runtime call, which reads the CLR settings
    ggml_cuda_graph_levels_setenv();

    const int n_queues = 2;
    // with the runtime capped to one or two hardware queues, the primed queues would be all of them
    const char * cap = getenv("GPU_MAX_HW_QUEUES");
    if (cap != nullptr && atoi(cap) >= 1 && atoi(cap) <= 2) {
        return;
    }

    int n_devices = 0;
    int prev_device = 0;
    if (cudaGetDeviceCount(&n_devices) != cudaSuccess || cudaGetDevice(&prev_device) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    for (int id = 0; id < n_devices; ++id) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        if (!GGML_CUDA_CC_IS_RDNA4(ggml_cuda_parse_id(prop.gcnArchName))) {
            continue;
        }
        void * buf = nullptr;
        if (cudaSetDevice(id) != cudaSuccess || cudaMalloc(&buf, 256) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        std::vector<cudaStream_t> streams;
        for (int i = 0; i < n_queues; ++i) {
            cudaStream_t stream = nullptr;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                break;
            }
            // the queue is placed when it first gets work
            (void) cudaMemsetAsync(buf, 0, 256, stream);
            (void) cudaStreamSynchronize(stream);
            streams.push_back(stream);
        }
        for (cudaStream_t stream : streams) {
            (void) cudaStreamDestroy(stream);
        }
        (void) cudaFree(buf);
        (void) cudaGetLastError();
        GGML_LOG_INFO("%s: primed %zu hardware queues on device %d\n", __func__, streams.size(), id);
    }
    // the library can be loaded at runtime by a thread that already selected a device
    (void) cudaSetDevice(prev_device);
}
#endif // defined(__linux__)
