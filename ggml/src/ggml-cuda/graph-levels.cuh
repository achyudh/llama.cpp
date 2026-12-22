#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_cgraph;
struct ggml_cuda_pool;
struct ggml_backend_cuda_context;

// Level-wise launches in captured HIP graphs (S1; GGML_HIP_GRAPH_LEVELS=0 turns them off). A capture is one chain of
// nodes, so every kernel waits for the one before it. Neighbouring dispatches (a node and the nodes fused into it) that
// touch disjoint memory are rewired after the capture: kernel r of each dispatch of a group hangs off the first kernel
// of level r - 1. With DEBUG_HIP_FORCE_ASYNC_QUEUE=1 and DEBUG_HIP_FORCE_GRAPH_QUEUES=1, which the backend sets before
// the runtime starts, CLR replays all but the first child of a node without the AQL barrier, so the kernels of a level
// overlap. While a capture is evaluated this records what every dispatch reads and writes: its tensors and the pool
// buffers it takes.
struct ggml_cuda_graph_levels {
    // Pool memory kept back at most. Past it a freed buffer goes back to the pool, and the ranges keep a dispatch that
    // takes it out of the group of the one that had it.
    static constexpr size_t MAX_HELD_SIZE = 256u << 20;

    struct range {
        uintptr_t lo;
        uintptr_t hi;
    };

    struct fill_range {
        const void * layer; // resolve_of[il] base
        size_t       lo;    // byte offsets within one resolve row
        size_t       hi;
    };

    struct dispatch {
        bool eligible = true; // may share a level: only kernels, and all they touch is in reads and writes

        void * before = nullptr; // last node of the capture before the dispatch (a graph node)
        void * after  = nullptr; // and with it

        std::vector<range>      reads;
        std::vector<range>      writes;
        bool                    uses_cache         = false; // EXL3 slot or fill table (src[5]/src[6])
        bool                    pure_cache_read    = false; // EXL3 slot table (src[5]) without fill table (src[6])
        bool                    cache_fill_unknown = false; // unexpected EXL3 fill view (src[6])
        std::vector<fill_range> fills;
        std::vector<void *>     kernels;
    };

    struct held_buffer {
        ggml_cuda_pool * pool;
        void *           ptr;
        size_t           size;
    };

    bool recording = false; // a capture is being recorded
    bool open      = false; // a dispatch of it is running
    bool holding   = false; // freed pool buffers are kept back: dispatches that may share a level get different ones
    bool linear    = true;  // the capture is a chain on stream 0 so far

    dispatch                 current;
    std::vector<dispatch>    dispatches;
    std::vector<held_buffer> held;
    size_t                   held_size = 0;

    void begin(bool record) {
        recording = record;
        open      = false;
        linear    = true;
        dispatches.clear();
    }

    void read(const void * ptr, size_t size) {
        if (open && ptr) {
            current.reads.push_back({ (uintptr_t) ptr, (uintptr_t) ptr + size });
        }
    }

    void write(const void * ptr, size_t size) {
        if (open && ptr) {
            current.writes.push_back({ (uintptr_t) ptr, (uintptr_t) ptr + size });
        }
    }

    // the dispatch being run touches memory that is not recorded
    void exclude() {
        current.eligible = false;
    }

    bool hold(ggml_cuda_pool * pool, void * ptr, size_t size) {
        if (!holding || held_size + size > MAX_HELD_SIZE) {
            return false;
        }
        held.push_back({ pool, ptr, size });
        held_size += size;
        return true;
    }

    void release();
};

// before the runtime starts: the CLR settings level-wise launches need, unless levels are off or the variables are set
void ggml_cuda_graph_levels_setenv();

// level-wise launches can be used on this device (RDNA4, legacy pool, the CLR settings in effect)
bool ggml_cuda_graph_levels_enabled(int device);

// before node is run, alone or with the nodes fused into it
void ggml_cuda_graph_levels_begin_dispatch(ggml_backend_cuda_context * ctx, const ggml_tensor * node);

// nodes first to last of cgraph were run as one dispatch
void ggml_cuda_graph_levels_end_dispatch(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int first, int last);

// after a capture ended: rewire the kernels of neighbouring independent dispatches of graph into levels; true if the
// graph changed (an executable update would not take the new edges)
bool ggml_cuda_graph_levels_rewire(ggml_backend_cuda_context * ctx, void * graph);
