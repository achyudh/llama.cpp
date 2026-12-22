#include "graph-levels.cuh"
#include "env-settings.cuh"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

void ggml_cuda_graph_levels::release() {
    holding = false;
    for (const held_buffer & b : held) {
        b.pool->free(b.ptr, b.size);
    }
    held.clear();
    held_size = 0;
}

#if defined(GGML_USE_HIP)

static bool ggml_cuda_graph_levels_requested() {
    return ggml_cuda_get_env_settings().graph_levels;
}

void ggml_cuda_graph_levels_setenv() {
    if (ggml_cuda_graph_levels_requested()) {
        setenv("DEBUG_HIP_FORCE_ASYNC_QUEUE", "1", 0);
        setenv("DEBUG_HIP_FORCE_GRAPH_QUEUES", "1", 0);
    }
}

// CLR replays a fork without the barrier only with both settings (read when the runtime starts)
static bool ggml_cuda_graph_levels_clr_settings() {
    static const bool set = [] {
        const char * async_queue  = getenv("DEBUG_HIP_FORCE_ASYNC_QUEUE");
        const char * graph_queues = getenv("DEBUG_HIP_FORCE_GRAPH_QUEUES");
        return async_queue && atoi(async_queue) == 1 && graph_queues && atoi(graph_queues) == 1;
    }();
    return set;
}

bool ggml_cuda_graph_levels_enabled(int device) {
    static const bool enabled = ggml_cuda_graph_levels_requested() && ggml_cuda_graph_levels_clr_settings();
    // only the legacy pool reports its buffers
    return enabled && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc) && !ggml_cuda_info().devices[device].vmm;
}

// Ops whose kernels touch only their tensors and pool buffers, in every fused form made of these ops alone.
static bool ggml_cuda_graph_levels_allowed(enum ggml_op op) {
    switch (op) {
        case GGML_OP_MUL_MAT_EXL3:
        case GGML_OP_MUL_MAT:
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_SCALE:
        case GGML_OP_RMS_NORM:
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
        case GGML_OP_ROPE:
        case GGML_OP_FILL:
        case GGML_OP_UNARY:
            return true;
        default:
            return false;
    }
}

// the last node of the capture; anything but a chain on stream 0 is left as captured
static cudaGraphNode_t ggml_cuda_graph_levels_tail(ggml_backend_cuda_context * ctx) {
    hipStreamCaptureStatus status;
    const hipGraphNode_t * deps   = nullptr;
    size_t                 n_deps = 0;
    CUDA_CHECK(hipStreamGetCaptureInfo_v2(ctx->stream(), &status, nullptr, nullptr, &deps, &n_deps));
    if (ctx->curr_stream_no != 0 || n_deps > 1) {
        ctx->graph_levels.linear = false;
    }
    return n_deps == 1 ? deps[0] : nullptr;
}

void ggml_cuda_graph_levels_begin_dispatch(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    ggml_cuda_graph_levels & levels = ctx->graph_levels;
    if (!levels.recording) {
        return;
    }
    if (ggml_cuda_graph_levels_allowed(node->op)) {
        levels.holding = true;
    } else {
        levels.release();
    }
    levels.current        = {};
    levels.current.before = ggml_cuda_graph_levels_tail(ctx);
    levels.open           = true;
}

void ggml_cuda_graph_levels_end_dispatch(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int first, int last) {
    ggml_cuda_graph_levels & levels = ctx->graph_levels;
    if (!levels.recording) {
        return;
    }
    ggml_cuda_graph_levels::dispatch & d = levels.current;
    d.after = ggml_cuda_graph_levels_tail(ctx);
    if (d.after == d.before) {
        levels.open = false;
        return; // nothing was captured
    }
    for (int j = first; j <= last; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        d.eligible = d.eligible && ggml_cuda_graph_levels_allowed(node->op);
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (const ggml_tensor * src = node->src[k]) {
                levels.read(src->data, ggml_nbytes(src));
                // [TAG_CONVERT_SCRATCH] match ggml_cuda_convert_producer: 1-level view/reshape at offset 0
                const ggml_tensor * producer =
                    (src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE) && src->view_src && src->view_offs == 0
                        ? src->view_src : src;
                if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(producer)) {
                    levels.read(scratch->data, ggml_nbytes(scratch));
                }
            }
        }
        levels.write(node->data, ggml_nbytes(node));
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(node)) {
            levels.write(scratch->data, ggml_nbytes(scratch));
        }
        // same-layer fills write disjoint bank columns; non-dark tickets may still be published in earlier layers
        // ggml_view_2d(resolve_of[il]) collapses view_src to dests (one row of n_cols*n_expert int64s per layer)
        if (node->op == GGML_OP_MUL_MAT_EXL3 && (node->src[5] || node->src[6])) {
            d.uses_cache = true;
            if (const ggml_tensor * f = node->src[6]) {
                const size_t nbytes = f->ne[0] > 0 ? (size_t) f->ne[0] * sizeof(int64_t) : 0;
                const ggml_tensor * vs = f->view_src;
                const size_t vs_stride = vs ? vs->nb[1] : 0;
                const size_t vs_bytes  = vs ? ggml_nbytes(vs) : 0;
                const size_t col_lo    = vs_stride > 0 ? f->view_offs % vs_stride : 0;
                const size_t layer_off = f->view_offs - col_lo;
                if (f->op == GGML_OP_VIEW && vs && vs->data && f->type == GGML_TYPE_I64 &&
                        f->ne[0] == 3 && f->ne[1] > 0 && f->ne[2] == 1 && f->ne[3] == 1 &&
                        f->nb[0] == sizeof(int64_t) && f->nb[1] > 0 &&
                        vs_stride == (size_t) f->ne[1] * f->nb[1] &&
                        layer_off <= vs_bytes && vs_stride <= vs_bytes - layer_off &&
                        col_lo <= f->nb[1] && nbytes <= f->nb[1] - col_lo) {
                    d.fills.push_back({ (const char *) vs->data + layer_off, col_lo, col_lo + nbytes });
                } else {
                    d.cache_fill_unknown = true;
                }
            } else {
                d.pure_cache_read = true;
            }
        }
    }
    levels.open = false;
    levels.dispatches.push_back(std::move(d));
}

static bool ggml_cuda_graph_levels_independent(const ggml_cuda_graph_levels::dispatch & a, const ggml_cuda_graph_levels::dispatch & b) {
    const auto overlap = [](const std::vector<ggml_cuda_graph_levels::range> & x, const std::vector<ggml_cuda_graph_levels::range> & y) {
        for (const ggml_cuda_graph_levels::range & r : x) {
            for (const ggml_cuda_graph_levels::range & s : y) {
                if (r.lo < s.hi && s.lo < r.hi) {
                    return true;
                }
            }
        }
        return false;
    };
    if (overlap(a.writes, b.writes) || overlap(a.writes, b.reads) || overlap(b.writes, a.reads)) {
        return false;
    }
    const bool a_has_fill = a.cache_fill_unknown || !a.fills.empty();
    const bool b_has_fill = b.cache_fill_unknown || !b.fills.empty();
    if ((a.cache_fill_unknown && b.uses_cache) || (b.cache_fill_unknown && a.uses_cache) ||
            (a_has_fill && b.pure_cache_read) || (b_has_fill && a.pure_cache_read)) {
        return false;
    }
    for (const ggml_cuda_graph_levels::fill_range & fa : a.fills) {
        for (const ggml_cuda_graph_levels::fill_range & fb : b.fills) {
            if (fa.layer != fb.layer || (fa.lo < fb.hi && fb.lo < fa.hi)) {
                return false;
            }
        }
    }
    return true;
}

static std::vector<cudaGraphNode_t> ggml_cuda_graph_node_dependencies(cudaGraphNode_t node) {
    size_t n_deps = 0;
    CUDA_CHECK(hipGraphNodeGetDependencies(node, nullptr, &n_deps));
    std::vector<cudaGraphNode_t> deps(n_deps);
    if (n_deps > 0) {
        CUDA_CHECK(hipGraphNodeGetDependencies(node, deps.data(), &n_deps));
    }
    return deps;
}

bool ggml_cuda_graph_levels_rewire(ggml_backend_cuda_context * ctx, void * graph_ptr) {
    const int64_t t_start = ggml_time_us();
    cudaGraph_t graph = (cudaGraph_t) graph_ptr;
    ggml_cuda_graph_levels & levels = ctx->graph_levels;
    levels.release();
    std::vector<ggml_cuda_graph_levels::dispatch> dispatches = std::move(levels.dispatches);
    levels.dispatches.clear();
    const bool linear = levels.linear;
    levels.linear = true;
    if (!linear) {
        return false;
    }

    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &n_nodes));

    // the node that follows each node of the chain
    std::unordered_map<cudaGraphNode_t, cudaGraphNode_t> next;
    for (cudaGraphNode_t node : nodes) {
        const std::vector<cudaGraphNode_t> deps = ggml_cuda_graph_node_dependencies(node);
        if (deps.size() > 1 || (deps.size() == 1 && !next.emplace(deps[0], node).second)) {
            return false;
        }
    }

    // the kernels of a dispatch: the chain between the capture's last node before it and with it
    for (ggml_cuda_graph_levels::dispatch & d : dispatches) {
        d.eligible = d.eligible && d.before != nullptr;
        cudaGraphNode_t node = (cudaGraphNode_t) d.before;
        while (d.eligible && node != (cudaGraphNode_t) d.after) {
            const auto it = next.find(node);
            if (it == next.end()) {
                d.eligible = false;
                break;
            }
            node = it->second;
            cudaGraphNodeType type;
            CUDA_CHECK(cudaGraphNodeGetType(node, &type));
            d.eligible = type == cudaGraphNodeTypeKernel;
            d.kernels.push_back(node);
        }
    }

    const auto unlink = [graph](cudaGraphNode_t node) {
        for (cudaGraphNode_t dep : ggml_cuda_graph_node_dependencies(node)) {
            CUDA_CHECK(hipGraphRemoveDependencies(graph, &dep, &node, 1));
        }
    };

    bool changed = false;
    int n_groups = 0, n_dispatches = 0, n_kernels = 0, n_overlapping = 0;
    // the last node a group was captured with -> the node that precedes what follows it now
    std::unordered_map<cudaGraphNode_t, cudaGraphNode_t> moved;
    for (size_t a = 0; a < dispatches.size();) {
        // a group: dispatches captured one right after the other, each independent of all before it in the group
        size_t b = a + 1;
        if (dispatches[a].eligible) {
            for (; b < dispatches.size() && dispatches[b].eligible && dispatches[b].before == dispatches[b - 1].after; ++b) {
                bool independent = true;
                for (size_t c = a; c < b && independent; ++c) {
                    independent = ggml_cuda_graph_levels_independent(dispatches[c], dispatches[b]);
                }
                if (!independent) {
                    break;
                }
            }
        }
        if (b - a >= 2) {
            const auto follower = next.find((cudaGraphNode_t) dispatches[b - 1].after);
            const auto parent_moved = moved.find((cudaGraphNode_t) dispatches[a].before);
            cudaGraphNode_t parent = parent_moved != moved.end() ? parent_moved->second : (cudaGraphNode_t) dispatches[a].before;
            size_t n_levels = 0;
            for (size_t c = a; c < b; ++c) {
                n_levels = std::max(n_levels, dispatches[c].kernels.size());
                for (void * kernel : dispatches[c].kernels) {
                    unlink((cudaGraphNode_t) kernel);
                }
            }
            if (follower != next.end()) {
                unlink(follower->second);
            }
            // the first kernel of a level keeps the barrier and so waits for all of the level before
            for (size_t r = 0; r < n_levels; ++r) {
                cudaGraphNode_t first = nullptr;
                for (size_t c = a; c < b; ++c) {
                    if (r >= dispatches[c].kernels.size()) {
                        continue;
                    }
                    cudaGraphNode_t kernel = (cudaGraphNode_t) dispatches[c].kernels[r];
                    CUDA_CHECK(hipGraphAddDependencies(graph, &parent, &kernel, 1));
                    if (first == nullptr) {
                        first = kernel;
                    } else {
                        ++n_overlapping;
                    }
                    ++n_kernels;
                }
                parent = first;
            }
            if (follower != next.end()) {
                CUDA_CHECK(hipGraphAddDependencies(graph, &parent, &follower->second, 1));
            }
            moved[(cudaGraphNode_t) dispatches[b - 1].after] = parent;
            ++n_groups;
            n_dispatches += (int) (b - a);
            changed = true;
        }
        a = b;
    }
    static const bool debug = getenv("GGML_CUDA_GRAPH_DEBUG") && atoi(getenv("GGML_CUDA_GRAPH_DEBUG")) != 0;
    if (debug) {
        GGML_LOG_DEBUG("CUDA Graph levels: %d groups of %d dispatches, %d kernels, %d without a barrier, %zu nodes, %.2f ms\n",
                       n_groups, n_dispatches, n_kernels, n_overlapping, n_nodes, (ggml_time_us() - t_start)/1000.0);
    }
    return changed;
}

#else

void ggml_cuda_graph_levels_setenv() {}

bool ggml_cuda_graph_levels_enabled(int device) {
    GGML_UNUSED(device);
    return false;
}

void ggml_cuda_graph_levels_begin_dispatch(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(node);
}

void ggml_cuda_graph_levels_end_dispatch(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int first, int last) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(first);
    GGML_UNUSED(last);
}

bool ggml_cuda_graph_levels_rewire(ggml_backend_cuda_context * ctx, void * graph) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(graph);
    return false;
}

#endif // defined(GGML_USE_HIP)
