#include "state-pool.h"

#include <iterator>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {
struct common_state_block_pool {
    static constexpr size_t min_size = 16u << 20;
    static constexpr size_t max_free = 1024u << 20;

    std::mutex mutex;
    std::multimap<size_t, void *> free;              // kept blocks by size
    std::unordered_map<void *, size_t> live;         // the size of each large block in use (may exceed the request)
    size_t free_bytes = 0;

    // never destroyed: states with static storage free their blocks at exit
    static common_state_block_pool & get() {
        static auto * pool = new common_state_block_pool;
        return *pool;
    }
};
} // namespace

void * common_state_block_alloc(size_t size) {
    if (size < common_state_block_pool::min_size) {
        return ::operator new(size);
    }
    auto & pool = common_state_block_pool::get();
    {
        std::lock_guard<std::mutex> lock(pool.mutex);
        const auto it = pool.free.lower_bound(size);
        if (it != pool.free.end() && it->first <= size + size/4) {
            void * p = it->second;
            pool.live[p] = it->first;
            pool.free_bytes -= it->first;
            pool.free.erase(it);
            return p;
        }
    }
    void * p = ::operator new(size);
    std::lock_guard<std::mutex> lock(pool.mutex);
    pool.live[p] = size;
    return p;
}

void common_state_block_free(void * p, size_t size) {
    if (p == nullptr) {
        return;
    }
    auto & pool = common_state_block_pool::get();
    std::lock_guard<std::mutex> lock(pool.mutex);
    const auto it = pool.live.find(p);
    if (it == pool.live.end()) {
        ::operator delete(p);
        return;
    }
    size = it->second;
    pool.live.erase(it);
    pool.free.emplace(size, p);
    pool.free_bytes += size;
    // over the bound, the largest kept blocks go back to the system
    while (pool.free_bytes > common_state_block_pool::max_free) {
        const auto big = std::prev(pool.free.end());
        pool.free_bytes -= big->first;
        ::operator delete(big->second);
        pool.free.erase(big);
    }
}
