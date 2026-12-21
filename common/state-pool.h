#pragma once

// Large sequence-state blocks (checkpoints, prompt cache entries) for common_no_init_allocator on Linux. glibc returns a
// freed block above 32 MiB to the system, and a fresh one takes a page fault per page on its first write: ~30 ms for a
// 125 MiB checkpoint read from the device. So blocks of 16 MiB and more are kept when freed, up to 1 GiB, and taken again
// by requests of 80-100% of their size.

#include <cstddef>
#include <memory>

void * common_state_block_alloc(size_t size);
void   common_state_block_free(void * p, size_t size);

// base of common_no_init_allocator: its blocks come from the pool on Linux (its own allocate takes over elsewhere)
template <typename T>
struct common_state_allocator : std::allocator<T> {
#if defined(__linux__)
    T * allocate(size_t n) {
        return (T *) common_state_block_alloc(n * sizeof(T));
    }

    void deallocate(T * p, size_t n) {
        common_state_block_free(p, n * sizeof(T));
    }
#endif
};
