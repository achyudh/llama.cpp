// llama_moe_cache_lru_active (llama-moe-cache-lru.h): ClassLRU keeps a consistent structure under random slot activity,
// equals the verbatim policy without activity, and ordered_victims lists free slots first, then the policy's victims.

#undef NDEBUG
#include "../src/llama-moe-cache-lru.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

static const int32_t n_used = 10;

struct policy {
    moe_cache_lru p;
    llama_moe_cache_lru_active a{p};
    std::vector<std::vector<int32_t>> maps;
    std::vector<moe_cache_lru::fill> fills, cpu;

    void reset(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t active) {
        p.init(n_layer, n_expert, n_slots);
        maps.assign(n_layer, std::vector<int32_t>(n_expert, p.empty));
        for (int32_t il = 0; il < n_layer; ++il) {
            p.slot_map[il] = maps[il].data();
        }
        a.init();
        a.set_range(active, n_slots - active, false, false);
    }

    // every active slot is in exactly one list, the others in none; the slot maps and key_of agree
    void check() const {
        std::vector<int> visits(p.n_slots);
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            int32_t prev = -1;
            for (int32_t s = p.head[c]; s >= 0; s = p.next[s]) {
                assert(s < p.n_slots && !visits[s]++ && p.prev[s] == prev && p.list_of[s] == c && a.active[s]);
                prev = s;
            }
            assert(prev == p.tail[c]);
        }
        for (int32_t s = 0; s < p.n_slots; ++s) {
            assert(visits[s] == a.active[s] && (a.valid[s] || p.key_of[s] < 0) && (!a.active[s] || a.valid[s]));
            if (p.key_of[s] >= 0) {
                assert(p.slot_map[p.key_layer(p.key_of[s])][p.key_expert(p.key_of[s])] == s);
            }
        }
        for (size_t il = 0; il < maps.size(); ++il) {
            for (size_t e = 0; e < maps[il].size(); ++e) {
                assert(maps[il][e] >= p.n_slots || p.key_of[maps[il][e]] == p.make_key(il, e));
            }
        }
    }
};

int main() {
    std::mt19937 rng(1);
    const int32_t nl = 3, ne = 128;
    for (int round = 0; round < 200; ++round) {
        const int32_t n_slots = 60 + round%40 + round%3;
        const bool plain = round%2 == 0; // no activity: compare with the verbatim policy
        policy a;
        a.reset(nl, ne, n_slots, plain ? n_slots : 40 + round%20);
        moe_cache_lru ref;
        std::vector<std::vector<int32_t>> ref_maps(nl, std::vector<int32_t>(ne, n_slots));
        ref.init(nl, ne, n_slots);
        for (int il = 0; il < nl; ++il) {
            ref.slot_map[il] = ref_maps[il].data();
        }
        std::vector<moe_cache_lru::fill> fills, cpu;
        std::vector<int32_t> victims;
        for (int step = 0; step < 400; ++step) {
            const int rows = 1 + rng()%3, il = rng()%nl;
            std::vector<int32_t> ids(rows*n_used);
            for (int row = 0; row < rows; ++row) {
                for (int k = 0; k < n_used; ) {
                    const int32_t e = rng()%4 ? rng()%40 : rng()%ne;
                    if (std::find(ids.begin() + row*n_used, ids.begin() + row*n_used + k, e) == ids.begin() + row*n_used + k) {
                        ids[row*n_used + k++] = e;
                    }
                }
            }
            size_t hit, ref_hit;
            const bool ok = a.a.plan(il, ids.data(), ids.size(), rows, n_used, 0, [](size_t) { return (size_t) 0; },
                a.fills, a.cpu, hit);
            assert(ok && a.cpu.empty());
            for (int32_t e : ids) {
                assert(a.maps[il][e] < a.p.n_slots && a.a.active[a.maps[il][e]]);
            }
            if (plain) {
                ref.plan(il, ids.data(), ids.size(), rows, n_used, 0, [](size_t) { return (size_t) 0; }, fills, cpu, ref_hit);
                assert(hit == ref_hit && fills.size() == a.fills.size());
                for (size_t i = 0; i < fills.size(); ++i) {
                    assert(fills[i].expert == a.fills[i].expert && fills[i].slot == a.fills[i].slot);
                }
            } else if (step%7 == 0) {
                const int32_t first = 40 + rng()%(a.p.n_slots - 40), n = 1 + rng()%(a.p.n_slots - first);
                const int mode = rng()%3; // lend out, suspend, give back
                a.a.set_range(first, n, mode == 2, mode != 0);
            }
            a.check();

            // the order is complete over the active slots: the free ones, then distinct filled ones
            a.a.ordered_victims(a.p.n_slots, victims);
            assert((int32_t) victims.size() == a.a.n_active);
            std::vector<uint8_t> listed(a.p.n_slots);
            bool filled = false;
            for (int32_t s : victims) {
                assert(a.a.active[s] && !listed[s]++);
                assert(!(filled && a.p.key_of[s] < 0));
                filled = filled || a.p.key_of[s] >= 0;
            }
        }
    }
    puts("MoE cache policy: activity adapter and victim order passed");
    return 0;
}
