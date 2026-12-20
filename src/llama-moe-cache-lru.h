#pragma once

// the victim policy of the EXL3 MoE cache: a copy of upstream's moe_cache_lru, which is local to llama-moe-cache.cpp,
// kept byte-identical to it (compare the two after each rebase); and the activity adapter of caches whose slots can be
// lent out and given back (llama_moe_cache_lru_active)

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        slot_map.assign(n_layer, nullptr);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        reset_slots(n_slots);
    }

    // empty all slots, keep the use statistics of the experts
    // the caller sets the slot maps to the new empty value
    void reset_slots(int32_t n_slots) {
        this->n_slots = n_slots;
        this->empty   = n_slots;
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// slot activity for moe_cache_lru: a slot that is lent out (inactive) is in no class list and cannot be a victim; one
// whose storage was given back (invalid) holds no expert. A slot that becomes active again goes to the least recently
// used end of its class list (list 0 when empty). An expert selected while its slot is suspended is invalidated before
// planning. Qualified against the verbatim policy by the replay tool's self-test (policy_replay.cpp, class_policy).
struct llama_moe_cache_lru_active {
    moe_cache_lru & p;
    std::vector<uint8_t> active; // [n_slots]
    std::vector<uint8_t> valid;  // [n_slots]
    int32_t n_active    = 0;
    int32_t n_suspended = 0;     // valid but not active

    explicit llama_moe_cache_lru_active(moe_cache_lru & p) : p(p) {}

    void init() {
        active.assign(p.n_slots, 1);
        valid.assign(p.n_slots, 1);
        n_active    = p.n_slots;
        n_suspended = 0;
    }

    void unlink(int32_t s) {
        const int c = p.list_of[s];
        if (p.prev[s] >= 0) { p.next[p.prev[s]] = p.next[s]; } else { p.head[c] = p.next[s]; }
        if (p.next[s] >= 0) { p.prev[p.next[s]] = p.prev[s]; } else { p.tail[c] = p.prev[s]; }
        p.prev[s] = p.next[s] = -1;
    }

    void link(int32_t s) {
        const int c = p.key_of[s] >= 0 ? p.list_of[s] : 0;
        p.list_of[s] = c;
        p.prev[s] = -1;
        p.next[s] = p.head[c];
        if (p.head[c] >= 0) { p.prev[p.head[c]] = s; } else { p.tail[c] = s; }
        p.head[c] = s;
    }

    void invalidate(int32_t s) {
        const int32_t key = p.key_of[s];
        if (key >= 0) {
            p.slot_map[p.key_layer(key)][p.key_expert(key)] = p.empty;
            p.key_of[s] = -1;
            p.n_filled--;
        }
    }

    // slots [first, first + count) become active and valid as given (an active slot is valid)
    void set_range(int32_t first, int32_t count, bool a, bool v) {
        GGML_ASSERT(first >= 0 && count >= 0 && first <= p.n_slots && count <= p.n_slots - first && (!a || v));
        for (int pass = 0; pass < 2; ++pass) { // filled slots first, so that the empty ones end up ahead of them in list 0
            for (int32_t s = first; s < first + count; ++s) {
                if (pass == 0) {
                    if (valid[s] && !v) { invalidate(s); }
                    if (active[s] && !a) { unlink(s); }
                }
                if (!active[s] && a && (p.key_of[s] < 0) == (pass == 1)) { link(s); }
            }
        }
        for (int32_t s = first; s < first + count; ++s) {
            n_suspended += int(v && !a) - int(valid[s] && !active[s]);
            n_active    += int(a) - int(active[s]);
            active[s] = a;
            valid[s]  = v;
        }
    }

    // the selected experts in suspended slots lose them; then the policy's plan, false if there are fewer active slots
    // than distinct experts
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<moe_cache_lru::fill> & fills, std::vector<moe_cache_lru::fill> & cpu, size_t & n_hit) {
        int32_t * slots = p.slot_map[il];
        size_t n_uniq = 0;
        if (++p.seen_gen == 0) { std::fill(p.seen.begin(), p.seen.end(), 0); p.seen_gen = 1; }
        for (size_t i = 0; i < n_ids; ++i) {
            if (p.seen[ids[i]] != p.seen_gen) { p.seen[ids[i]] = p.seen_gen; n_uniq++; }
            if (n_suspended && slots[ids[i]] < p.n_slots && !active[slots[ids[i]]]) { invalidate(slots[ids[i]]); }
        }
        if (n_uniq > (size_t) n_active) {
            return false;
        }
        return p.plan(il, ids, n_ids, n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit);
    }

    // up to count active slots in the order the policy would evict them for a layer outside the current plan: empty
    // slots, then filled ones by descending age/2^class (a merge over the class lists, each in LRU order)
    void ordered_victims(size_t count, std::vector<int32_t> & out) const {
        out.clear();
        for (int c = 0; c < moe_cache_lru::n_class; ++c) { // an invalidated slot can stay in the list of its old class
            for (int32_t s = p.head[c]; s >= 0 && out.size() < count; s = p.next[s]) {
                if (p.key_of[s] < 0) { out.push_back(s); }
            }
        }
        int32_t cursor[moe_cache_lru::n_class];
        for (int c = 0; c < moe_cache_lru::n_class; ++c) {
            cursor[c] = p.head[c];
        }
        while (out.size() < count) {
            int best = -1;
            double best_score = -1.0;
            for (int c = 0; c < moe_cache_lru::n_class; ++c) {
                while (cursor[c] >= 0 && p.key_of[cursor[c]] < 0) { cursor[c] = p.next[cursor[c]]; } // listed above
                if (cursor[c] < 0) { continue; }
                const int32_t key = p.key_of[cursor[c]];
                const double score = std::ldexp((double) (p.clock[p.key_layer(key)] - p.last_use[key]), -c);
                if (score > best_score) { best = c; best_score = score; }
            }
            if (best < 0) { break; }
            out.push_back(cursor[best]);
            cursor[best] = p.next[cursor[best]];
        }
    }
};
