// include/strata/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in generate.cpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it (a 30K system prompt is ~30 s at ~1,000 tok/s);
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::conv_cache {

/// Word-wise FNV-1a over a token prefix: the identity a checkpoint is protected by (the serve layer's
/// `keep=` key carries these hashes for the paused sessions it wants kept). Word-wise, not byte-wise,
/// so the Python side computes the same value in one pass over the ids without a byte loop.
template <typename T>
inline uint64_t token_hash(const T* ids, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) ids[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename T>
inline uint64_t token_hash(const std::vector<T>& ids) {
    return token_hash(ids.data(), ids.size());
}

/// True when any prefix of `ids` hashes (token_hash) into the keep set: a conversation slot/sequence
/// whose cached tokens start with a paused session's seam prompt. One rolling pass over the ids.
template <typename T>
inline bool prefix_hash_in(const T* ids, size_t n, const uint64_t* keep, size_t nkeep) {
    if (keep == nullptr || nkeep == 0) return false;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) ids[i];
        h *= 1099511628211ull;
        for (size_t j = 0; j < nkeep; ++j)
            if (h == keep[j]) return true;
    }
    return false;
}

template <typename T>
inline bool prefix_hash_in(const std::vector<T>& ids, const uint64_t* keep, size_t nkeep) {
    return prefix_hash_in(ids.data(), ids.size(), keep, nkeep);
}

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so the scenarios can be walked by hand.
///
/// The two SHORTEST checkpoints are pinned (the root at 0 and the next at 1 - in practice the first
/// periodic checkpoint inside the stable prefix): a prompt that diverges inside a volatile system-prompt
/// tier (an agent harness rewriting its memory/skills block mid-system every turn) can mount neither the
/// root (saved after that tier) nor the seam, but an early periodic checkpoint still matches its prefix
/// exactly - and LRU would otherwise rotate precisely those early points away first.  With a budget
/// below four slots there is no room to pin two and keep a leaf apart, so only the root stays pinned.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 4 || n < 3) return cap < 2 || n < 2 ? 0 : 1;   // tight budget: root-only pin (the old rule)
    size_t v = 2;                     // the two shortest (0, 1) are pinned; least recent use among the rest
    for (size_t i = 3; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// As above, with per-item token hashes and a protected set (the serve layer's `keep=` hashes: the
/// seam checkpoints of sessions paused on a tool call). A protected item is skipped while any
/// unprotected candidate remains; if every candidate is protected the plain policy applies, so
/// eviction always makes progress. With no protected set this is exactly the overload above.
inline size_t eviction_victim(const uint64_t* stamps, const uint64_t* hashes,
                              const uint64_t* keep, size_t nkeep, size_t n, int64_t cap) {
    if (keep == nullptr || nkeep == 0 || hashes == nullptr) return eviction_victim(stamps, n, cap);
    const auto protected_item = [&](size_t i) {
        for (size_t j = 0; j < nkeep; ++j)
            if (hashes[i] == keep[j]) return true;
        return false;
    };
    const size_t first = cap >= 4 && n >= 3 ? 2 : (cap >= 2 && n >= 2) ? 1 : 0;   // two shortest pinned, as above
    size_t v = SIZE_MAX;
    for (size_t i = first; i < n; ++i)
        if (!protected_item(i) && (v == SIZE_MAX || stamps[i] < stamps[v])) v = i;
    if (v != SIZE_MAX) return v;
    v = first;                                            // all candidates protected: plain LRU
    for (size_t i = first + 1; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

}  // namespace strata::program::conv_cache
