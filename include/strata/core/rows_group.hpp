// include/strata/core/rows_group.hpp - the routed experts of several decode rows, each distinct one once.
//
// The multi-rows decode (GLM's `multi_rows`, and the qwen35moe row path being built) routes every row of a step
// first, then runs each DISTINCT routed expert once for all the rows that chose it.  This is the CPU half of that
// decision: given `n_rows * k` routed ids (row-major, `k` ids per row), it returns
//
//   * `experts` - the distinct ids, ascending: the experts a grouped kernel launches, one each;
//   * `slot`    - `n_rows * k` entries; `slot[r*k + j]` is the index into `experts` of row r's j-th route
//                 (or -1 for an id below 0, which the router leaves as a disabled slot);
//   * `hits`    - per expert in `experts`, how many row-slots chose it (the scatter count of its output).
//
// Pure C++, no CUDA: the arithmetic is the point and it is unit-tested (tests/core/rows_group_test.cpp).  The
// arithmetic of each expert's output stays the per-row kernels'; grouping only changes HOW MANY TIMES the weights
// are read, not the bits any row receives.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

struct RowsGroup {
    std::vector<int32_t> experts;   ///< distinct routed ids, ascending
    std::vector<int32_t> slot;      ///< n_rows*k: index into `experts`, or -1 for an id < 0
    std::vector<int32_t> hits;      ///< per expert: how many row-slots chose it
};

/// `ids` is `n_rows * k` routed expert ids, row-major.  Ids below 0 are skipped (slot -1); the caller guarantees
/// ids < the model's expert count (the router does).  Returns empty vectors for no rows/no routes.
inline RowsGroup group_rows(const int32_t* ids, int n_rows, int k, int n_expert) {
    RowsGroup out;
    const int n_route = n_rows > 0 && k > 0 ? n_rows * k : 0;
    if (n_route == 0) return out;
    std::vector<int32_t> sorted;
    sorted.reserve((size_t) n_route);
    for (int i = 0; i < n_route; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && (n_expert <= 0 || e < n_expert)) sorted.push_back(e);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    out.experts = std::move(sorted);
    out.slot.assign((size_t) n_route, -1);
    out.hits.assign(out.experts.size(), 0);
    for (int i = 0; i < n_route; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || (n_expert > 0 && e >= n_expert)) continue;
        const auto it = std::lower_bound(out.experts.begin(), out.experts.end(), e);
        const int32_t at = (int32_t) (it - out.experts.begin());
        out.slot[(size_t) i] = at;
        ++out.hits[(size_t) at];
    }
    return out;
}

}  // namespace strata::core
