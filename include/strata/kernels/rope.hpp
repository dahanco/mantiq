// include/strata/kernels/rope.hpp - NEOX partial RoPE, host-callable (P2.S2).
//
// Pairing is NEOX: (i, i + n_rot/2), NOT the adjacent pair (2i, 2i+1).  The rotation is PARTIAL - only the
// first n_rot of head_dim are touched, 64 of 256 in this artifact - and the tail passes through.
//
// The cos/sin table is built on the HOST in float64 (see src/kernels/cuda/rope.cu for why) and the kernel is
// a pure rotation over it.  The table depends on (n_rot, theta, position) and not on the token, so it is worth
// caching; `build_rope_table` fills `max_pos` positions of `n_rot/2` pairs each.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_ROPE_HD __host__ __device__
#else
#define STRATA_ROPE_HD
#endif

namespace strata::kernels {

/// ONE NEOX PAIR: `(a, b) -> (a*c - b*s, a*s + b*c)`.
///
/// This exists so the pairing and the sign convention live in ONE place.  `rope_neox_apply` walks a whole row
/// with it, and `indexer_key_append`'s pooling kernel uses it to rotate the single pooled row it has just
/// written - two call sites that MUST agree, because the indexer's key is compared against query scores
/// downstream and a mismatched rotation produces a well-formed key pointing the wrong way.
///
/// It is `__host__ __device__` (the `f16_bits.hpp` pattern) rather than device-only so a host-side reference in
/// a test can call THE SAME function instead of transcribing it.  A transcription is exactly how the pairing
/// convention gets written down wrong.
///
/// In-place is safe: the caller writes both outputs from the two inputs it read, and under NEOX no two pairs
/// share an element (`i` pairs with `i + n_rot/2`, so the halves are disjoint).
STRATA_ROPE_HD inline void rope_neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab);

// `x` and `out` are (rows, head_dim) and `pos` is (rows,) - one position per row, so a batch of heads at
// different sequence positions is one call.  `cos_tab`/`sin_tab` are (max_pos, n_rot/2).  `out` may equal `x`.
//
// **`pos` IS A DEVICE ARRAY, NOT A HOST SCALAR**, and that is a graph-capture requirement rather than a style
// choice: a CUDA graph bakes kernel arguments in at capture time, so a host scalar position would replay the
// first token's value forever.  See the same note on `indexer_key_append` in `qsa.hpp`.
void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream);

/// KV-shift salvage staging, one attention layer at a time.  The pools are paged fp16
/// ([page][kv_head][page_size][head_dim], `page_table` null = identity) and `scratch_k`/`scratch_v` each hold
/// `len * n_kv_heads` rows of `head_dim` fp16.  Stage copies cells [old_pos, old_pos+len) out (so a pool reset
/// between the two calls, or an overlapping move, cannot clobber the source); write puts them at new_pos,
/// de-rotating K's NEOX pairs by (new_pos - old_pos) positions (`cos_d`/`sin_d` are that delta's per-pair
/// table, n_rot/2 floats on the device) and copying V plain.  False on a launch error (the caller falls back
/// or fails the turn, never continues on a half-moved block).
bool kv_shift_stage_layer(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                          int64_t page_size, int64_t n_kv_heads, int64_t head_dim, int64_t old_pos, int64_t len,
                          uint16_t* scratch_k, uint16_t* scratch_v, void* stream);
bool kv_shift_write_layer(const uint16_t* scratch_k, const uint16_t* scratch_v, uint16_t* k_pool,
                          uint16_t* v_pool, const int32_t* page_table, int64_t page_size, int64_t n_kv_heads,
                          int64_t head_dim, int64_t n_rot, int64_t new_pos, int64_t len, const float* cos_d,
                          const float* sin_d, void* stream);

}  // namespace strata::kernels
