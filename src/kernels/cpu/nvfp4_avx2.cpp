// src/kernels/cpu/nvfp4_avx2.cpp - AVX2 NVFP4 -> Q4_K slice conversion for the GGUF expert staging path
// (see expert_source.cpp's scalar version, which this mirrors value for value: ggml's dequantize_row_nvfp4
// with the .scale sidecar folded in, then the plain Q4_K block layout).  Run only where cpu_avx2_ok().
#include "strata/kernels/cpu/expert_layout.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu {
namespace {

float half_to_float_bits(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const int exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((man & 0x400) == 0) { man <<= 1; --e; }
            man &= 0x3FF;
            bits = sign | ((uint32_t) (e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xFFu << 23) | (man << 13);
    } else {
        bits = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint16_t float_to_half_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFF;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

float ue4m3_half_value(uint8_t x) {
    static const std::vector<float> tab = [] {
        std::vector<float> t(256, 0.0f);
        for (int i = 1; i < 0x7F; ++i) {
            const int e = (i >> 3) & 0xF, m = i & 7;
            t[(size_t) i] = (e == 0 ? m * std::ldexp(1.0f, -9)
                                    : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7)) * 0.5f;
        }
        return t;
    }();
    return tab[x];
}

int rne_int(float v) {
    const float r = v + 12582912.0f;
    int i;
    std::memcpy(&i, &r, sizeof i);
    return i - 0x4B400000;
}

}  // namespace

void nvfp4_to_q4k_slice_avx2(const uint8_t* src, int64_t n_values, float scale, uint8_t* dst) {
    static const uint8_t kv_bytes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 0xFF, 0xFE, 0xFD, 0xFC, 0xFA, 0xF8, 0xF4};
    const __m128i kv_tab = _mm_loadu_si128((const __m128i*) kv_bytes);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    float tmp[256];
    int32_t codes[64];

    for (int64_t base = 0; base < n_values; base += 256) {
        // ---- dequantize: 4 NVFP4 blocks (64 values each) into tmp[256], sidecar scale folded in
        for (int b = 0; b < 4; ++b) {
            const uint8_t* blk = src + (size_t) ((base / 64 + b) * 36);
            for (int s = 0; s < 4; ++s) {
                const __m256 dv = _mm256_set1_ps(ue4m3_half_value(blk[s]) * scale);
                const __m128i q = _mm_loadl_epi64((const __m128i*) (blk + 4 + s * 8));
                const __m128i lo = _mm_and_si128(q, mask0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask0f);
                const __m128i idx = _mm_or_si128(lo, _mm_slli_si128(hi, 8));
                const __m128i vals = _mm_shuffle_epi8(kv_tab, idx);
                float* o = tmp + b * 64 + s * 16;
                _mm256_storeu_ps(o, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), dv));
                _mm256_storeu_ps(o + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), dv));
            }
        }
        // ---- per-sub-block scales/mins (32 values each), the plain Q4_K layout
        float sub_scale[8], sub_shift[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float* p = tmp + 32 * j;
            __m256 mn = _mm256_loadu_ps(p), mx = mn;
            for (int r = 1; r < 4; ++r) {
                const __m256 v = _mm256_loadu_ps(p + 8 * r);
                mn = _mm256_min_ps(mn, v);
                mx = _mm256_max_ps(mx, v);
            }
            alignas(32) float red[8];
            _mm256_store_ps(red, mn);
            float lo = red[0];
            for (int i = 1; i < 8; ++i) lo = std::min(lo, red[i]);
            _mm256_store_ps(red, mx);
            float hi = red[0];
            for (int i = 1; i < 8; ++i) hi = std::max(hi, red[i]);
            const float shift = lo < 0.0f ? -lo : 0.0f;
            sub_scale[j] = (hi + shift) / 15.0f;
            sub_shift[j] = shift;
            if (sub_scale[j] > max_scale) max_scale = sub_scale[j];
            if (sub_shift[j] > max_min) max_min = sub_shift[j];
        }
        const uint16_t d_bits = float_to_half_bits(max_scale / 63.0f);
        const uint16_t dm_bits = float_to_half_bits(max_min / 63.0f);
        const float d = half_to_float_bits(d_bits), dmin = half_to_float_bits(dm_bits);
        int sc[8], mm[8];
        float inv_denom[8], add_min[8];
        for (int j = 0; j < 8; ++j) {
            sc[j] = d > 0.0f ? std::max(0, std::min(63, rne_int(sub_scale[j] / d))) : 0;
            mm[j] = dmin > 0.0f ? std::max(0, std::min(63, rne_int(sub_shift[j] / dmin))) : 0;
            const float denom = d * (float) sc[j];
            inv_denom[j] = denom > 0.0f ? 1.0f / denom : 0.0f;
            add_min[j] = dmin * (float) mm[j];
        }
        uint8_t* out = dst + (size_t) (base / 256) * 144;
        out[0] = (uint8_t) (d_bits & 0xFF);
        out[1] = (uint8_t) (d_bits >> 8);
        out[2] = (uint8_t) (dm_bits & 0xFF);
        out[3] = (uint8_t) (dm_bits >> 8);
        uint8_t S[12] = {0};
        for (int j = 0; j < 8; ++j) {
            if (j < 4) {
                S[j] = (uint8_t) sc[j];
                S[j + 4] = (uint8_t) mm[j];
            } else {
                S[j + 4] = (uint8_t) ((sc[j] & 0x0F) | ((mm[j] & 0x0F) << 4));
                S[j - 4] = (uint8_t) (S[j - 4] | ((sc[j] >> 4) << 6));
                S[j] = (uint8_t) (S[j] | ((mm[j] >> 4) << 6));
            }
        }
        std::memcpy(out + 4, S, 12);
        // ---- codes per 64-value chunk (two sub-blocks), nibbles packed lo|hi<<4
        for (int c = 0; c < 4; ++c) {
            for (int half = 0; half < 2; ++half) {
                const int sub = 2 * c + half;
                int32_t* cb = codes + half * 32;
                if (inv_denom[sub] <= 0.0f) {
                    std::memset(cb, 0, 32 * sizeof(int32_t));
                    continue;
                }
                const __m256 addv = _mm256_set1_ps(add_min[sub]);
                const __m256 invv = _mm256_set1_ps(inv_denom[sub]);
                const __m256i zero = _mm256_setzero_si256();
                const __m256i fifteen = _mm256_set1_epi32(15);
                for (int r = 0; r < 4; ++r) {
                    __m256 v = _mm256_loadu_ps(tmp + sub * 32 + 8 * r);
                    v = _mm256_mul_ps(_mm256_add_ps(v, addv), invv);
                    __m256i q = _mm256_cvtps_epi32(v);
                    q = _mm256_min_epi32(_mm256_max_epi32(q, zero), fifteen);
                    _mm256_storeu_si256((__m256i*) (cb + 8 * r), q);
                }
            }
            for (int j = 0; j < 32; ++j)
                out[16 + c * 32 + j] = (uint8_t) (codes[j] | (codes[32 + j] << 4));
        }
    }
}

}  // namespace strata::kernels::cpu
