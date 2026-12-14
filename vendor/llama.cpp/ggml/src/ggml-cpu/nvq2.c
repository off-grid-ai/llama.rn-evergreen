// NVQ2 (Off Grid AI): dot products of one NVQ2 row with up to NVQ2_MAX_Y Q8_K activation rows.
// Each 64-weight chunk is decoded once (a 16-entry codebook lookup) and reused for every activation row,
// so prompt batches pay the decode once per weight. Layout: see block_nvq2 in ggml-common.h.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "nvq2.h"

#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX2__)
static inline int hsum_i32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}
#endif

void ggml_nvq2_vec_dot_multi(int n, const void * GGML_RESTRICT vx, const int8_t * GGML_RESTRICT books,
                             const void * const * GGML_RESTRICT vy, int ny, float * GGML_RESTRICT s) {
    GGML_ASSERT(n % QK_NVQ2 == 0 && ny >= 1 && ny <= NVQ2_MAX_Y);
    const block_nvq2 * GGML_RESTRICT x = (const block_nvq2 *) vx;
    const int nb = n / QK_NVQ2;
    float accf[NVQ2_MAX_Y];
    for (int t = 0; t < ny; t++) accf[t] = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
#if defined(__AVX2__)
        const __m128i m4 = _mm_set1_epi8(15);
        __m256i acc[NVQ2_MAX_Y];
        for (int t = 0; t < ny; t++) acc[t] = _mm256_setzero_si256();
        for (int c = 0; c < 4; c++) {
            const uint8_t mb = x[ib].meta[c];
            const int8_t * cb = books + (mb >> 4) * 32;
            const __m128i c0 = _mm_loadu_si128((const __m128i *) cb), c1 = _mm_loadu_si128((const __m128i *) (cb + 16));
            const __m128i code = _mm_loadu_si128((const __m128i *) (x[ib].qs + 16*c));
            const __m128i lo = _mm_and_si128(code, m4), hi = _mm_and_si128(_mm_srli_epi16(code, 4), m4);
            const __m256i w01 = _mm256_set_m128i(_mm_shuffle_epi8(c1, lo), _mm_shuffle_epi8(c0, lo)); // w[0..15]  | w[16..31]
            const __m256i w23 = _mm256_set_m128i(_mm_shuffle_epi8(c1, hi), _mm_shuffle_epi8(c0, hi)); // w[32..47] | w[48..63]
            const __m256i a01 = _mm256_sign_epi8(w01, w01), a23 = _mm256_sign_epi8(w23, w23);
            const __m256i sc  = _mm256_set1_epi16(1 + (mb & 15));
            for (int t = 0; t < ny; t++) {
                const int8_t * yq = ((const block_q8_K *) vy[t])[ib].qs + 64*c;
                const __m256i y01 = _mm256_loadu_si256((const __m256i *) yq), y23 = _mm256_loadu_si256((const __m256i *) (yq + 32));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a01, _mm256_sign_epi8(y01, w01)), sc),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(a23, _mm256_sign_epi8(y23, w23)), sc)));
            }
        }
        for (int t = 0; t < ny; t++) {
            accf[t] += d * ((const block_q8_K *) vy[t])[ib].d * (float) hsum_i32_8(acc[t]);
        }
#elif defined(__ARM_FEATURE_DOTPROD)
        const uint8x16_t m4 = vdupq_n_u8(15);
        int32x4_t acc[NVQ2_MAX_Y];
        for (int t = 0; t < ny; t++) acc[t] = vdupq_n_s32(0);
        for (int c = 0; c < 4; c++) {
            const uint8_t mb = x[ib].meta[c];
            const int8_t * cb = books + (mb >> 4) * 32;
            const int8x16_t t0 = vld1q_s8(cb), t1 = vld1q_s8(cb + 16);
            const uint8x16_t v = vld1q_u8(x[ib].qs + 16*c), lo = vandq_u8(v, m4), hi = vshrq_n_u8(v, 4);
            const int8x16_t w0 = vqtbl1q_s8(t0, lo), w1 = vqtbl1q_s8(t1, lo), w2 = vqtbl1q_s8(t0, hi), w3 = vqtbl1q_s8(t1, hi);
            const int sc = 1 + (mb & 15);
            for (int t = 0; t < ny; t++) {
                const int8_t * yq = ((const block_q8_K *) vy[t])[ib].qs + 64*c;
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(yq));
                p = vdotq_s32(p, w1, vld1q_s8(yq + 16));
                p = vdotq_s32(p, w2, vld1q_s8(yq + 32));
                p = vdotq_s32(p, w3, vld1q_s8(yq + 48));
                acc[t] = vmlaq_n_s32(acc[t], p, sc);
            }
        }
        for (int t = 0; t < ny; t++) {
            accf[t] += d * ((const block_q8_K *) vy[t])[ib].d * (float) vaddvq_s32(acc[t]);
        }
#else
        for (int t = 0; t < ny; t++) {
            const block_q8_K * y = (const block_q8_K *) vy[t] + ib;
            int acc = 0;
            for (int c = 0; c < 4; c++) {
                const uint8_t mb = x[ib].meta[c];
                const int8_t * cb = books + (mb >> 4) * 32;
                const int8_t * yq = y->qs + 64*c;
                int p = 0;
                for (int j = 0; j < 16; j++) {
                    const int lo = x[ib].qs[16*c + j] & 15, hi = x[ib].qs[16*c + j] >> 4;
                    p += cb[lo] * yq[j] + cb[16 + lo] * yq[16 + j] + cb[hi] * yq[32 + j] + cb[16 + hi] * yq[48 + j];
                }
                acc += p * (1 + (mb & 15));
            }
            accf[t] += d * y->d * (float) acc;
        }
#endif
    }
    for (int t = 0; t < ny; t++) s[t] = accf[t];
}

void ggml_nvq2_dequantize_row(int n, const void * GGML_RESTRICT vx, const int8_t * GGML_RESTRICT books, float * GGML_RESTRICT y) {
    GGML_ASSERT(n % QK_NVQ2 == 0);
    const block_nvq2 * x = (const block_nvq2 *) vx;
    for (int ib = 0; ib < n / QK_NVQ2; ib++) {
        const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
        for (int c = 0; c < 4; c++) {
            const uint8_t mb = x[ib].meta[c];
            const int8_t * cb = books + (mb >> 4) * 32;
            const float ds = d * (float) (1 + (mb & 15));
            float * o = y + ib*QK_NVQ2 + 64*c;
            for (int j = 0; j < 16; j++) {
                const int lo = x[ib].qs[16*c + j] & 15, hi = x[ib].qs[16*c + j] >> 4;
                o[j] = ds * cb[lo]; o[16 + j] = ds * cb[16 + lo]; o[32 + j] = ds * cb[hi]; o[48 + j] = ds * cb[16 + hi];
            }
        }
    }
}
