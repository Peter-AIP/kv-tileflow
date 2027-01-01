#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC __attribute__((visibility("default")))
#endif

typedef struct {
    const uint8_t *key, *value;
    const uint16_t *ks, *kb, *vs, *vb;
} Tile;

static inline __m256 half8(const uint16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}

static inline float sum8(__m256 x) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    a = _mm_hadd_ps(a, a);
    return _mm_cvtss_f32(_mm_hadd_ps(a, a));
}

// Expand exactly eight codes. The final load cannot cross a tile boundary.
static inline __m256 expand(const uint8_t *p, int bits) {
    uint32_t word = 0;
    memcpy(&word, p, bits);
    __m256i shifts = bits == 4 ? _mm256_setr_epi32(0,4,8,12,16,20,24,28)
                               : _mm256_setr_epi32(0,2,4,6,8,10,12,14);
    __m256i lanes = _mm256_srlv_epi32(_mm256_set1_epi32((int)word), shifts);
    return _mm256_cvtepi32_ps(_mm256_and_si256(lanes, _mm256_set1_epi32((1 << bits)-1)));
}

PUBLIC void decode64(const float *query, float *out, int heads, int groups, float scale,
                     const Tile *tiles, int count, const uint16_t *pk, const uint16_t *pv,
                     int prefix, const uint16_t *tk, const uint16_t *tv, int tail) {
    for (int h = 0; h < heads; ++h) {
        const int kv = h / groups;
        __m256 q[8], acc[8];
        for (int d = 0; d < 8; ++d) {
            q[d] = _mm256_loadu_ps(query + h*64 + d*8);
            acc[d] = _mm256_setzero_ps();
        }
        float peak = -INFINITY, mass = 0;
        for (int b = -1; b <= count; ++b) {
            const Tile *t = b >= 0 && b < count ? tiles+b : NULL;
            const int length = t ? 64 : (b < 0 ? prefix : tail);
            __m256 weighted[8], offset = _mm256_setzero_ps();
            if (t) {
                for (int d = 0; d < 8; ++d) {
                    int i = kv*64+d*8;
                    weighted[d] = _mm256_mul_ps(q[d], half8(t->ks+i));
                    offset = _mm256_fmadd_ps(q[d], half8(t->kb+i), offset);
                }
            }
            for (int start = 0; start < length; start += 64) {
                int n = length-start < 64 ? length-start : 64;
                float scores[64], top = peak;
                for (int i = 0; i < n; ++i) {
                    int pos = kv*length + start+i;
                    __m256 dot = offset;
                    if (t) {
                        for (int d = 0; d < 8; ++d)
                            dot = _mm256_fmadd_ps(weighted[d], expand(t->key+pos*32+d*4,4), dot);
                    } else {
                        const uint16_t *k = (b < 0 ? pk : tk) + pos*64;
                        for (int d = 0; d < 8; ++d)
                            dot = _mm256_fmadd_ps(q[d], half8(k+d*8), dot);
                    }
                    scores[i] = sum8(dot)*scale;
                    if (scores[i] > top) top = scores[i];
                }
                // Rebase the previous partial softmax before adding this block.
                if (top > peak) {
                    float adjust = expf(peak-top);
                    mass *= adjust;
                    for (int d = 0; d < 8; ++d)
                        acc[d] = _mm256_mul_ps(acc[d], _mm256_set1_ps(adjust));
                    peak = top;
                }
                float bias = 0;
                for (int i = 0; i < n; ++i) {
                    int pos = kv*length + start+i;
                    float w = expf(scores[i]-peak);
                    mass += w;
                    if (t) {
                        bias += w*_cvtsh_ss(t->vb[pos]);
                        __m256 a = _mm256_set1_ps(w*_cvtsh_ss(t->vs[pos]));
                        for (int d = 0; d < 8; ++d)
                            acc[d] = _mm256_fmadd_ps(a, expand(t->value+pos*16+d*2,2), acc[d]);
                    } else {
                        const uint16_t *v = (b < 0 ? pv : tv) + pos*64;
                        for (int d = 0; d < 8; ++d)
                            acc[d] = _mm256_fmadd_ps(_mm256_set1_ps(w), half8(v+d*8), acc[d]);
                    }
                }
                if (t)
                    for (int d = 0; d < 8; ++d)
                        acc[d] = _mm256_add_ps(acc[d], _mm256_set1_ps(bias));
            }
        }
        for (int d = 0; d < 8; ++d)
            _mm256_storeu_ps(out+h*64+d*8, _mm256_div_ps(acc[d], _mm256_set1_ps(mass)));
    }
}
