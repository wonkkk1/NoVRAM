#if defined(__x86_64__) || defined(_M_X64)

#include "hal.h"
#include "../nn/tensor.h"
#include <immintrin.h>

static inline __m256i unpack_32weights_avx2(const uint8_t *p) {
    int8_t tmp[32] __attribute__((aligned(32)));

    for (int b = 0; b < 8; b++) {
        uint8_t byte = p[b];
        for (int k = 0; k < 4; k++) {
            uint8_t code = (byte >> (k * 2)) & 0x03;
            if (code == NV_TERNARY_POS)      tmp[b * 4 + k] = 1;
            else if (code == NV_TERNARY_NEG) tmp[b * 4 + k] = -1;
            else                             tmp[b * 4 + k] = 0;
        }
    }

    return _mm256_load_si256((const __m256i *)tmp);
}
static void avx2_forward(
    const uint8_t * restrict packed_w,
    const int8_t  * restrict x,
    int32_t       * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t packed_cols = cols / 4;
    const __m256i v_ones = _mm256_set1_epi16(1);

    for (uint32_t r = 0; r < rows; r++) {
        __m256i v_acc = _mm256_setzero_si256();
        const uint8_t *w_row = packed_w + (size_t)r * packed_cols;

        for (uint32_t c = 0; c < cols; c += 32) {
            __m256i v_x = _mm256_loadu_si256((const __m256i *)(x + c));
            __m256i v_w = unpack_32weights_avx2(w_row + (c / 4));

            __m256i v_signed = _mm256_sign_epi8(v_x, v_w);

            __m256i v_lo16  = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v_signed));
            __m256i v_hi16  = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v_signed, 1));
            __m256i v_sum16 = _mm256_add_epi16(v_lo16, v_hi16);

            v_acc = _mm256_add_epi32(v_acc, _mm256_madd_epi16(v_sum16, v_ones));
        }

        int32_t partial[8] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)partial, v_acc);

        int32_t sum = 0;
        for (int i = 0; i < 8; i++) {
            sum += partial[i];
        }
        y[r] = sum;
    }
}

const nv_hal_ops_t nv_hal_avx2 = {
    .name            = "avx2-zen2",
    .forward_matvec  = avx2_forward,
    .backward_input  = nv_scalar_backward_input,
    .backward_update = nv_scalar_backward_update,
};


#endif 