#include "hal.h"
#include "../nn/tensor.h"
#include <string.h>

static inline int8_t unpack_2bit(uint8_t code) {
    if (code == NV_TERNARY_POS) return 1;
    if (code == NV_TERNARY_NEG) return -1;
    return 0;
}

static void scalar_forward(
    const uint8_t * restrict packed_w,
    const int8_t  * restrict x,
    int32_t       * restrict y,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t packed_cols = cols / 4;

    for (uint32_t r = 0; r < rows; r++) {
        int32_t sum = 0;
        const uint8_t *w_row = packed_w + (size_t)r * packed_cols;

        for (uint32_t c = 0; c < packed_cols; c++) {
            uint8_t byte = w_row[c];
            uint32_t base_idx = c * 4;

            for (uint32_t k = 0; k < 4; k++) {
                int8_t w = unpack_2bit((byte >> (k * 2)) & 0x03);
                if (w > 0)      sum += x[base_idx + k];
                else if (w < 0) sum -= x[base_idx + k];
            }
        }
        y[r] = sum;
    }
}

void nv_scalar_backward_input(
    const uint8_t * restrict packed_w,
    const int32_t * restrict dy,
    int32_t       * restrict dx,
    uint32_t rows,
    uint32_t cols
) {
    memset(dx, 0, cols * sizeof(int32_t));
    uint32_t packed_cols = cols / 4;

    for (uint32_t r = 0; r < rows; r++) {
        int32_t grad_y = dy[r];
        if (grad_y == 0) continue;

        const uint8_t *w_row = packed_w + (size_t)r * packed_cols;

        for (uint32_t c = 0; c < packed_cols; c++) {
            uint8_t byte = w_row[c];
            uint32_t base_idx = c * 4;

            for (uint32_t k = 0; k < 4; k++) {
                int8_t w = unpack_2bit((byte >> (k * 2)) & 0x03);
                if (w > 0)      dx[base_idx + k] += grad_y;
                else if (w < 0) dx[base_idx + k] -= grad_y;
            }
        }
    }
}

void nv_scalar_backward_update(
    uint8_t       * restrict packed_w,
    int16_t       * restrict master_w,
    const int8_t  * restrict x,
    const int32_t * restrict dy,
    uint32_t rows,
    uint32_t cols,
    int16_t  threshold,
    int8_t   lr_shift
) {
    uint32_t packed_cols = cols / 4;

    for (uint32_t r = 0; r < rows; r++) {
        int32_t grad_y = dy[r];
        int16_t *m_row = master_w + (size_t)r * cols;
        uint8_t *p_row = packed_w + (size_t)r * packed_cols;

        for (uint32_t c = 0; c < packed_cols; c++) {
            uint32_t base_idx = c * 4;
            int8_t new_w[4];

            for (uint32_t k = 0; k < 4; k++) {
                uint32_t idx = base_idx + k;
                int8_t in_x = x[idx];
                int32_t delta = 0;
                if (in_x > 0)      delta = grad_y;
                else if (in_x < 0) delta = -grad_y;

                int32_t updated = (int32_t)m_row[idx] - (delta >> lr_shift);

                if (updated > 32000)  updated = 32000;
                if (updated < -32000) updated = -32000;
                m_row[idx] = (int16_t)updated;

                int16_t dither = (int16_t)(((r * 131 + idx * 17) & 0x3F) - 32);
                int32_t noisy_w = updated + dither;

                if (noisy_w > threshold)       new_w[k] = 1;
                else if (noisy_w < -threshold) new_w[k] = -1;
                else                           new_w[k] = 0;
            }

            p_row[c] = nv_pack4(new_w[0], new_w[1], new_w[2], new_w[3]);
        }
    }
}


const nv_hal_ops_t nv_hal_scalar = {
    .name            = "scalar-c11",
    .forward_matvec  = scalar_forward,
    .backward_input  = nv_scalar_backward_input,
    .backward_update = nv_scalar_backward_update,
};

const nv_hal_ops_t *nv_hal_get_ops(void) {
#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx2")) {
        return &nv_hal_avx2;
    }
#endif
    return &nv_hal_scalar;
}
