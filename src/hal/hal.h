#ifndef NOVRAM_HAL_H
#define NOVRAM_HAL_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    const char *name;

    void (*forward_matvec)(
        const uint8_t * restrict packed_w,
        const int8_t  * restrict x,
        int32_t       * restrict y,
        uint32_t rows,
        uint32_t cols
    );

    void (*backward_input)(
        const uint8_t * restrict packed_w,
        const int32_t * restrict dy,
        int32_t       * restrict dx,
        uint32_t rows,
        uint32_t cols
    );

    void (*backward_update)(
        uint8_t       * restrict packed_w,
        int16_t       * restrict master_w,
        const int8_t  * restrict x,
        const int32_t * restrict dy,
        uint32_t rows,
        uint32_t cols,
        int16_t  threshold,
        int8_t   lr_shift
    );
} nv_hal_ops_t;

const nv_hal_ops_t *nv_hal_get_ops(void);
extern const nv_hal_ops_t nv_hal_scalar;

#if defined(__x86_64__) || defined(_M_X64)
void nv_scalar_backward_input(const uint8_t * restrict packed_w, const int32_t * restrict dy, int32_t * restrict dx, uint32_t rows, uint32_t cols);
void nv_scalar_backward_update(uint8_t * restrict packed_w, int16_t * restrict master_w, const int8_t * restrict x, const int32_t * restrict dy, uint32_t rows, uint32_t cols, int16_t threshold, int8_t lr_shift);

extern const nv_hal_ops_t nv_hal_avx2;
#endif


#endif
