#ifndef NOVRAM_THREADPOOL_H
#define NOVRAM_THREADPOOL_H

#include <stdint.h>
#include <stdbool.h>
#include "hal.h"

typedef struct nv_threadpool nv_threadpool_t;

nv_threadpool_t *nv_tp_create(uint32_t num_threads);

uint32_t nv_tp_num_threads(const nv_threadpool_t *tp);

void nv_tp_forward(
    nv_threadpool_t *tp,
    const nv_hal_ops_t *ops,
    const uint8_t * restrict packed_w,
    const int8_t  * restrict x,
    int32_t       * restrict y,
    uint32_t rows,
    uint32_t cols
);

void nv_tp_backward_update(
    nv_threadpool_t *tp,
    const nv_hal_ops_t *ops,
    uint8_t       * restrict packed_w,
    int16_t       * restrict master_w,
    const int8_t  * restrict x,
    const int32_t * restrict dy,
    uint32_t rows,
    uint32_t cols,
    int16_t  threshold,
    int8_t   lr_shift
);

void nv_tp_destroy(nv_threadpool_t *tp);

#endif // NOVRAM_THREADPOOL_H
