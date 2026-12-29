#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/mem/arena.h"
#include "../src/nn/tensor.h"
#include "../src/hal/hal.h"
#include "../src/hal/threadpool.h"

#define BENCH_ROWS  1024
#define BENCH_COLS  2048
#define ITERATIONS  500

static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int main(void) {
    nv_arena_t arena;
    if (!nv_arena_init(&arena, 16 * 1024 * 1024, false)) {
        fprintf(stderr, "Arena init failed\n");
        return 1;
    }

    nv_ternary_layer_t *layer = nv_layer_create(&arena, BENCH_ROWS, BENCH_COLS, true);
    int8_t  *x        = nv_arena_alloc(&arena, BENCH_COLS * sizeof(int8_t), NOVRAM_CACHE_LINE);
    int32_t *y_scalar = nv_arena_alloc(&arena, BENCH_ROWS * sizeof(int32_t), NOVRAM_CACHE_LINE);
    int32_t *y_avx2   = nv_arena_alloc(&arena, BENCH_ROWS * sizeof(int32_t), NOVRAM_CACHE_LINE);
    int32_t *y_mt     = nv_arena_alloc(&arena, BENCH_ROWS * sizeof(int32_t), NOVRAM_CACHE_LINE);

    for (uint32_t i = 0; i < BENCH_COLS; i++) {
        x[i] = (int8_t)((i % 31) - 15);
    }

    const nv_hal_ops_t *scalar = &nv_hal_scalar;
    const nv_hal_ops_t *fast   = nv_hal_get_ops();
    nv_threadpool_t *tp        = nv_tp_create(0); 

    scalar->forward_matvec(layer->packed_w, x, y_scalar, BENCH_ROWS, BENCH_COLS);
    fast->forward_matvec(layer->packed_w, x, y_avx2, BENCH_ROWS, BENCH_COLS);
    nv_tp_forward(tp, fast, layer->packed_w, x, y_mt, BENCH_ROWS, BENCH_COLS);

    for (uint32_t r = 0; r < BENCH_ROWS; r++) {
        if (y_scalar[r] != y_avx2[r] || y_scalar[r] != y_mt[r]) {
            fprintf(stderr, "MISMATCH at row %u: scalar=%d, avx2=%d, mt=%d\n",
                    r, y_scalar[r], y_avx2[r], y_mt[r]);
            nv_tp_destroy(tp);
            nv_arena_free(&arena);
            return 1;
        }
    }
    printf("[OK] Bit-exact verification passed across %u threads! (%u x %u weights)\n\n",
           nv_tp_num_threads(tp), BENCH_ROWS, BENCH_COLS);

    double t0 = get_time_ms();
    for (int it = 0; it < ITERATIONS; it++) {
        scalar->forward_matvec(layer->packed_w, x, y_scalar, BENCH_ROWS, BENCH_COLS);
    }
    double t_scalar = get_time_ms() - t0;

    double t1 = get_time_ms();
    for (int it = 0; it < ITERATIONS; it++) {
        fast->forward_matvec(layer->packed_w, x, y_avx2, BENCH_ROWS, BENCH_COLS);
    }
    double t_fast = get_time_ms() - t1;

    double t2 = get_time_ms();
    for (int it = 0; it < ITERATIONS; it++) {
        nv_tp_forward(tp, fast, layer->packed_w, x, y_mt, BENCH_ROWS, BENCH_COLS);
    }
    double t_mt = get_time_ms() - t2;

    printf("1. Backend [%s] (1 thread):  %8.2f ms\n", scalar->name, t_scalar);
    printf("2. Backend [%s] (1 thread):   %8.2f ms (%.2fx vs scalar)\n",
           fast->name, t_fast, t_scalar / t_fast);
    printf("3. Backend [%s] (%u threads):  %8.2f ms (%.2fx vs scalar)\n",
           fast->name, nv_tp_num_threads(tp), t_mt, t_scalar / t_mt);

    nv_tp_destroy(tp);
    nv_arena_free(&arena);
    return 0;
}
