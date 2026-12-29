#include "tensor.h"

static uint32_t rng_state = 123;

static inline uint32_t fast_rand(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

nv_ternary_layer_t *nv_layer_create(nv_arena_t *arena, uint32_t rows, uint32_t cols, bool is_training) {
    if(!arena || rows == 0 || cols == 0 || (cols % 32 != 0)) return NULL;

    nv_ternary_layer_t *layer = nv_arena_alloc(arena, sizeof(nv_ternary_layer_t), NOVRAM_CACHE_LINE);
    if(!layer) return NULL;

    layer->rows = rows;
    layer->cols = cols;
    layer->master_w = NULL;

    size_t packed_size = (size_t)rows * (cols / 4);
    layer->packed_w = nv_arena_alloc(arena, packed_size, NOVRAM_CACHE_LINE);
    if(!layer->packed_w) return NULL;

    if(is_training) {
        size_t master_size = (size_t)rows * cols * sizeof(int16_t);
        layer->master_w = nv_arena_alloc(arena, master_size, NOVRAM_CACHE_LINE);
        if (!layer->master_w) return NULL;

        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *p_row = layer->packed_w + (size_t)r * (cols / 4);
            int16_t *m_row = layer->master_w + (size_t)r * cols;

            for (uint32_t c = 0; c < cols; c += 4) {
                int8_t w[4];
                for (int k = 0; k < 4; k++) {
                    uint32_t rnd = fast_rand() % 3;
                    w[k] = (int8_t)rnd - 1;
                    m_row[c + k] = (int16_t)(w[k] * 64);
                }
                p_row[c / 4] = nv_pack4(w[0], w[1], w[2], w[3]);
            }
        }
    }
    return layer;
}
