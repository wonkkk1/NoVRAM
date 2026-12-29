#ifndef NOVRAM_TENSOR_H
#define NOVRAM_TENSOR_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "../mem/arena.h"

#define NV_TERNARY_ZERO 0x00 //00 = 0
#define NV_TERNARY_POS 0x01 //01 = +1
#define NV_TERNARY_NEG 0x2 //10 = -1

typedef struct 
{
    uint32_t rows; //N OUTPUT NEURONS
    uint32_t cols; //N INPUT NEURONS 
    uint8_t *packed_w;
    int16_t *master_w;
} nv_ternary_layer_t;

static inline uint8_t nv_pack4(int8_t w0, int8_t w1, int8_t w2, int8_t w3) {
    uint8_t b0 = (w0 > 0) ? NV_TERNARY_POS : ((w0 < 0) ? NV_TERNARY_NEG : NV_TERNARY_ZERO);
    uint8_t b1 = (w1 > 0) ? NV_TERNARY_POS : ((w1 < 0) ? NV_TERNARY_NEG : NV_TERNARY_ZERO);
    uint8_t b2 = (w2 > 0) ? NV_TERNARY_POS : ((w2 < 0) ? NV_TERNARY_NEG : NV_TERNARY_ZERO);
    uint8_t b3 = (w3 > 0) ? NV_TERNARY_POS : ((w3 < 0) ? NV_TERNARY_NEG : NV_TERNARY_ZERO);

    return (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
}

nv_ternary_layer_t *nv_layer_create(nv_arena_t *arena, uint32_t rows, uint32_t cols, bool is_training);

#endif