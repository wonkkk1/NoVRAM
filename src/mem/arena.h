#ifndef NOVRAM_ARENA_H
#define NOVRAM_ARENA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#define NOVRAM_CACHE_LINE 64

typedef struct {
    uint8_t *base;    
    size_t   capacity; 
    size_t   offset;    
} nv_arena_t;

bool  nv_arena_init(nv_arena_t *arena, size_t capacity, bool lock_ram);
void *nv_arena_alloc(nv_arena_t *arena, size_t size, size_t align);
void  nv_arena_reset(nv_arena_t *arena);
void  nv_arena_free(nv_arena_t *arena);

#endif
