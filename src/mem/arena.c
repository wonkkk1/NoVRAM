#define _POSIX_C_SOURCE 200112L
#include "arena.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static inline size_t align_up(size_t val, size_t align) {
    return (val + (align -1)) & ~(align - 1); 
}

bool nv_arena_init(nv_arena_t *arena, size_t capacity, bool lock_ram) {
    if (!arena || capacity == 0) return false;

    size_t aligned_cap = align_up(capacity, NOVRAM_CACHE_LINE);
    void *ptr = aligned_alloc(NOVRAM_CACHE_LINE, aligned_cap);
    if(!ptr) return false;

    memset(ptr, 0, aligned_cap);

    if(lock_ram) {
        mlock(ptr, aligned_cap);
    }

    arena->base = (uint8_t *)ptr;
    arena->capacity = aligned_cap;
    arena->offset = 0;
    return true;
}

void *nv_arena_alloc(nv_arena_t *arena, size_t size, size_t align) {
    if(!arena || !arena->base || size == 0) return NULL;
    if(align == 0) align = NOVRAM_CACHE_LINE;

    size_t current_addr = (size_t)(arena->base + arena->offset);
    size_t aligned_addr = align_up(current_addr, align);
    size_t padding = aligned_addr - current_addr;

    if(arena->offset + padding + size > arena->capacity) return NULL;

    arena->offset += padding + size;
    return (void *)aligned_addr;
}

void nv_arena_reset(nv_arena_t *arena) {
    if (arena) arena->offset = 0;
}

void nv_arena_free(nv_arena_t *arena) {
    if(arena && arena->base) {
        munlock(arena->base, arena->capacity);
        free(arena->base);
        arena->base = NULL;
        arena->capacity = 0;
        arena->offset = 0;
    }
}