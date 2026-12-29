#define _GNU_SOURCE
#include "threadpool.h"
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

typedef enum {
    JOB_NONE = 0,
    JOB_FORWARD,
    JOB_UPDATE
} nv_job_type_t;

struct nv_threadpool {
    pthread_t *threads;
    uint32_t num_threads;

    pthread_mutex_t lock;
    pthread_cond_t  cond_start;
    pthread_cond_t  cond_done;

    uint32_t job_id;
    uint32_t active_workers;
    bool stop;

    nv_job_type_t job_type;
    const nv_hal_ops_t *ops;
    uint8_t       *packed_w;
    int16_t       *master_w;
    const int8_t  *x;
    const int32_t *dy;
    int32_t       *y;
    uint32_t rows;
    uint32_t cols;
    int16_t  threshold;
    int8_t   lr_shift;
};

typedef struct {
    nv_threadpool_t *tp;
    uint32_t tid;
} worker_arg_t;

static void execute_slice(nv_threadpool_t *tp, uint32_t tid) {
    uint32_t rows_per_thread = (tp->rows + tp->num_threads - 1) / tp->num_threads;
    uint32_t start_row = tid * rows_per_thread;
    if (start_row >= tp->rows) return;

    uint32_t end_row = start_row + rows_per_thread;
    if (end_row > tp->rows) end_row = tp->rows;
    uint32_t slice_rows = end_row - start_row;

    size_t packed_offset = (size_t)start_row * (tp->cols / 4);

    if (tp->job_type == JOB_FORWARD) {
        tp->ops->forward_matvec(
            tp->packed_w + packed_offset,
            tp->x,
            tp->y + start_row,
            slice_rows,
            tp->cols
        );
    } else if (tp->job_type == JOB_UPDATE) {
        size_t master_offset = (size_t)start_row * tp->cols;
        tp->ops->backward_update(
            tp->packed_w + packed_offset,
            tp->master_w + master_offset,
            tp->x,
            tp->dy + start_row,
            slice_rows,
            tp->cols,
            tp->threshold,
            tp->lr_shift
        );
    }
}

static void *worker_loop(void *arg) {
    worker_arg_t *warg = (worker_arg_t *)arg;
    nv_threadpool_t *tp = warg->tp;
    uint32_t tid = warg->tid;
    free(warg);

    uint32_t last_job_id = 0;

    while (true) {
        pthread_mutex_lock(&tp->lock);
        while (!tp->stop && tp->job_id == last_job_id) {
            pthread_cond_wait(&tp->cond_start, &tp->lock);
        }
        if (tp->stop) {
            pthread_mutex_unlock(&tp->lock);
            break;
        }
        last_job_id = tp->job_id;
        pthread_mutex_unlock(&tp->lock);

        execute_slice(tp, tid);

        pthread_mutex_lock(&tp->lock);
        tp->active_workers--;
        if (tp->active_workers == 0) {
            pthread_cond_signal(&tp->cond_done);
        }
        pthread_mutex_unlock(&tp->lock);
    }

    return NULL;
}

nv_threadpool_t *nv_tp_create(uint32_t num_threads) {
    if (num_threads == 0) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        num_threads = (cpus > 0) ? (uint32_t)cpus : 1;
    }

    nv_threadpool_t *tp = calloc(1, sizeof(nv_threadpool_t));
    if (!tp) return NULL;

    tp->num_threads = num_threads;
    pthread_mutex_init(&tp->lock, NULL);
    pthread_cond_init(&tp->cond_start, NULL);
    pthread_cond_init(&tp->cond_done, NULL);

    if (num_threads > 1) {
        tp->threads = calloc(num_threads - 1, sizeof(pthread_t));
        if (!tp->threads) {
            free(tp);
            return NULL;
        }
        for (uint32_t i = 1; i < num_threads; i++) {
            worker_arg_t *warg = malloc(sizeof(worker_arg_t));
            warg->tp = tp;
            warg->tid = i;
            pthread_create(&tp->threads[i - 1], NULL, worker_loop, warg);
        }
    }

    return tp;
}

uint32_t nv_tp_num_threads(const nv_threadpool_t *tp) {
    return tp ? tp->num_threads : 1;
}

static void dispatch_job(nv_threadpool_t *tp) {
    if (tp->num_threads <= 1) {
        execute_slice(tp, 0);
        return;
    }

    pthread_mutex_lock(&tp->lock);
    tp->active_workers = tp->num_threads - 1;
    tp->job_id++;
    pthread_cond_broadcast(&tp->cond_start);
    pthread_mutex_unlock(&tp->lock);

    execute_slice(tp, 0);

    pthread_mutex_lock(&tp->lock);
    while (tp->active_workers > 0) {
        pthread_cond_wait(&tp->cond_done, &tp->lock);
    }
    pthread_mutex_unlock(&tp->lock);
}

void nv_tp_forward(
    nv_threadpool_t *tp, const nv_hal_ops_t *ops,
    const uint8_t * restrict packed_w, const int8_t * restrict x, int32_t * restrict y,
    uint32_t rows, uint32_t cols
) {
    tp->job_type = JOB_FORWARD;
    tp->ops = ops;
    tp->packed_w = (uint8_t *)packed_w;
    tp->x = x;
    tp->y = y;
    tp->rows = rows;
    tp->cols = cols;
    dispatch_job(tp);
}

void nv_tp_backward_update(
    nv_threadpool_t *tp, const nv_hal_ops_t *ops,
    uint8_t * restrict packed_w, int16_t * restrict master_w,
    const int8_t * restrict x, const int32_t * restrict dy,
    uint32_t rows, uint32_t cols, int16_t threshold, int8_t lr_shift
) {
    tp->job_type = JOB_UPDATE;
    tp->ops = ops;
    tp->packed_w = packed_w;
    tp->master_w = master_w;
    tp->x = x;
    tp->dy = dy;
    tp->rows = rows;
    tp->cols = cols;
    tp->threshold = threshold;
    tp->lr_shift = lr_shift;
    dispatch_job(tp);
}

void nv_tp_destroy(nv_threadpool_t *tp) {
    if (!tp) return;

    if (tp->num_threads > 1) {
        pthread_mutex_lock(&tp->lock);
        tp->stop = true;
        pthread_cond_broadcast(&tp->cond_start);
        pthread_mutex_unlock(&tp->lock);

        for (uint32_t i = 1; i < tp->num_threads; i++) {
            pthread_join(tp->threads[i - 1], NULL);
        }
        free(tp->threads);
    }

    pthread_mutex_destroy(&tp->lock);
    pthread_cond_destroy(&tp->cond_start);
    pthread_cond_destroy(&tp->cond_done);
    free(tp);
}
