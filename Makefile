CC      := gcc
CFLAGS  := -std=c11 -Wall -Wextra -Werror -O3 -march=native -Iinclude -Isrc -pthread
LDFLAGS := -lpthread -lm

SRC := src/mem/arena.c src/nn/tensor.c src/hal/hal_scalar.c src/hal/hal_avx2.c src/hal/threadpool.c
OBJ := $(SRC:.c=.o)

all: libnovram.a

libnovram.a: $(OBJ)
	ar rcs $@ $^

test: libnovram.a tests/test_train.c
	$(CC) $(CFLAGS) tests/test_train.c libnovram.a $(LDFLAGS) -o test_train
	./test_train

bench: $(OBJ) tests/bench_hal.c
	$(CC) $(CFLAGS) $(OBJ) tests/bench_hal.c -o bench_hal
	./bench_hal


%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) libnovram.a test_train

.PHONY: all test clean
