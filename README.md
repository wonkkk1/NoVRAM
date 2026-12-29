# NoVRAM

**Train and run neural networks on any CPU. Zero GPU. Pure C11.**

NoVRAM is an ultra-lightweight, zero-dependency C engine designed to train and run 1.58-bit ternary neural networks (`-1, 0, +1`) directly on standard CPUs without graphics cards, heavy frameworks, or matrix multiplications.

## Core Principles
- **Zero GPU & Zero Multiplication:** Uses 1.58-bit ternary weights packed 4-per-byte and SIMD (`AVX2`/`NEON`) addition/subtraction kernels.
- **Zero-Allocation Runtime:** Cache-line aligned (64B) linear memory arena with `mlock` support.
- **Zero-Copy Storage:** Custom 64-byte aligned `.nvr` binary format mapped directly via `mmap`.

## Build
```bash
make
```
