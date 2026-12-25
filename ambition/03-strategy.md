# 03. Strategy

*December 2026*

Any portable GPU compute runtime needs a clear engineering position relative to CUDA, PyTorch, and vendor SDKs. The author of `ironwooda` contributed to NVIDIA's `cuda-oxide` compiler (which lowers idiomatic Rust to PTX) and works daily with both a 16 GB Jetson Orin NX Super and a 128 GB Blackwell Jetson Thor. Building a portable runtime from scratch reflects direct experience with both the strengths and the limits of NVIDIA's stack.

## Market Boundaries

Contesting NVIDIA on peak throughput on NVIDIA silicon is closed. NVIDIA controls the hardware architecture, the PTX compiler, cuBLAS, cuDNN, and two decades of engineering training shaped by Kirk and Hwu's *Programming Massively Parallel Processors*. Competing with PyTorch on datacenter CUDA machines is closed for the same reason: engineers on H100 or Blackwell systems already have tuned vendor operators and official Rust support through `cuda-oxide`.

Outside NVIDIA datacenters, however, the situation reverses. Embedded Linux boards built on ARM Mali GPUs, Qualcomm Snapdragon and Adreno devices, Intel and AMD integrated laptops, headless Linux machines without display servers, and macOS systems run no CUDA and have weak or CPU-bound GPU compute tooling. General graphics abstractions such as `wgpu` introduce large dependency graphs while hiding the hardware properties that determine performance, such as warp width, cache-line coalescing, and register blocking.

In that underserved space, a zero-dependency Rust runtime with automatic hardware discovery, rigorous numerical verification, and a built-in multi-core CPU fallback occupies a clear position. The objective is one inspectable Rust codebase, zero build-time C++ toolchains, and verified numerics spanning five orders of magnitude of hardware, from a single-core Mali-G52 single-board computer up to a 128 GB Blackwell Thor.

## Teaching Parallel Architecture Alongside the Runtime

*Programming Massively Parallel Processors* had lasting impact because it taught the physical execution model of parallel silicon: lockstep warps, coalesced cache lines, shared-memory tiling, register blocking, and occupancy. The vendor syntax was incidental; once a student understands why a `4 x 4` register micro-tile cuts DRAM traffic by an order of magnitude, that reasoning transfers to every GPU architecture.

`ironwooda` pairs its runtime with a companion engineering book built on the same principle. Demonstrating on physical hardware that identical register-tiling code lifts `1024 x 1024` throughput from `1.07` to `8.47 GFLOP/s` on a single-core Mali-G52 and from `25.5` to `345 GFLOP/s` on an integrated Intel Iris Plus establishes a concrete lesson for students and practicing engineers: tenfold speedups come from matching algorithms to the memory hierarchy rather than from proprietary vendor lock-in.

## Avoiding Hidden Performance Cliffs

High-level compute libraries commonly fail in one recognizable way. Small examples look clean, a larger workload triggers an unannounced fallback or host synchronization stall that forfeits an order of magnitude in speed, and engineers abandon the library for low-level vendor APIs.

An abstraction that conceals its hardware preconditions is less useful than a lower-level interface that states them plainly. `ironwooda` avoids hidden cliffs through three connected contracts. First, `MatmulAlgo` states the exact alignment multiples (`m % 32 == 0, k % 8 == 0, n % 32 == 0`) required by `RegTiled32` and documents when execution falls back to `SharedTiled8`. Second, whenever `Expr` cannot express an algorithm (such as a reduction, a raymarching loop, or a spatial hash), `kernel!` provides direct thread-indexed control without forcing callers out of the crate. Third, benchmarks and tests pair wall-clock throughput with `max_err` and relative L2 error against a host CPU reference, ensuring that fast but numerically broken kernels cannot pass unnoticed.

## Position

`ironwooda` does not contest cuBLAS on NVIDIA cards. It brings rigorous, inspectable, high-performance parallel computing to the wide range of computers CUDA does not reach, while maintaining a clean backend boundary that still scales up to NVIDIA Blackwell when that silicon is present.

## References

- NVIDIA `cuda-oxide`: <https://github.com/NVlabs/cuda-oxide>
- Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj, *Programming Massively Parallel Processors: A Hands-on Approach* (4th ed., Morgan Kaufmann).
