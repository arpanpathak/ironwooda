# 03. Strategy

*December 2026*

Any serious portable GPU runtime has to answer a blunt question early: why build this when CUDA, PyTorch, and vendor SDKs already exist?

The author of `ironwooda` contributed to NVIDIA's `cuda-oxide` (NVIDIA's official compiler for turning idiomatic Rust into PTX) and works daily with both a 16 GB Jetson Orin NX Super and a 128 GB Blackwell Jetson Thor. Building a portable runtime from scratch does not come from ignoring CUDA's capabilities; it comes from knowing its exact strengths and its exact boundaries.

## Where Incumbents Win, and Where They Do Not Show Up

Trying to beat NVIDIA on peak throughput on NVIDIA silicon is a losing battle. NVIDIA controls the silicon, the PTX compiler, cuBLAS, cuDNN, and two decades of developer muscle memory shaped by Kirk and Hwu's *Programming Massively Parallel Processors*. Trying to displace PyTorch on datacenter CUDA machines is equally unproductive: anyone running on an H100 or a Blackwell workstation already has `torch.matmul` and native CUDA libraries ready to use.

Outside the NVIDIA datacenter, however, the picture changes completely. Single-board computers built on Rockchip Mali GPUs, Snapdragon and Adreno devices, Intel and AMD integrated laptops, headless Linux boxes without X11, and macOS machines represent hundreds of millions of real computers sitting in homes, schools, workshops, and laboratories. CUDA does not run on any of them, PyTorch on embedded ARM GPUs is fragile or CPU-bound, and modern graphics wrappers like `wgpu` pull in large dependency graphs while obscuring the underlying hardware model.

In that neglected territory, a zero-dependency Rust runtime with automatic hardware discovery, honest numerical verification, and a built-in multi-core CPU fallback has a clear, uncrowded lane. The goal is straightforward: one readable Rust codebase, zero build-time C++ toolchains, and verified numerics spanning five orders of magnitude of compute, from a $40 Mali-G52 board up to a 128 GB Blackwell Thor.

## Teaching Parallel Thought, Not Vendor Lock-In

*Programming Massively Parallel Processors* shaped an entire generation of engineers because it taught the physical mental model of parallel silicon: warps, coalesced cache lines, shared-memory tiles, register blocking, and the Roofline ceiling. The specific CUDA keywords were incidental; once an engineer understands why a `4 x 4` register micro-tile cuts DRAM traffic by an order of magnitude, that knowledge transfers to every GPU ever built.

`ironwooda` treats the runtime and its companion engineering book as two halves of the same project. Showing on real hardware that the exact same register-tiling technique lifts throughput from `1.07` to `8.47 GFLOP/s` on a single-core Mali-G52 and from `25.5` to `345+ GFLOP/s` on an integrated Intel Iris Plus proves an empowering lesson to students and engineers alike: order-of-magnitude speedups come from understanding computer architecture, not from renting expensive vendor hardware.

## Avoiding the Ergonomic Performance Cliff

High-level compute libraries tend to fail in one predictable way. The five-line quickstart looks effortless, a real workload arrives, the abstraction hides a silent tenfold slowdown or a host synchronization stall, and frustrated users abandon the library for raw vendor APIs.

An abstraction that conceals its hardware limits is worse than a low-level API that states them plainly. `ironwooda` guards against that failure with three explicit contracts:

1. **Visible fast-path requirements:** `MatmulAlgo` states the exact tile alignment multiples (`32 x 8 x 32`) required for the register-tiled path and documents when execution falls back to the general `8 x 8` tiled kernel.
2. **An escape hatch without leaving the crate:** When algebraic `Expr` trees cannot express an algorithm (such as a custom reduction, a raymarching loop, or a spatial hash), `kernel!` drops directly to thread-indexed control without forcing callers to rewrite their application in raw C.
3. **Always-on numerical accountability:** Every benchmark and operator pairs wall-clock speed with `max_err` and relative L2 error against a host CPU reference, preventing fast-but-wrong kernels from slipping through unnoticed.

## Position

`ironwooda` does not try to out-muscle cuBLAS on NVIDIA cards. It exists to bring rigorous, inspectable, high-performance parallel computing to every machine CUDA leaves behind, while remaining clean enough to scale all the way up to Blackwell when that hardware is on the desk.

## References

- NVIDIA `cuda-oxide`: <https://github.com/NVlabs/cuda-oxide>
- Wen-mei W. Hwu, David B. Kirk, and Izzat El Hajj, *Programming Massively Parallel Processors: A Hands-on Approach* (4th ed., Morgan Kaufmann).
