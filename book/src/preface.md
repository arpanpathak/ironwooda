# Preface

Every modern laptop, tablet, and forty-dollar single-board computer carries a programmable parallel processor capable of billions of floating-point operations per second. Most students and working programmers never touch it directly. Parallel computing is commonly taught as if it belonged exclusively to datacenter workstations running proprietary vendor toolchains, leaving the silicon sitting on a student's own desk opaque and unused.

This book takes the opposite approach. We build **Ironwooda** (`ironwooda`), a portable GPU compute runtime and dense linear algebra library written from scratch in Rust 2024 with zero external Cargo dependencies. Along the way, we trace the full stack of parallel computing from the ground up: how transistors spend electrical power, why a graphics processor organizes threads into lockstep groups, how the Linux kernel mediates memory between the CPU and an embedded ARM Mali GPU, how a small algebraic compiler lowers one Rust expression tree into GLSL, Metal, and CPU code, and why changing how a matrix multiplication uses registers yields a tenfold to fiftyfold speedup on the exact same silicon.

## Who This Book Is For

The material is written for undergraduate and graduate computer science students, systems programmers, and self-taught engineers who want to understand *how* GPUs actually work rather than memorizing API calls. A reader who knows basic Rust (or C/C++), understands pointers and arrays, and remembers undergraduate linear algebra (dot products and matrix multiplication) has all the prerequisites required. Every hardware concept, from voltage rails and cache lines to page tables and IEEE 754 half-precision floats, is derived from first principles before its abbreviation appears in a table.

## How the Book Is Organized

- **Part I (Chapters 1 and 2)** establishes the physical and computational foundation: electrical power delivery, unified versus discrete memory, why CPUs and GPUs spend transistors differently, lockstep warp execution, memory coalescing, and the Roofline performance model, illustrated with linear algebra and procedural graphics examples.
- **Part II (Chapters 3 and 4)** crosses the software stack from hardware up to ergonomics: bare-metal job submission over Linux `panfrost` DRM `ioctl(2)` system calls, dual CPU/GPU virtual addressing, and the compiler and runtime architecture of `ironwooda` (`Expr`, `Pipe`, `kernel!`, and deterministic `Rc<GpuInner>` resource lifetimes).
- **Part III (Chapters 5 and 6)** puts the hardware model to work: four progressive matrix multiplication kernels climbing from `0.25` to `16.0` FLOPs per byte through shared-memory tiling, `4 x 4` register blocking, and IEEE 754 `f16` packing, followed by honest cross-hardware benchmarking and numerical verification.

## Execution Targets and Reference Hardware

All user-facing scientific types in `ironwooda` sit above four interchangeable execution layers:

1. **Linux DRM/GBM/EGL/GLES 3.1 Compute:** Headless execution over `/dev/dri/renderD*` supporting ARM Mali (Panfrost and Panthor), Qualcomm Adreno (Freedreno), Raspberry Pi VideoCore VII, Intel Iris and Xe, AMD RDNA, and NVIDIA drivers on mainline Linux.
2. **macOS Apple Metal 3 Compute:** Native execution loaded dynamically from `Metal.framework` and the Objective-C runtime on Apple Silicon and Intel MacBooks.
3. **Bare-Metal ARM Mali DRM (`src/drm/`):** Direct Linux `ioctl(2)` and `mmap(2)` submission of Bifrost v7 hardware job descriptors for bring-up and driver inspection.
4. **Multi-Core Host CPU (`src/backend/cpu.rs`):** Parallel execution built on `std::thread::scope`, guaranteeing that every example runs on CPU-only machines and supplying the reference oracle against which GPU outputs are checked.

Every register value, electrical reading, and benchmark number in this book comes directly from two physical machines, measured without simulation or synthetic scaling.

**Table 0-1. Reference hardware and software testbeds.**

| Parameter | Embedded ARM Testbed (Orange Pi 3B) | Laptop Testbed (MacBookPro16,2) |
| :--- | :--- | :--- |
| Host Processor | Quad-core ARM Cortex-A55 @ `1.8 GHz` | Intel Core i5-1038NG7 (`4` cores / `8` threads) |
| GPU Hardware | ARM Mali-G52 2EE, ID `0x7402` (Bifrost v7) | Intel Iris Plus Graphics G7 (Metal 3) |
| GPU Clock Range | `200 MHz` to `800 MHz` (`simple_ondemand` DVFS) | Dynamic driver-managed clock |
| Lockstep Width | `8` threads per warp (`1` shader core, `1` L2 slice) | `32` threads per SIMD-group (`64` Execution Units) |
| Memory Subsystem | `7.5 GiB` unified LPDDR4 (`1.10 V`, `500 MHz` AXI4) | `16 GiB` unified shared system memory |
| Operating System / Driver | Linux `6.18.45-current-rockchip64`, Mesa `26.0.8` Panfrost | macOS Darwin `25.6.0`, Metal 3 |

Underlined technical terms throughout the text link directly to concise definitions in the [Glossary](glossary.md). All diagrams adapt automatically to light, warm-paper, and dark reading themes.
