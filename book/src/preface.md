# Preface

Programmable graphics processors across embedded ARM boards, integrated laptop silicon, and discrete PCIe workstations share four invariant hardware properties: voltage-scaled clock domains, lockstep vector pipelines, hierarchical on-chip caches, and memory-mapped command queues mediated by an operating system kernel. Despite this architectural unity, parallel computing is frequently taught through proprietary vendor toolchains tied to datacenter cards, leaving the parallel processors inside ordinary laptops and single-board computers poorly understood.

**Ironwooda** (`ironwooda`) is a hardware-portable GPU compute runtime and dense linear algebra crate written in Rust 2024 with zero external Cargo dependencies. This book develops the full stack from computer architecture and operating-system fundamentals: electrical power delivery and unified memory, lockstep execution and cache-line coalescing, bare-metal Linux `panfrost` Direct Rendering Manager (`DRM`) submission, algebraic intermediate representations, and register-tiled FP32 and FP16 matrix multiplication verified on two physical GPU architectures.

## Intended Audience and Prerequisites

This book is written for computer science students, systems engineers, and software developers studying GPU architecture and parallel runtime design. Readers should have working familiarity with Rust (or C/C++), virtual memory and pointers, and undergraduate linear algebra (dot products and matrix multiplication). Each hardware mechanism, from CMOS switching power and cache lines to page tables and IEEE 754 binary16 rounding, is explained through the physical or architectural problem it solves before its abbreviation is used.

## Architectural Scope

User-facing scientific types (`Array`, `Matrix`, `MatrixF16`) are decoupled from four interchangeable execution backends:

1. **Linux DRM/GBM/EGL/GLES 3.1 Compute:** Headless execution over `/dev/dri/renderD*` supporting ARM Mali (Panfrost and Panthor), Qualcomm Adreno (Freedreno), Raspberry Pi VideoCore VII, Intel Iris/Xe, AMD RDNA, and NVIDIA drivers on mainline Linux.
2. **macOS Apple Metal 3 Compute:** Native execution loaded dynamically from `Metal.framework` and the Objective-C runtime on Apple Silicon and Intel GPUs.
3. **Bare-Metal ARM Mali DRM (`src/drm/`):** Direct Linux `ioctl(2)` and `mmap(2)` submission of Bifrost v7 Job Manager descriptors (`NULL` and `WRITE_VALUE`) for hardware verification and driver inspection.
4. **Multi-Core Host CPU (`src/backend/cpu.rs`):** Parallel execution built on `std::thread::scope`, ensuring execution on CPU-only hosts and providing the numerical reference for every GPU test and benchmark.

## Reference Hardware Testbeds

All register values, electrical measurements, and benchmark figures in Tables 0-1 through 6-3 were measured on two physical machines without simulation or synthetic scaling.

**Table 0-1. Reference hardware and software testbeds.**

| Parameter | Embedded ARM Testbed (Orange Pi 3B) | Laptop Testbed (MacBookPro16,2) |
| :--- | :--- | :--- |
| Processor | Quad-core ARM Cortex-A55 @ `1.8 GHz` | Intel Core i5-1038NG7 (`4` cores / `8` threads) |
| GPU Hardware | ARM Mali-G52 2EE, ID `0x7402` (Bifrost v7) | Intel Iris Plus Graphics G7 (Metal 3) |
| GPU Clock Range | `200 MHz` to `800 MHz` (`simple_ondemand` DVFS) | Dynamic driver-managed clock |
| Lockstep Width | `8` threads per warp (`1` shader core, `1` L2 slice) | `32` threads per SIMD-group (`64` Execution Units) |
| Memory Subsystem | `7.5 GiB` unified LPDDR4 (`1.10 V`, `500 MHz` AXI4) | `16 GiB` unified shared system memory |
| Operating System / Driver | Linux `6.18.45-current-rockchip64`, Mesa `26.0.8` Panfrost | macOS Darwin `25.6.0`, Metal 3 |

## Drafting Conventions

Normative language follows **ISO/IEC Directives, Part 2** and **ISO/IEC/IEEE 26514**:

- **shall / shall not** indicate mandatory hardware, electrical, ABI, or memory-safety requirements.
- **should / should not** indicate engineering recommendations for performance or portability.
- **may / can** indicate permitted configurations or hardware capabilities.

Every hardware interface, register layout, and `ioctl(2)` contract is specified prior to its Rust or shader implementation. Underlined technical acronyms link directly to definitions in the [Glossary](glossary.md). Diagrams adapt automatically to light, warm-paper, and dark display themes.
