# Preface

Modern computing platforms span single-board ARM computers, thin laptops with integrated graphics, and discrete PCIe workstations. Despite wide differences in physical packaging, every programmable graphics processor shares a small set of invariant hardware principles: voltage-scaled execution domains, lockstep vector pipelines, hierarchical on-chip caches, and memory-mapped command queues managed by an operating system kernel.

This monograph constructs Ironwooda (`ironwooda`), a portable GPU compute runtime in Rust 2024. Every layer is derived from first principles, beginning with electrical power rails and unified memory interconnects, advancing through lockstep execution models and bare-metal Linux `panfrost` Direct Rendering Manager (`DRM`) submission, and concluding with register-tiled FP32 and FP16 matrix multiplication verified across two distinct GPU architectures.

## Architectural Scope

Rather than targeting a single hardware vendor or operating system, the runtime separates user-facing scientific abstractions from four interchangeable execution backends:

1. **Linux DRM/GBM/EGL/GLES 3.1 Compute:** Headless execution over `/dev/dri/renderD*` supporting ARM Mali (Panfrost and Panthor), Qualcomm Adreno (Freedreno), Raspberry Pi VideoCore VII, Intel Iris/Xe, AMD RDNA, and NVIDIA drivers on mainline Linux.
2. **macOS Apple Metal 3 Compute:** Native execution over `Metal.framework` and the Objective-C runtime for Apple Silicon and Intel GPUs.
3. **Bare-Metal ARM Mali DRM (`src/drm/`):** Direct Linux `ioctl(2)` and `mmap(2)` submission of Bifrost v7 Job Manager descriptors (`NULL` and `WRITE_VALUE`) for hardware verification and driver research.
4. **Multi-Core Host CPU (`src/backend/cpu.rs`):** Parallel execution built on `std::thread::scope`, ensuring portability on headless servers and providing an exact numerical reference for GPU benchmarks.

## Verified Hardware Testbeds

All register values, electrical measurements, and performance benchmarks reported in this book were recorded live on two physical machines without simulation or synthetic scaling.

**Table 0-1. Verified hardware and software testbeds.**

| Parameter | Embedded ARM Testbed (Orange Pi 3B) | Desktop Testbed (MacBook Pro) |
| :--- | :--- | :--- |
| Processor | Quad-core ARM Cortex-A55 @ `1.8 GHz` | 8-thread x86-64 Intel Core |
| GPU Hardware | ARM Mali-G52 2EE, ID `0x7402` (Bifrost v7) | Intel Iris Plus Graphics (Metal 3) |
| GPU Clock Range | `200 MHz` to `800 MHz` (`simple_ondemand` DVFS) | Dynamic turbo frequency |
| Lockstep Width | `8` threads per warp (`1` shader core, `1` L2 slice) | `32` threads per SIMD-group |
| Memory Subsystem | `7.5 GiB` unified LPDDR4 (`1.10 V`, `500 MHz` AXI4) | Unified shared system memory |
| Operating System / Driver | Linux `6.18.45-current-rockchip64`, Mesa `26.0.8` Panfrost | macOS Darwin `25.6.0`, Metal 3 |

## Editorial Conventions

Each hardware interface, register layout, `ioctl(2)` contract, and performance derivation is specified before the accompanying Rust or shader listing appears. Clickable acronyms throughout the text link directly to definitions in the [Glossary](glossary.md). All figures render in adaptive light and dark themes and are verified from source scripts in `book/tools/`.
