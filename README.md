<div align="center">

<img src="assets/ironwooda-logo.svg" alt="Ironwooda" width="680">

<br/>

[![Rust 2024](https://img.shields.io/badge/Rust-2024-334155?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0D9488?style=for-the-badge)](LICENSE)
[![Linux DRM / Mali](https://img.shields.io/badge/Linux-Mali%20Panfrost%20%2F%20Mesa-8D5524?style=for-the-badge&logo=linux&logoColor=white)](#benchmarks-and-hardware-telemetry)
[![macOS Metal 3](https://img.shields.io/badge/macOS-Apple%20Metal%203-475569?style=for-the-badge&logo=apple&logoColor=white)](#benchmarks-and-hardware-telemetry)

<p>
  <a href="#scope-and-overview">Overview</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#architecture">Architecture</a> &bull;
  <a href="#benchmarks-and-hardware-telemetry">Benchmarks</a> &bull;
  <a href="#companion-guide">Companion Guide</a> &bull;
  <a href="#module-layout">Modules</a> &bull;
  <a href="#license">License</a>
</p>

</div>

---

## Scope and Overview

**Ironwooda** (`ironwooda`) is a hardware-portable GPU compute runtime and dense linear algebra library written in Rust 2024. The crate includes typed vector (`Array`) and matrix (`Matrix`, `MatrixF16`) abstractions, named-parameter construction macros (`array!`, `matrix!`), an algebraic expression intermediate representation (`Expr`, `KernelBody`, `ShaderLang`), and multi-tier matrix multiplication kernels that execute unchanged across embedded Linux GPUs, macOS GPUs, and multi-core host CPUs.

- **Execution Targets:** Headless Linux DRM/GBM/EGL/OpenGL ES 3.1 compute (ARM Mali Panfrost, Adreno, Intel, AMD), direct Linux `panfrost` DRM `ioctl(2)` job submission on ARM Mali Bifrost v7, native macOS Apple Metal 3 via runtime framework loading, and multi-core host CPU execution via `std::thread::scope`.
- **Compilation and Type Safety:** Elementwise operations and fused pipelines (`Pipe`) are lowered from closed Rust algebraic sum types (`Expr`, `KernelBody`, `ShaderLang`) into GLSL 3.10 ES, Metal Shading Language, or host CPU evaluation, with no raw C or shader strings in application code.
- **Runtime Guarantees:** Deterministic RAII teardown order across device buffers and cached kernels is maintained through reference-counted shared device handles (`Rc<GpuInner>`). On Linux `panfrost` backends, large matrix dispatches are partitioned into row stripes so each GPU job finishes below the 500 ms kernel watchdog timeout.
- **Numerical Verification:** All built-in `f32` and packed `f16x2` / `half4` matrix kernels are verified element-by-element against a single-core host CPU reference (`max_err = 0.00e0` on exact binary-fraction test suites).

---

<div align="center">
  <img src="assets/feature-cards.svg" alt="Ironwooda core capabilities" width="800">
</div>

---

## Architecture

<div align="center">
  <img src="assets/architecture-boxes.svg" alt="Ironwooda architecture stack" width="800">
</div>

---

## Quickstart

On first use, the active GPU backend is initialized automatically on the current thread (falling back to multi-core host CPU threads when no GPU is accessible). Vectors and matrices can be constructed with named parameters via `array!` and `matrix!` (`rows = ...`, `cols = ...`, `fill = ...`, `start = ...`, `end = ...`, `steps = ...`), and standard Rust operators (`+`, `-`, `*`, `/`) execute directly on the device.

```rust
use std::f32::consts::PI;

use ironwooda::{array, device_info, matrix};

fn main() {
    // 1. Hardware Discovery
    // Initializes Linux DRM/GLES (Mali, Adreno, Intel, AMD), macOS Metal 3,
    // or a multi-core CPU fallback automatically on first call.
    let info = device_info();

    println!("Active device: {} ({})\n", info.name, info.backend.label());

    // 2. 1D Vector Math with Step-by-Step Chaining on the GPU
    let x = array![-4.0, -1.0, 2.0, 5.0];
    let y = array![1.0, 2.0, 3.0, 4.0];

    let activated = (&x + &y)    // Step 1: add each pair        -> [-3.0,  1.0,  5.0,  9.0]
        .mul(2.0)                // Step 2: multiply each by 2.0 -> [-6.0,  2.0, 10.0, 18.0]
        .add(1.0)                // Step 3: add bias 1.0         -> [-5.0,  3.0, 11.0, 19.0]
        .relu()                  // Step 4: zero negative values -> [ 0.0,  3.0, 11.0, 19.0]
        .clamp(0.0, 15.0);       // Step 5: cap maximum at 15.0  -> [ 0.0,  3.0, 11.0, 15.0]

    // Normalize into probabilities that sum to 1.0.
    let probs = activated.softmax();

    println!("activated = {activated}");
    println!("softmax   = {probs}");
    println!("dot(x, y) = {:.2}\n", x.dot(&y));

    // 3. Natural Vector Math on the GPU (Zero Raw Shaders)
    // Generate 6 evenly spaced angles from 0 to PI using named macro parameters.
    let angles = array!(start = 0.0, end = PI, steps = 6);

    // Standard math calls and Rust operators execute directly on the GPU.
    let wave = angles.sin() * 2.0 + 1.0;
    let quad = x.square() + &y;

    // Mask and scale using plain arithmetic (1.0 keeps lane, 0.0 zeros lane).
    let mask = array![1.0, 0.0, 1.0, 1.0];
    let masked = (&y * &mask) * 3.0;

    println!("wave      = {wave}");
    println!("x^2 + y   = {quad}");
    println!("masked    = {masked}\n");

    // 4. Dense Matrix Multiplication (f32 and Packed f16x2 / half4)
    // Named macro parameters specify rows, cols, and fill value explicitly.
    let a = matrix!(rows = 64, cols = 64, fill = 0.25);
    let b = matrix!(rows = 64, cols = 64, fill = 0.50);

    // Full-precision GPU multiplication (f32) vs packed half-precision GPU multiplication.
    let c_f32 = a.matmul(&b);
    let c_f16 = a.to_f16().matmul(&b.to_f16());

    println!("{c_f32}");
    println!("f32 vs f16 max diff = {:.2e}\n", c_f32.max_diff(&c_f16.to_f32()));

    // 5. Iterating Over GPU Rows in Standard Rust Loops
    for (row, values) in c_f32.rows_vec().iter().take(2).enumerate() {
        let row_sum: f32 = values.iter().sum();
        println!("row {row} sum = {row_sum:.1}");
    }
}
```

> [!TIP]
> Run the commented example suite locally:
> ```bash
> cargo run --release --example quickstart   # Scientific API + manual vs automated matmul
> cargo run --release --example matmul       # 4-tier GPU vs CPU matrix multiplication benchmark
> cargo run --release --example mali_probe   # Hardware limits + direct Linux panfrost DRM probe
> ```

---

## Benchmarks and Hardware Telemetry

<div align="center">
  <img src="assets/benchmark-speedup.svg" alt="Cross-hardware matrix multiplication throughput and silicon ALU context" width="800">
</div>

### Hardware Specifications and Measured Telemetry (`1024 x 1024` GEMM, `max_err = 0.00e0`)

| Metric | Orange Pi 3B (ARM Mali-G52 2EE) | MacBookPro16,2 (Intel Iris Plus G7) |
| :--- | :--- | :--- |
| **Host CPU** | 4x ARM Cortex-A55 @ `1.8 GHz` | Intel Core i5-1038NG7 @ `2.0 GHz` (`4` cores / `8` threads) |
| **GPU Execution Units** | 1 shader core (`16` FP32 / `32` FP16 ALUs, `8`-wide warps) | 64 Execution Units (`512` FP32 / `1024` FP16 ALUs, `32`-wide SIMD) |
| **Measured Load Telemetry** | `devfreq`: `200 -> 800 MHz`, `vdd_gpu`: `0.85 -> 1.00 V`, `gpu_thermal`: `46.1 -> 54.4 C` (63 live sysfs samples) | `AppleSmartBattery` USB-C PD `SystemLoad`: `26.12 W` (`19.876 V x 1.314 A`, whole-machine input across 14 consecutive runs) |
| **Isolated GPU Wattmeter** | No onboard current shunt (`/sys/class/power_supply/` empty; `hwmon0..2` thermal only); requires external inline USB-C meter | Isolated GPU package Watts require privileged `sudo powermetrics`; `ioreg` reports whole-system PD load only |
| **CPU 1-Core / All-Core** | `1.10 GF/s` (1c) / `4.04 GF/s` (4c) | `4.66 GF/s` (1c) / `10.73 GF/s` (8 threads) |
| **GPU `RegTiled32` (`f32`)** | **`8.40 GF/s`** (`7.64x` vs 1c, `2.08x` vs 4c) | **`176.37 GF/s`** (`37.81x` vs 1c, `16.44x` vs 8c) |
| **GPU `MatrixF16` (`f16x2` / `half4`)** | **`11.22 - 11.57 GF/s`** (`10.21x - 10.86x` vs 1c, `2.78x - 2.92x` vs 4c) | **`591.44 GF/s`** (`126.79x` vs 1c, `55.12x` vs 8c) |

### Full Progression: Orange Pi 3B (ARM Mali-G52 2EE, Linux 6.18 Panfrost, Mesa 26.0.8)

| Implementation | `256x256` | `512x512` | `1024x1024` | Max Error |
| :--- | ---: | ---: | ---: | ---: |
| CPU 1-core `ikj` (`f32`) | 24.46 ms (`1.37 GF/s`) | 232.21 ms (`1.16 GF/s`) | 1954.73 ms (`1.10 GF/s`) | reference |
| CPU 4-core `ikj` (`f32`) | 9.03 ms (`3.72 GF/s`) | 67.13 ms (`4.00 GF/s`) | 531.75 ms (`4.04 GF/s`) | `0.00e0` |
| GPU Naive (`f32`) | 21.05 ms (`1.59 GF/s`) | 179.37 ms (`1.50 GF/s`) | 2060.96 ms (`1.04 GF/s`) | `0.00e0` |
| GPU `8x8` Shared-Tiled (`f32`) | 11.77 ms (`2.85 GF/s`) | 99.56 ms (`2.70 GF/s`) | 872.05 ms (`2.46 GF/s`) | `0.00e0` |
| GPU `32x32` Reg-Tiled `4x4` (`f32`) | 4.42 ms (`7.59 GF/s`) | 32.49 ms (`8.26 GF/s`) | 255.77 ms (`8.40 GF/s`) | `0.00e0` |
| GPU `32x32` Reg-Tiled (`f16x2`) | **3.37 ms (`9.96 GF/s`)** | **23.85 ms (`11.26 GF/s`)** | **191.39 ms (`11.22 GF/s`)** | `0.00e0` |

### Full Progression: MacBookPro16,2 (Intel Iris Plus G7, macOS Metal 3)

| Implementation | `256x256` | `512x512` | `1024x1024` | Max Error |
| :--- | ---: | ---: | ---: | ---: |
| CPU 1-core `ikj` (`f32`) | 6.16 ms (`5.45 GF/s`) | 45.03 ms (`5.96 GF/s`) | 460.36 ms (`4.66 GF/s`) | reference |
| CPU 8-thread `ikj` (`f32`) | 2.39 ms (`14.05 GF/s`) | 12.85 ms (`20.89 GF/s`) | 200.15 ms (`10.73 GF/s`) | `0.00e0` |
| GPU Naive (`f32`) | 2.92 ms (`11.51 GF/s`) | 14.53 ms (`18.48 GF/s`) | 80.00 ms (`26.84 GF/s`) | `0.00e0` |
| GPU `8x8` Shared-Tiled (`f32`) | 1.59 ms (`21.16 GF/s`) | 6.44 ms (`41.67 GF/s`) | 46.65 ms (`46.03 GF/s`) | `0.00e0` |
| GPU `32x32` Reg-Tiled `4x4` (`f32`) | 1.24 ms (`27.09 GF/s`) | 5.74 ms (`46.75 GF/s`) | 12.18 ms (`176.37 GF/s`) | `0.00e0` |
| GPU `32x32` Reg-Tiled (`half4`) | **0.86 ms (`38.82 GF/s`)** | **1.42 ms (`188.68 GF/s`)** | **3.63 ms (`591.44 GF/s`)** | `0.00e0` |

Deploy and run the benchmark suite over SSH on an Orange Pi 3B:

```bash
./scripts/deploy_opi.sh voltforge@192.168.0.51
```

---

## Companion Guide

The companion engineering guide is located in [`book/`](book/src/SUMMARY.md) and built with `mdbook`. Topics include hardware power delivery, parallel execution models, direct Linux `panfrost` DRM job submission, high-level architecture, low-level design (LLD) of the algebraic IR and memory lifecycle, register-tiled kernel optimization, and cross-hardware benchmarks.

```bash
cd book && mdbook serve --open
```

---

## Module Layout

| Directory | Responsibility |
| :--- | :--- |
| [`src/sci/`](src/sci/mod.rs) | Scientific types (`Array`, `Matrix`, `MatrixF16`, `Precision`) and named macros (`array!`, `matrix!`) |
| [`src/dsl/`](src/dsl/mod.rs) | Algebraic `Expr` and `KernelBody` sum types, `KernelSpec`, and `ShaderLang` codegen (GLSL 3.10 ES, Metal 3) |
| [`src/ops/`](src/ops/mod.rs) | IEEE 754 `f16` packing (`F16_MAX_FINITE`), 4-tier GEMM shaders, and fused `Pipe` chains |
| [`src/core/`](src/core/mod.rs) | 3D launch geometry (`Dim3`, `Grid`) and typed `UniformArgs` |
| [`src/runtime/`](src/runtime/mod.rs) | Explicit `Gpu`, `Buf<T>`, `Mat<T>`, `Kernel`, documented tile constants, kernel cache, and watchdog striping |
| [`src/backend/`](src/backend/mod.rs) | Headless Linux DRM/GBM/EGL/GLES 3.1, native macOS Metal 3, and multi-core host CPU |
| [`src/drm/`](src/drm/mod.rs) | Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 64-byte job descriptors |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
