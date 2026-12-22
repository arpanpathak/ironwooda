<div align="center">

<img src="assets/ironwooda-logo.svg" alt="Ironwooda" width="680">

<br/>

[![Rust 2024](https://img.shields.io/badge/Rust-2024-334155?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![Read the Book](https://img.shields.io/badge/Book-GitHub%20Pages-0F766E?style=for-the-badge&logo=githubpages&logoColor=white)](https://arpanpathak.github.io/ironwooda/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0D9488?style=for-the-badge)](LICENSE)
[![Linux DRM / Mali](https://img.shields.io/badge/Linux-Mali%20Panfrost%20%2F%20Mesa-8D5524?style=for-the-badge&logo=linux&logoColor=white)](#benchmarks-and-hardware-telemetry)
[![macOS Metal 3](https://img.shields.io/badge/macOS-Apple%20Metal%203-475569?style=for-the-badge&logo=apple&logoColor=white)](#benchmarks-and-hardware-telemetry)

<p>
  <a href="#scope-and-overview">Overview</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#custom-kernels">Custom Kernels</a> &bull;
  <a href="#architecture">Architecture</a> &bull;
  <a href="#benchmarks-and-hardware-telemetry">Benchmarks</a> &bull;
  <a href="https://arpanpathak.github.io/ironwooda/">Read the Book</a> &bull;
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
- **Numerical Verification:** All built-in `f32` and packed `f16x2` / `half4` matrix kernels are verified element-by-element against a single-core host CPU reference on both exact binary fractions (`max_err = 0.00e0`) and non-exact pseudo-random `f32` inputs (`[-0.5, 0.5]`, `rel_l2 = 2.30e-7` for `f32`, `rel_l2 = 4.69e-3` for `f16x2` at `1024 x 1024`).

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
> cargo run --release --example kernel       # 1D and 2D custom thread-indexed GPU kernels
> cargo run --release --example matmul       # 4-tier GPU vs CPU benchmark on non-exact random floats
> cargo run --release --example mali_probe   # Hardware limits + direct Linux panfrost DRM probe
> ```

---

## Custom Kernels

When an algorithm requires explicit thread indexing, custom loops, or non-standard memory layouts, the `kernel!` macro compiles a single thread-indexed kernel to GLSL 3.10 ES on Linux and Metal Shading Language on macOS:

```rust
use ironwooda::{GpuError, Grid, MATMUL_WORKGROUP_EDGE, gpu, kernel};

fn main() -> Result<(), GpuError> {
    let device = gpu()?;

    // Each GPU thread owns one `(row, col)` output cell and loops over `k`.
    let spec = kernel! {
        block(8, 8);
        in  a: [f32],
        in  b: [f32],
        out c: [f32],
        m: u32,
        k: u32,
        n: u32,
        |col, row| {
            if (row < m && col < n) {
                float sum = 0.0;
                for (uint idx = 0u; idx < k; idx++) {
                    sum += a[row * k + idx] * b[idx * n + col];
                }
                c[row * n + col] = sum;
            }
        }
    };

    // Compile once and launch across a 2D grid covering all `(m x n)` cells.
    let program = device.compile(&spec)?;

    let a = device.buf(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = device.buf(&[7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    let c = device.zeros::<f32>(4)?;

    let grid = Grid::grid_2d(2, 2, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;
    device.run(&program, grid, (&a, &b, &c), (2u32, 3u32, 2u32))?;

    println!("{:?}", c.read()?); // [58.0, 64.0, 139.0, 154.0]
    Ok(())
}
```

---

## Benchmarks and Hardware Telemetry

<div align="center">
  <img src="assets/benchmark-speedup.svg" alt="Cross-hardware matrix multiplication throughput and silicon ALU context" width="800">
</div>

### Hardware Specifications, Peak Utilization, and Measured Telemetry (`1024 x 1024` GEMM, non-exact random `f32`)

| Metric | Orange Pi 3B (ARM Mali-G52 2EE) | MacBookPro16,2 (Intel Iris Plus G7) |
| :--- | :--- | :--- |
| **Host CPU** | 4x ARM Cortex-A55 @ `1.8 GHz` (`ondemand`) | Intel Core i5-1038NG7 @ `2.0 GHz` (`4` cores / `8` threads) |
| **GPU Execution Units** | 1 shader core (`16` FP32 / `32` FP16 ALUs, `8`-wide warps) | 64 Execution Units (`512` FP32 / `1024` FP16 ALUs, `32`-wide SIMD) |
| **Measured GPU Clock (Load)** | `800 MHz` (`240/253` active 50 ms samples at `800 MHz`, `vdd_gpu`: `0.85 -> 1.00 V`, `50-54 C`) | Managed by Metal / macOS driver |
| **Theoretical Peak & Achieved %** | FP32: `25.60 GF/s` (`32.1% - 32.8%` achieved); FP16: `51.20 GF/s` (`21.8% - 22.6%` achieved) | FP16 `half4`: `496 - 591 GF/s` |
| **Measured Power Sensor** | No onboard current shunt (`/sys/class/power_supply/` empty; `hwmon0..2` thermal only); requires external inline USB-C meter | `AppleSmartBattery` `SystemLoad`: `26.12 W` (`19.876 V x 1.314 A` whole-machine PD load; isolated GPU Watts require `sudo powermetrics`) |
| **CPU 1-Core / All-Core** | `1.10 GF/s` (1c) / `3.95 GF/s` (4c) | `7.15 GF/s` (1c) / `37.22 GF/s` (8 threads) |
| **GPU `RegTiled32` (`f32`)** | **`8.23 - 8.40 GF/s`** (`max=4.77e-6`, `rel_l2=2.30e-7`) | **`176 - 243 GF/s`** (`max=4.77e-6`, `rel_l2=2.30e-7`) |
| **GPU `MatrixF16` (`f16x2` / `half4`)** | **`11.15 - 11.57 GF/s`** (`max=1.36e-1`, `rel_l2=4.69e-3`) | **`496 - 591 GF/s`** (`max=1.36e-1`, `rel_l2=4.69e-3`) |

### Full Progression: Orange Pi 3B (ARM Mali-G52 2EE @ `800 MHz`, Non-Exact Random `f32`)

| Implementation | `256x256` | `512x512` | `1024x1024` | `1024` Accuracy (`max` / `rel_l2`) |
| :--- | ---: | ---: | ---: | ---: |
| CPU 1-core `ikj` (`f32`) | 24.49 ms (`1.37 GF/s`) | 232.02 ms (`1.16 GF/s`) | 1958.62 ms (`1.10 GF/s`) | reference |
| CPU 4-core `ikj` (`f32`) | 9.13 ms (`3.67 GF/s`) | 63.81 ms (`4.21 GF/s`) | 543.73 ms (`3.95 GF/s`) | `0.00e0` / `0.00e0` |
| GPU Naive (`f32`) | 21.05 ms (`1.59 GF/s`) | 178.96 ms (`1.50 GF/s`) | 1999.41 ms (`1.07 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `8x8` Shared-Tiled (`f32`) | 11.69 ms (`2.87 GF/s`) | 97.92 ms (`2.74 GF/s`) | 858.45 ms (`2.50 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `32x32` Reg-Tiled `4x4` (`f32`) | 4.48 ms (`7.48 GF/s`) | 32.91 ms (`8.16 GF/s`) | 260.83 ms (`8.23 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `32x32` Reg-Tiled (`f16x2`) | **3.38 ms (`9.92 GF/s`)** | **24.05 ms (`11.16 GF/s`)** | **192.58 ms (`11.15 GF/s`)** | `1.36e-1` / `4.69e-3` |

### Full Progression: MacBookPro16,2 (Intel Iris Plus G7, macOS Metal 3, Non-Exact Random `f32`)

| Implementation | `256x256` | `512x512` | `1024x1024` | `1024` Accuracy (`max` / `rel_l2`) |
| :--- | ---: | ---: | ---: | ---: |
| CPU 1-core `ikj` (`f32`) | 5.23 ms (`6.42 GF/s`) | 30.37 ms (`8.84 GF/s`) | 300.52 ms (`7.15 GF/s`) | reference |
| CPU 8-thread `ikj` (`f32`) | 3.94 ms (`8.52 GF/s`) | 9.88 ms (`27.17 GF/s`) | 57.69 ms (`37.22 GF/s`) | `0.00e0` / `0.00e0` |
| GPU Naive (`f32`) | 2.55 ms (`13.15 GF/s`) | 15.74 ms (`17.06 GF/s`) | 83.98 ms (`25.57 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `8x8` Shared-Tiled (`f32`) | 1.54 ms (`21.75 GF/s`) | 5.65 ms (`47.55 GF/s`) | 26.52 ms (`80.97 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `32x32` Reg-Tiled `4x4` (`f32`) | 0.87 ms (`38.52 GF/s`) | 1.93 ms (`138.93 GF/s`) | 8.83 ms (`243.31 GF/s`) | `4.77e-6` / `2.30e-7` |
| GPU `32x32` Reg-Tiled (`half4`) | **0.86 ms (`38.94 GF/s`)** | **1.42 ms (`188.68 GF/s`)** | **4.33 ms (`496.29 GF/s`)** | `1.36e-1` / `4.69e-3` |

Deploy and run the benchmark suite on an Orange Pi 3B target:

```bash
./scripts/deploy_opi.sh <user>@<board-host>
```

---

## Companion Guide

The companion engineering guide is published online at **[arpanpathak.github.io/ironwooda](https://arpanpathak.github.io/ironwooda/)** via GitHub Pages (`.github/workflows/book.yml`) and stored in [`book/`](book/src/SUMMARY.md). Topics include hardware power delivery, parallel execution models, direct Linux `panfrost` DRM job submission, high-level architecture, low-level design (LLD) of the algebraic IR and memory lifecycle, register-tiled kernel optimization, and cross-hardware benchmarks.

```bash
cd book && mdbook serve --open
```

---

## Module Layout

| Directory | Responsibility |
| :--- | :--- |
| [`src/sci/`](src/sci/mod.rs) | Scientific types (`Array`, `Matrix`, `MatrixF16`, `Precision`) and named macros (`array!`, `matrix!`) |
| [`src/dsl/`](src/dsl/mod.rs) | Algebraic `Expr` and `KernelBody` sum types, `kernel!` custom kernels, `KernelSpec`, and `ShaderLang` codegen |
| [`src/ops/`](src/ops/mod.rs) | IEEE 754 `f16` packing (`F16_MAX_FINITE`), 4-tier GEMM shaders, and fused `Pipe` chains |
| [`src/core/`](src/core/mod.rs) | 3D launch geometry (`Dim3`, `Grid`) and typed `UniformArgs` |
| [`src/runtime/`](src/runtime/mod.rs) | Explicit `Gpu`, `Buf<T>`, `Mat<T>`, `Kernel`, documented tile constants, kernel cache, and watchdog striping |
| [`src/backend/`](src/backend/mod.rs) | Headless Linux DRM/GBM/EGL/GLES 3.1, native macOS Metal 3, and multi-core host CPU |
| [`src/drm/`](src/drm/mod.rs) | Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 64-byte job descriptors |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
