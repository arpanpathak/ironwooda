# 6. Empirical Benchmarks and Hardware Architecture Comparison

<img class="plate" src="art/ch06-plate.svg" alt="Section 06: Benchmarks, measured 1024x1024 GEMM throughput, and silicon ALU counts">

Dense matrix multiplication (`examples/matmul.rs`) latency, throughput, speedups, and numerical error on two physical targets (Orange Pi 3B with ARM Mali-G52 2EE under Linux DRM/Mesa, and MacBookPro16,2 with Intel Iris Plus G7 under macOS Metal 3) are listed in Tables 6-1 and 6-2, accompanied by sysfs and SMC telemetry in Table 6-3.

## 6.1 Measurement Methodology and Verification Requirements

Every benchmark measurement in `examples/matmul.rs` shall satisfy four verification conditions:

1. **Multi-Core CPU Baseline:** Both single-core (`1-core ikj`) and all-core parallel (`4-core` on Orange Pi 3B; `8-thread` on MacBookPro16,2) CPU baselines are measured so GPU speedups are evaluated against full host CPU throughput.
2. **Warmup Before Timing:** Each kernel executes one complete unmeasured warmup pass before timed iterations begin, stabilizing Linux `simple_ondemand` DVFS frequency (`200 MHz` -> `800 MHz`), Metal pipeline caches, and L2 residency.
3. **Full End-to-End Synchronization:** Every GPU timing window includes full hardware synchronization (`glFinish()` on Linux GLES; `waitUntilCompleted` on macOS Metal), preventing asynchronous command-queue submission from masking execution time.
4. **Element-by-Element Numerical Verification:** Every output matrix is read back to host memory and verified against the host `f32` CPU reference on both exact binary fractions (`max_err = 0.00e0`) and deterministic pseudo-random non-exact `f32` inputs in `[-0.5, 0.5]` (`max_err` and relative L2 error `||C_gpu - C_cpu||_2 / ||C_cpu||_2`).

<figure>
<img src="figures/ch06_speedup_chart.svg" alt="Measured 1024x1024 Matrix Multiplication throughput chart comparing Orange Pi 3B Mali-G52 and macOS Metal 3 with ALU counts and verified telemetry"/>
</figure>

## 6.2 Embedded ARM Testbed: Orange Pi 3B (RK3566 / Mali-G52 2EE)

Target configuration: Linux `6.18.45-current-rockchip64`, Mesa `26.0.8` Panfrost (`Mali-G52 r1 MC1`, 1 shader core, 8-wide warps). Sampling `/sys/class/devfreq/fde60000.gpu/cur_freq` every `50 ms` across a full `matmul` run yields `240 / 253` active GPU samples locked at **`800 MHz`** (maximum RK3566 Mali-G52 clock), RK809 `vdd_gpu` stepping from `0.85 V` to `1.00 V`, and `gpu_thermal` remaining within `49.4 - 54.4 C` with zero thermal throttling. At `800 MHz`, theoretical peak throughput is `25.60 GFLOP/s` (`f32`) and `51.20 GFLOP/s` (`f16`); `32 x 32` register-tiled kernels sustain **`32.1% - 33.1%` of FP32 peak** (`8.23 - 8.47 GFLOP/s`) and **`21.8% - 22.6%` of FP16 peak** (`11.15 - 11.57 GFLOP/s`).

On deterministic pseudo-random non-exact `f32` matrices (`[-0.5, 0.5]`), `f32` GPU kernels agree with the host `f32` CPU reference within `max_err = 1.43e-6` (`256`), `2.86e-6` (`512`), and `4.77e-6` (`1024`, `rel_l2 = 2.30e-7`). Packed `f16x2` kernels match expected IEEE 754 binary16 rounding scaling (`sqrt(K) * eps_f16`): `rel_l2 = 2.37e-3` (`256`), `3.32e-3` (`512`), and `4.69e-3` (`1024`, `max_err = 1.36e-1`). Exact binary-fraction matrices verify at `max_err = 0.00e0`.

**Table 6-1. Orange Pi 3B Matrix Multiplication latency, throughput, speedups, and error on non-exact random `f32` inputs (`800 MHz`).**

| Size | FLOPs | Footprint | Backend / Kernel | Mean Latency | Throughput | Error (`max` / `rel_l2`) | vs. 1c / 4c CPU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `256 x 256` | `33.55 M` | `0.75 MB` | CPU (`1-core ikj`, `f32`) | `24.94 ms` | `1.35 GFLOP/s` | reference | `1.00x` / `0.60x` |
| `256 x 256` | `33.55 M` | `0.75 MB` | CPU (`4-core ikj`, `f32`) | `15.08 ms` | `2.23 GFLOP/s` | `0.00e0` / `0.00e0` | `1.65x` / `1.00x` |
| `256 x 256` | `33.55 M` | `0.75 MB` | Mali-G52 (`naive`, `f32`) | `21.04 ms` | `1.59 GFLOP/s` | `1.43e-6` / `1.64e-7` | `1.19x` / `0.72x` |
| `256 x 256` | `33.55 M` | `0.75 MB` | Mali-G52 (`8x8 tiled`, `f32`) | `11.91 ms` | `2.82 GFLOP/s` | `1.43e-6` / `1.64e-7` | `2.09x` / `1.27x` |
| `256 x 256` | `33.55 M` | `0.75 MB` | Mali-G52 (`32x32 reg-tiled`, `f32`) | `4.36 ms` | `7.69 GFLOP/s` | `1.43e-6` / `1.64e-7` | `5.71x` / `3.45x` |
| `256 x 256` | `33.55 M` | **`0.38 MB`** | **Mali-G52 (`MatrixF16`, `f16x2`)** | **`3.35 ms`** | **`10.02 GFLOP/s`** | `3.06e-2` / `2.37e-3` | **`7.45x` / `4.50x`** |
| `512 x 512` | `268.44 M` | `3.00 MB` | CPU (`1-core ikj`, `f32`) | `232.88 ms` | `1.15 GFLOP/s` | reference | `1.00x` / `0.30x` |
| `512 x 512` | `268.44 M` | `3.00 MB` | CPU (`4-core ikj`, `f32`) | `69.50 ms` | `3.86 GFLOP/s` | `0.00e0` / `0.00e0` | `3.35x` / `1.00x` |
| `512 x 512` | `268.44 M` | `3.00 MB` | Mali-G52 (`naive`, `f32`) | `178.19 ms` | `1.51 GFLOP/s` | `2.86e-6` / `1.93e-7` | `1.31x` / `0.39x` |
| `512 x 512` | `268.44 M` | `3.00 MB` | Mali-G52 (`8x8 tiled`, `f32`) | `98.59 ms` | `2.72 GFLOP/s` | `2.86e-6` / `1.93e-7` | `2.36x` / `0.70x` |
| `512 x 512` | `268.44 M` | `3.00 MB` | Mali-G52 (`32x32 reg-tiled`, `f32`) | `32.73 ms` | `8.20 GFLOP/s` | `2.86e-6` / `1.93e-7` | `7.12x` / `2.12x` |
| `512 x 512` | `268.44 M` | **`1.50 MB`** | **Mali-G52 (`MatrixF16`, `f16x2`)** | **`24.27 ms`** | **`11.06 GFLOP/s`** | `6.57e-2` / `3.32e-3` | **`9.59x` / `2.86x`** |
| `1024 x 1024` | `2.15 G` | `12.00 MB` | CPU (`1-core ikj`, `f32`) | `1963.90 ms` | `1.09 GFLOP/s` | reference | `1.00x` / `0.27x` |
| `1024 x 1024` | `2.15 G` | `12.00 MB` | CPU (`4-core ikj`, `f32`) | `526.06 ms` | `4.08 GFLOP/s` | `0.00e0` / `0.00e0` | `3.73x` / `1.00x` |
| `1024 x 1024` | `2.15 G` | `12.00 MB` | Mali-G52 (`naive`, `f32`) | `1997.92 ms` | `1.07 GFLOP/s` | `4.77e-6` / `2.30e-7` | `0.98x` / `0.26x` |
| `1024 x 1024` | `2.15 G` | `12.00 MB` | Mali-G52 (`8x8 tiled`, `f32`) | `858.77 ms` | `2.50 GFLOP/s` | `4.77e-6` / `2.30e-7` | `2.29x` / `0.61x` |
| `1024 x 1024` | `2.15 G` | `12.00 MB` | Mali-G52 (`32x32 reg-tiled`, `f32`) | `253.67 ms` | `8.47 GFLOP/s` | `4.77e-6` / `2.30e-7` | `7.74x` / `2.07x` |
| `1024 x 1024` | `2.15 G` | **`6.00 MB`** | **Mali-G52 (`MatrixF16`, `f16x2`)** | **`188.68 ms`** | **`11.38 GFLOP/s`** | `1.36e-1` / `4.69e-3` | **`10.41x` / `2.79x`** |

### Single-Core Embedded GPU Behavior

At `512 x 512` and `1024 x 1024`, both the naive GPU kernel (`0.26x` vs. 4-core CPU) and the `8 x 8` shared-memory tiled kernel (`0.61x` vs. 4-core CPU) execute slower than four Cortex-A55 cores. Moving to `32 x 32` register tiling surpasses all four CPU cores (`2.07x` in `f32` and `2.79x` in packed `f16x2`), freeing the CPU cluster for concurrent host tasks.

## 6.3 x86-64 Testbed: MacBookPro16,2 (Intel Iris Plus G7 / macOS Metal 3)

Target configuration: macOS Darwin `25.6.0`, Intel Core i5-1038NG7 (`4` cores / `8` threads, `16 GiB` unified memory), Intel Iris Plus Graphics G7 (`64` Execution Units, `32`-wide SIMD-groups) via `src/backend/macos_metal.rs`.

**Table 6-2. macOS Metal 3 Matrix Multiplication latency, throughput, speedups, and error on non-exact random `f32` inputs.**

| Size | FLOPs | Backend / Kernel | Mean Latency | Throughput | Error (`max` / `rel_l2`) | vs. 1c / 8c CPU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `256 x 256` | `33.55 M` | CPU (`1-core ikj`, `f32`) | `5.72 ms` | `5.87 GFLOP/s` | reference | `1.00x` / `0.28x` |
| `256 x 256` | `33.55 M` | CPU (`8-thread ikj`, `f32`) | `1.62 ms` | `20.75 GFLOP/s` | `0.00e0` / `0.00e0` | `3.54x` / `1.00x` |
| `256 x 256` | `33.55 M` | Metal 3 (`8x8 tiled`, `f32`) | `2.81 ms` | `11.93 GFLOP/s` | `1.43e-6` / `1.64e-7` | `2.03x` / `0.58x` |
| `256 x 256` | `33.55 M` | Metal 3 (`32x32 reg-tiled`, `f32`) | `1.51 ms` | `22.24 GFLOP/s` | `1.43e-6` / `1.64e-7` | `3.79x` / `1.07x` |
| `256 x 256` | `33.55 M` | **Metal 3 (`MatrixF16`, `half4`)** | **`0.93 ms`** | **`36.24 GFLOP/s`** | `3.06e-2` / `2.37e-3` | **`6.18x` / `1.75x`** |
| `512 x 512` | `268.44 M` | CPU (`1-core ikj`, `f32`) | `32.78 ms` | `8.19 GFLOP/s` | reference | `1.00x` / `0.37x` |
| `512 x 512` | `268.44 M` | CPU (`8-thread ikj`, `f32`) | `12.28 ms` | `21.86 GFLOP/s` | `0.00e0` / `0.00e0` | `2.67x` / `1.00x` |
| `512 x 512` | `268.44 M` | Metal 3 (`8x8 tiled`, `f32`) | `6.73 ms` | `39.90 GFLOP/s` | `2.86e-6` / `1.93e-7` | `4.87x` / `1.83x` |
| `512 x 512` | `268.44 M` | Metal 3 (`32x32 reg-tiled`, `f32`) | `4.73 ms` | `56.71 GFLOP/s` | `2.86e-6` / `1.93e-7` | `6.92x` / `2.59x` |
| `512 x 512` | `268.44 M` | **Metal 3 (`MatrixF16`, `half4`)** | **`1.84 ms`** | **`145.82 GFLOP/s`** | `6.57e-2` / `3.32e-3` | **`17.81x` / `6.67x`** |
| `1024 x 1024` | `2.15 G` | CPU (`1-core ikj`, `f32`) | `303.89 ms` | `7.07 GFLOP/s` | reference | `1.00x` / `0.18x` |
| `1024 x 1024` | `2.15 G` | CPU (`8-thread ikj`, `f32`) | `55.38 ms` | `38.78 GFLOP/s` | `0.00e0` / `0.00e0` | `5.49x` / `1.00x` |
| `1024 x 1024` | `2.15 G` | Metal 3 (`naive`, `f32`) | `84.15 ms` | `25.52 GFLOP/s` | `4.77e-6` / `2.30e-7` | `3.61x` / `0.66x` |
| `1024 x 1024` | `2.15 G` | Metal 3 (`8x8 tiled`, `f32`) | `26.36 ms` | `81.48 GFLOP/s` | `4.77e-6` / `2.30e-7` | `11.53x` / `2.10x` |
| `1024 x 1024` | `2.15 G` | Metal 3 (`32x32 reg-tiled`, `f32`) | `8.13 ms` | `264.13 GFLOP/s` | `4.77e-6` / `2.30e-7` | `37.38x` / `6.81x` |
| `1024 x 1024` | `2.15 G` | **Metal 3 (`MatrixF16`, `half4`)** | **`4.44 ms`** | **`484.16 GFLOP/s`** | `1.36e-1` / `4.69e-3` | **`68.51x` / `12.49x`** |

## 6.4 Silicon Scale and Power Instrumentation

Hardware width and directly sampled sensor readings for both targets are listed in Table 6-3. On `MacBookPro16,2`, whole-machine USB-C Power Delivery input is queried via `ioreg -rn AppleSmartBattery` (`SystemLoad = 26.12 W` at `19.876 V x 1.314 A` across 14 consecutive `matmul` runs; isolated GPU package wattage requires privileged `sudo powermetrics`). On Orange Pi 3B, `/sys/class/power_supply/` is empty and `hwmon0..2` contain thermal diodes only; board wattage cannot be read from software and requires an external inline USB-C wattmeter.

**Table 6-3. Silicon width and hardware telemetry sampled during `matmul` on both testbeds.**

| Hardware Property | Orange Pi 3B (ARM Mali-G52 2EE) | MacBookPro16,2 (Intel Iris Plus G7) |
| :--- | :--- | :--- |
| **Shader Cores / EUs** | `1` core (`2` Execution Engines) | `64` Execution Units (Gen11) |
| **FP32 / FP16 ALU Lanes** | `16` FP32 / `32` FP16 ALUs | `512` FP32 / `1024` FP16 ALUs (`32x` width) |
| **Measured GPU Clock (Load)** | `800 MHz` (`240/253` active 50 ms samples) | Driver-managed dynamic frequency |
| **Measured Voltage / Thermal** | `vdd_gpu: 0.85 -> 1.00 V`, `gpu_thermal: 49.4 - 54.4 C` | `SystemVoltageIn: 19.876 V`, `SystemCurrentIn: 1.314 A` |
| **Measured Power Sensor** | None on board (`hwmon0..2` thermal only; external USB-C meter required) | `26.12 W` whole-machine USB-C PD (`AppleSmartBattery` `SystemLoad`) |
| **Measured `1024x1024` (`f32` / `f16`)** | `8.47 GF/s` (`33.1%` peak) / `11.38 GF/s` (`22.2%` peak) | `264.13 GF/s` / `484.16 GF/s` |

The raw throughput difference reflects silicon area: Intel Iris Plus G7 integrates `32x` as many ALU lanes per cycle (`512` FP32 / `1024` FP16 ALUs) with wider dual-channel memory bandwidth than the single-core Mali-G52 2EE (`16` FP32 / `32` FP16 ALUs).

## 6.5 Reproducing Benchmark Runs

```bash
# 1. Local verification and Metal 3 / Linux GPU benchmark
RUSTFLAGS="-D warnings" cargo test --all-targets
cargo run --release --example quickstart
cargo run --release --example kernel
cargo run --release --example matmul

# 2. Orange Pi 3B deployment, bare-metal panfrost probe, and Mali-G52 benchmark
./scripts/deploy_opi.sh <user>@<board-host>
```

<div class="callout summary">
<span class="label">Summary</span>

Across two distinct silicon budgets running identical Rust source code, `32 x 32` register tiling paired with packed half-precision storage achieves `10.41x` speedup over 1-core CPU (`2.79x` over 4-core CPU) on the 16-ALU ARM Mali-G52 2EE and `68.51x` speedup over 1-core CPU (`12.49x` over 8-thread CPU) on the 512-ALU Intel Iris Plus G7, with bit-identical numerical accuracy (`f32` `rel_l2 = 2.30e-7`, `f16` `rel_l2 = 4.69e-3`) across both architectures.

</div>
