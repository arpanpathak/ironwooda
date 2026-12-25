# 6. Empirical Benchmarks, Numerical Verification, and Hardware Telemetry

<img class="plate" src="art/ch06-plate.svg" alt="Section 06: Benchmarks, measured 1024x1024 GEMM throughput, and silicon ALU counts">

Fast numbers that have not been verified against a reference answer are worthless, and fast numbers measured without understanding clocks, power limits, and synchronization barriers are misleading. Systems benchmarking is an experimental science: every claim in `examples/matmul.rs` must state what baseline it compares against, what error metric proves the result is right, and what the hardware sensors actually reported during the run.

This chapter walks through the complete empirical measurements collected on both physical testbeds (the embedded Orange Pi 3B with ARM Mali-G52 2EE, and the MacBookPro16,2 with Intel Iris Plus G7) and explains how to interpret both throughput and floating-point accuracy from first principles.

## 6.1 Four Rules of Honest GPU Benchmarking

Every measurement reported by `examples/matmul.rs` enforces four experimental controls:

1. **Compare against all CPU cores alongside single-core baselines:** A GPU kernel that beats a single slow CPU thread while losing to four or eight CPU threads has not earned its transfer overhead. Every table reports speedups against *both* 1-core and all-core (`4c` / `8c`) host CPU `ikj` baselines. (Note also that `ikj` is a pure-Rust cache-friendly reference loop rather than a vendor assembly BLAS like Accelerate or OpenBLAS; comparing against theoretical silicon peak alongside CPU speedup keeps the absolute efficiency transparent.)
2. **Warm up before starting the clock:** As explained in Section 1.2, embedded and mobile GPUs wake from power-gating at minimum clock (`200 MHz`) and compile pipelines on first use. Every kernel executes one full untimed warmup iteration before timed runs begin.
3. **Synchronize end-to-end inside the timing window:** GPU command submission is asynchronous by default. Timing only `glDispatchCompute` or `commit` measures host enqueue latency (microseconds), not GPU math. Every timed run waits for hardware completion (`glFinish()` on Linux GLES; `waitUntilCompleted` on Metal).
4. **Verify numerically on non-exact floats:** Exact binary fractions such as `0.25` and `0.5` hide subtle rounding bugs (including the `f16` mantissa-carry bug discussed in Section 5.4). `examples/matmul.rs` tests deterministic pseudo-random `f32` matrices in `[-0.5, 0.5]` and computes both **maximum absolute error** and **relative L2 error**:

$$\text{rel\_l2}(C_{\text{gpu}}, C_{\text{cpu}}) = \frac{\|C_{\text{gpu}} - C_{\text{cpu}}\|_2}{\|C_{\text{cpu}}\|_2}$$

### Predicting Floating-Point Error Before Running the Benchmark

Students are often alarmed when `f16` matrix multiplication at `1024 x 1024` reports `max_err = 0.136` while `f32` reports `4.77e-6`. Is `0.136` a bug, or exact IEEE 754 math?

We can check with a one-line back-of-the-envelope estimate. IEEE 754 `f16` has `10` mantissa bits, giving machine epsilon \\(\varepsilon_{\text{f16}} = 2^{-10} \approx 9.77 \times 10^{-4}\\). When summing \\(K = 1024\\) independent random products, rounding errors perform a random walk whose standard deviation grows as \\(\sqrt{K} = \sqrt{1024} = 32\\). The expected relative error is on the order of:

$$\text{rel\_l2} \approx c \cdot \sqrt{K} \cdot \varepsilon_{\text{f16}} \quad \text{and scales by } \sqrt{2} \text{ each time } K \text{ doubles.}$$

Check our measured `f16` relative L2 errors in Tables 6-1 and 6-2: `2.37e-3` at `256`, `3.32e-3` at `512` (ratio `1.40`, right next to \\(\sqrt{2} \approx 1.414\\)), and `4.69e-3` at `1024` (ratio `1.413`). The error matches theoretical IEEE 754 half-precision behavior to three significant figures, and bit-identical error metrics across ARM Mali and Intel Metal confirm that both backends perform exact IEEE 754 arithmetic.

<figure>
<img src="figures/ch06_speedup_chart.svg" alt="Measured 1024x1024 Matrix Multiplication throughput chart comparing Orange Pi 3B Mali-G52 and macOS Metal 3 with ALU counts and verified telemetry"/>
</figure>

## 6.2 Embedded ARM Testbed: Orange Pi 3B (RK3566 / Mali-G52 2EE)

Configuration: Linux `6.18.45-current-rockchip64`, Mesa `26.0.8` Panfrost (`Mali-G52 r1 MC1`, `1` shader core, `16` FP32 / `32` FP16 ALUs, `8`-wide warps).

Polling `/sys/class/devfreq/fde60000.gpu/cur_freq` every `50 ms` throughout the benchmark confirms that `240` of `253` active samples locked solidly at **`800 MHz`**, while `vdd_gpu` stepped from `0.85 V` to `1.00 V` and `gpu_thermal` stayed between `49.4` and `54.4 C` with zero thermal throttling.

From hardware clock and ALU count, we compute the theoretical silicon ceiling directly:

$$P_{\text{peak, FP32}} = 16\text{ ALUs} \times 2\text{ FLOPs/FMA} \times 0.80\text{ GHz} = 25.60\text{ GFLOP/s}$$

$$P_{\text{peak, FP16}} = 32\text{ ALUs} \times 2\text{ FLOPs/FMA} \times 0.80\text{ GHz} = 51.20\text{ GFLOP/s}$$

Our `32 x 32` register-tiled kernels sustain **`32.1%` to `33.1%` of theoretical FP32 silicon peak** (`8.23` to `8.47 GFLOP/s`) and **`21.8%` to `22.6%` of FP16 peak** (`11.15` to `11.57 GFLOP/s`).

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

One crucial lesson stands out in Table 6-1: **offloading to a GPU is not automatically faster than the CPU.** At `1024 x 1024`, both the baseline GPU kernel (`0.26x` vs. 4-core CPU) and the `8 x 8` shared-memory kernel (`0.61x`) lose decisively to four Cortex-A55 cores. Only once register tiling raises operational intensity to `8.0` and `16.0` FLOP/byte does the single-core embedded GPU pull decisively ahead (`2.07x` in `f32`, `2.79x` in `f16x2`), freeing the CPU cluster for other work.

## 6.3 Laptop Testbed: MacBookPro16,2 (Intel Iris Plus G7 / macOS Metal 3)

Configuration: macOS Darwin `25.6.0`, Intel Core i5-1038NG7 (`4` cores / `8` threads, `16 GiB` unified memory), Intel Iris Plus Graphics G7 (`64` Execution Units, `512` FP32 / `1024` FP16 ALUs, `32`-wide SIMD-groups) driven through `src/backend/macos_metal.rs`.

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

Note one transparent limitation of `examples/matmul.rs` in version `0.2.0`: `a.to_f16()` and `b.to_f16()` pack inputs on the host prior to the timed GPU loop. Moving half-precision packing onto the GPU (Stage 0 of the roadmap) will allow future benchmark tables to include end-to-end conversion time directly.

## 6.4 Silicon Scale and Power Telemetry

Comparing the two machines side by side illustrates how GPU performance scales with silicon area (Table 6-3). Intel Iris Plus G7 packs **`32x` more ALU lanes** than the single-core Mali-G52 (`512` vs. `16` FP32 lanes) alongside wider dual-channel memory. Correspondingly, `1024 x 1024` FP32 throughput scales by `31.2x` (`264.13 / 8.47`, and up to `40x` in cool thermal runs reaching `345 GFLOP/s`), almost directly proportional to ALU count.

Equally important is reporting **only what physical sensors actually measure**:

- On `MacBookPro16,2`, `ioreg -rn AppleSmartBattery` reports whole-machine USB-C Power Delivery input (`SystemLoad = 26.12 W` at `19.876 V x 1.314 A` across 14 consecutive runs). Measuring isolated GPU package wattage requires privileged `sudo powermetrics`.
- On Orange Pi 3B, `/sys/class/power_supply/` is empty and `hwmon0..2` contain thermal diodes only. No onboard current shunt exists, so board wattage requires an external inline USB-C wattmeter rather than a software guess.

**Table 6-3. Silicon width and verified hardware telemetry sampled during `matmul` on both testbeds.**

| Hardware Property | Orange Pi 3B (ARM Mali-G52 2EE) | MacBookPro16,2 (Intel Iris Plus G7) |
| :--- | :--- | :--- |
| **Shader Cores / EUs** | `1` core (`2` Execution Engines) | `64` Execution Units (Gen11) |
| **FP32 / FP16 ALU Lanes** | `16` FP32 / `32` FP16 ALUs | `512` FP32 / `1024` FP16 ALUs (`32x` width) |
| **Measured GPU Clock (Load)** | `800 MHz` (`240/253` active 50 ms samples) | Driver-managed dynamic frequency |
| **Measured Voltage / Thermal** | `vdd_gpu: 0.85 -> 1.00 V`, `gpu_thermal: 49.4 - 54.4 C` | `SystemVoltageIn: 19.876 V`, `SystemCurrentIn: 1.314 A` |
| **Measured Power Sensor** | None on board (`hwmon0..2` thermal only; external USB-C meter required) | `26.12 W` whole-machine USB-C PD (`AppleSmartBattery` `SystemLoad`) |
| **Measured `1024x1024` (`f32` / `f16`)** | `8.47 GF/s` (`33.1%` peak) / `11.38 GF/s` (`22.2%` peak) | `264.13 GF/s` / `484.16 GF/s` |

## 6.5 Reproducing the Experiments and Student Exercises

Anyone with a MacBook, Linux laptop, or ARM single-board computer can reproduce every verification test and benchmark locally:

```bash
# 1. Verify compilation with zero warnings and run all unit tests
RUSTFLAGS="-D warnings" cargo test --all-targets

# 2. Run the scientific quickstart, custom kernels, and 4-tier GEMM benchmark
cargo run --release --example quickstart
cargo run --release --example kernel
cargo run --release --example matmul

# 3. Deploy and run the bare-metal Panfrost probe and benchmark on an Orange Pi 3B
./scripts/deploy_opi.sh <user>@<board-host>
```

### Suggested Hands-On Exercises

1. **Measure the Warmup Effect (Chapter 1):** Remove the untimed warmup call inside `measure_ms` in `examples/matmul.rs` and run `256 x 256` with `iters = 1`. Observe how much latency comes from shader compilation and DVFS ramp-up compared to steady-state execution.
2. **Break Memory Coalescing Deliberately (Chapter 2):** In `examples/kernel.rs`, swap `col` and `row` inside `run_2d_matmul` so consecutive `X` lanes walk down columns instead of across rows, increase matrix size to `512 x 512`, and measure the bandwidth penalty.
3. **Write a 2D Procedural Graphics Kernel (Chapters 2 and 4):** Extend the signed-distance circle example from Section 2.3 into a 2D plasma interference pattern or concentric rings using `Matrix::tabulate_gpu` and write the resulting floats to a grayscale `.pgm` image file from Rust.
4. **Verify `f16` Error Scaling (Chapter 5 and 6):** Add a `128 x 128` row to `SIZES` in `examples/matmul.rs` and check whether `rel_l2` drops by approximately \\(\sqrt{2}\\) relative to `256 x 256`.

<div class="callout summary">
<span class="label">Key Takeaways</span>

Honest benchmarking pairs all-core CPU baselines, warmup stabilization, end-to-end synchronization, and theoretical peak percentages with element-by-element numerical error checks. Across two radically different machines executing identical Rust source code, register blocking and packed half-precision arithmetic deliver a `10.4x` speedup over 1-core CPU (`2.8x` over 4-core CPU) on ARM Mali-G52 and a `68.5x` speedup over 1-core CPU (`12.5x` over 8-thread CPU) on Intel Iris Plus Metal 3, with bit-identical IEEE 754 accuracy across both architectures.

</div>
