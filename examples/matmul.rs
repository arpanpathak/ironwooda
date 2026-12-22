//! Cross-hardware Matrix Multiplication (`C = A * B`) walkthrough and benchmark.
//!
//! Structure of this example:
//! - **Part 1 (Manual vs Automated):** Computes a `4x4` product with an explicit `row -> k -> col`
//!   loop and compares it element-by-element against [`Matrix::matmul`] on the GPU.
//! - **Part 2 (Throughput Scaling):** Measures six implementations across `256x256`, `512x512`,
//!   and `1024x1024` matrices:
//!   1. Host CPU single-core `i-k-j` (`f32`)
//!   2. Host CPU all-core parallel `i-k-j` (`f32`)
//!   3. GPU [`MatmulAlgo::Naive`] (`f32`, 1 output per thread)
//!   4. GPU [`MatmulAlgo::SharedTiled8`] (`8x8` shared workgroup tile, `f32`)
//!   5. GPU [`MatmulAlgo::RegTiled32`] (`32x32` register-tiled `4x4`/thread `vec4`, `f32`)
//!   6. GPU [`MatrixF16::matmul`] (`32x32` register-tiled packed `f16x2` / `half4`, `2 bytes/elem`)

use std::time::Instant;

use ironwooda::backend::cpu;
use ironwooda::{GpuError, Matrix, MatrixF16, MatmulAlgo, default_gpu, device_info};

/// Square matrix dimensions `(n, timed_iterations)` evaluated in Part 2.
///
/// Larger sizes run fewer timed iterations to keep total wall-clock benchmark time short
/// on low-power single-board computers while still reporting steady-state throughput.
const BENCHMARK_SIZES: &[(usize, u32)] = &[(256, 5), (512, 3), (1024, 2)];

/// Maximum tolerated absolute element error for `f32` GPU kernels against CPU reference.
const MAX_F32_ERROR: f32 = 1e-2;

/// Maximum tolerated absolute element error for packed `f16` GPU kernels against CPU reference.
const MAX_F16_ERROR: f32 = 0.25;

/// Timing and numerical accuracy measurements for one matrix multiplication tier.
struct Metrics {
    mean_ms: f64,
    gflops: f64,
    max_err: f32,
}

/// Explicit manual matrix multiplication `C (m x n) = A (m x k) * B (k x n)`.
///
/// Written in standard mathematical `row -> k -> col` order so readers can see the exact
/// inner loop directly beside the automated GPU [`Matrix::matmul`] call.
fn manual_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0_f32; m * n];

    for row in 0..m {
        for k_idx in 0..k {
            let a_val = a[row * k + k_idx];

            for col in 0..n {
                c[row * n + col] += a_val * b[k_idx * n + col];
            }
        }
    }

    c
}

/// Part 1: Demonstrates manual looping vs automated GPU multiplication on a small `4x4` matrix.
fn run_manual_vs_automated_demo() {
    let (m, k, n) = (4, 4, 4);

    // Deterministic values easy to inspect by eye.
    let a_data: Vec<f32> = (0..m * k).map(|i| (i % 5) as f32 * 0.5).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| (i % 3 + 1) as f32 * 0.25).collect();

    // 1. Manual loop across dimensions (m, k, n).
    let c_manual = Matrix::new(m, n, &manual_matmul(&a_data, &b_data, m, k, n));

    // 2. Automated GPU matrix multiplication in one call.
    let a = Matrix::new(m, k, &a_data);
    let b = Matrix::new(k, n, &b_data);
    let c_auto = a.matmul(&b);

    println!("\n=== Part 1: Manual Loop vs Automated GPU MatMul ({m}x{k} * {k}x{n}) ===");
    println!("Max error (manual vs GPU): {:.2e}", c_auto.max_diff(&c_manual));

    // Loop directly over rows of the GPU result to verify values.
    for (row, vals) in c_auto.rows_vec().iter().enumerate() {
        println!("  row {row}: {vals:?}");
    }
}

/// Measures an `f32` [`MatmulAlgo`] tier using one untimed warmup pass followed by `iters` runs.
fn bench_f32_tier(
    a: &Matrix,
    b: &Matrix,
    ref_c: &Matrix,
    algo: MatmulAlgo,
    iters: u32,
    flops: f64,
) -> Result<Metrics, GpuError> {
    // Warmup triggers lazy shader compilation and verifies numerical accuracy.
    let warmup = a.try_matmul_with(b, algo)?;
    let max_err = warmup.max_diff(ref_c);

    let t0 = Instant::now();

    for _ in 0..iters {
        let _ = a.try_matmul_with(b, algo)?;
    }

    let mean_ms = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    Ok(Metrics {
        mean_ms,
        gflops: flops / (mean_ms * 1e6),
        max_err,
    })
}

/// Measures packed half-precision [`MatrixF16::matmul`] with inputs pre-packed in GPU memory.
fn bench_f16_tier(
    a16: &MatrixF16,
    b16: &MatrixF16,
    ref_c: &Matrix,
    iters: u32,
    flops: f64,
) -> Result<Metrics, GpuError> {
    // Warmup compiles the f16x2 / half4 shader and checks error against the f32 CPU reference.
    let warmup = a16.try_matmul(b16)?;
    let max_err = warmup.to_f32().max_diff(ref_c);

    let t0 = Instant::now();

    for _ in 0..iters {
        let _ = a16.try_matmul(b16)?;
    }

    let mean_ms = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    Ok(Metrics {
        mean_ms,
        gflops: flops / (mean_ms * 1e6),
        max_err,
    })
}

/// Formats one benchmark row with latency, throughput, accuracy, and speedups vs 1-core and all-core CPU.
fn print_gpu_row(label: &str, m: &Metrics, cpu_1c_ms: f64, cpu_nc_ms: f64, cores: usize) {
    println!(
        "  {label:<31} : {:8.2} ms | {:7.2} GFLOP/s | max_err={:.2e} | {:6.2}x vs 1c | {:5.2}x vs {cores}c",
        m.mean_ms,
        m.gflops,
        m.max_err,
        cpu_1c_ms / m.mean_ms,
        cpu_nc_ms / m.mean_ms
    );
}

/// Part 2: Benchmarks all CPU and GPU tiers for a single square dimension `n x n`.
fn benchmark_size(n: usize, iters: u32) -> Result<(), GpuError> {
    let elems = n * n;

    // Exact binary fractions (multiples of 1/8) stay representable with zero rounding in f16.
    let a_data: Vec<f32> = (0..elems).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
    let b_data: Vec<f32> = (0..elems).map(|i| ((i % 5) as f32 - 2.0) * 0.125).collect();

    // Dense matrix multiply performs 2 * n^3 floating-point ops (n^3 multiplies + n^3 adds).
    let flops = 2.0 * (n as f64).powi(3);
    let mb_f32 = (3 * elems * 4) as f64 / (1024.0 * 1024.0);
    let mb_f16 = (3 * elems * 2) as f64 / (1024.0 * 1024.0);
    let cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    // 1. CPU single-core reference (`i-k-j` loop order).
    let t1 = Instant::now();
    let ref_vec = cpu::matmul_single_core(&a_data, &b_data, n, n, n);
    let cpu_1c_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 2. CPU multi-core parallel reference (row-striped across all host threads).
    let t2 = Instant::now();
    let par_vec = cpu::matmul_parallel(&a_data, &b_data, n, n, n, cores);
    let cpu_nc_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let ref_c = Matrix::new(n, n, &ref_vec);
    let par_c = Matrix::new(n, n, &par_vec);

    println!(
        "\n=== Matrix Multiply {n}x{n} ({:.2} MFLOPs | f32: {:.2} MB, f16: {:.2} MB) ===",
        flops / 1e6,
        mb_f32,
        mb_f16
    );
    println!(
        "  CPU  (1-core ikj, f32)          : {:8.2} ms | {:7.2} GFLOP/s | reference",
        cpu_1c_ms,
        flops / (cpu_1c_ms * 1e6)
    );
    println!(
        "  CPU  ({cores}-core ikj, f32)          : {:8.2} ms | {:7.2} GFLOP/s | max_err={:.2e} | {:6.2}x vs 1c",
        cpu_nc_ms,
        flops / (cpu_nc_ms * 1e6),
        par_c.max_diff(&ref_c),
        cpu_1c_ms / cpu_nc_ms
    );

    if !default_gpu().is_gpu() {
        return Ok(());
    }

    // Upload matrices once; `to_f16()` keeps packed half-precision data resident on the GPU.
    let a = Matrix::new(n, n, &a_data);
    let b = Matrix::new(n, n, &b_data);
    let a16 = a.to_f16();
    let b16 = b.to_f16();

    // Time all four GPU kernel tiers from naive global loads up to packed f16x2 / half4.
    let naive = bench_f32_tier(&a, &b, &ref_c, MatmulAlgo::Naive, iters, flops)?;
    let tiled = bench_f32_tier(&a, &b, &ref_c, MatmulAlgo::SharedTiled8, iters, flops)?;
    let reg32 = bench_f32_tier(&a, &b, &ref_c, MatmulAlgo::RegTiled32, iters, flops)?;
    let f16 = bench_f16_tier(&a16, &b16, &ref_c, iters, flops)?;

    print_gpu_row("GPU  (naive, f32)", &naive, cpu_1c_ms, cpu_nc_ms, cores);
    print_gpu_row("GPU  (8x8 shared-tiled, f32)", &tiled, cpu_1c_ms, cpu_nc_ms, cores);
    print_gpu_row("GPU  (32x32 reg-tiled 4x4, f32)", &reg32, cpu_1c_ms, cpu_nc_ms, cores);
    print_gpu_row("GPU  (32x32 reg-tiled, f16x2)", &f16, cpu_1c_ms, cpu_nc_ms, cores);

    // Fail loudly if any hardware kernel drifts outside its numerical tolerance.
    if naive.max_err > MAX_F32_ERROR
        || tiled.max_err > MAX_F32_ERROR
        || reg32.max_err > MAX_F32_ERROR
        || f16.max_err > MAX_F16_ERROR
    {
        return Err(GpuError::Runtime(format!(
            "numerical check failed: naive={}, tiled={}, reg={}, f16={}",
            naive.max_err, tiled.max_err, reg32.max_err, f16.max_err
        )));
    }

    Ok(())
}

fn main() -> Result<(), GpuError> {
    let info = device_info();

    println!("Ironwooda Cross-Hardware Matrix Multiplication Benchmark");
    println!("Backend  : {}", info.backend.label());
    println!("Device   : {}", info.name);
    println!("Driver   : {}", info.driver);
    println!(
        "Limits   : max {} threads/workgroup, {}-wide warps",
        info.max_threads_per_group, info.warp_size
    );

    run_manual_vs_automated_demo();

    for &(size, iters) in BENCHMARK_SIZES {
        benchmark_size(size, iters)?;
    }

    Ok(())
}
