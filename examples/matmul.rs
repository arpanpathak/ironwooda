//! Matrix multiplication (`C = A * B`) benchmark across CPU and GPU tiers.
//!
//! Compares single-core CPU, multi-core CPU, and four GPU kernel tiers (`Naive`,
//! `SharedTiled8`, `RegTiled32` in `f32`, and `MatrixF16` in `f16x2` / `half4`)
//! on deterministic non-exact `f32` inputs in `[-0.5, 0.5]`.
//!
//! For custom kernels and step-by-step usage, see `examples/kernel.rs` and
//! `examples/quickstart.rs`.

use std::time::Instant;

use ironwooda::backend::cpu;
use ironwooda::{GpuError, Matrix, MatmulAlgo, default_gpu, device_info};

/// Square matrix sizes and timed iteration counts.
const SIZES: &[(usize, u32)] = &[(256, 5), (512, 3), (1024, 2)];

/// Deterministic Xorshift32 generator producing non-exact `f32` values in `[-0.5, 0.5]`.
fn random_vec(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32) / (u32::MAX as f32) - 0.5
        })
        .collect()
}

/// Returns `(max_abs_err, relative_l2_err)` against `reference`.
fn error_metrics(actual: &[f32], reference: &[f32]) -> (f32, f32) {
    let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0_f32, 0.0_f64, 0.0_f64);

    for (&a, &r) in actual.iter().zip(reference) {
        let diff = (a - r) as f64;
        max_abs = max_abs.max(diff.abs() as f32);
        diff_sq += diff * diff;
        ref_sq += (r as f64) * (r as f64);
    }

    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq.sqrt() / ref_sq.sqrt()) as f32
    } else {
        0.0
    };

    (max_abs, rel_l2)
}

/// Measures mean milliseconds across `iters` runs after an untimed warmup.
fn measure_ms<T>(iters: u32, mut run: impl FnMut() -> Result<T, GpuError>) -> Result<(f64, T), GpuError> {
    let first = run()?;
    let start = Instant::now();

    for _ in 0..iters {
        let _ = run()?;
    }

    Ok(((start.elapsed().as_secs_f64() * 1000.0) / f64::from(iters), first))
}

fn print_row(label: &str, ms: f64, flops: f64, err: (f32, f32), cpu_1c: f64, cpu_all: f64, cores: usize) {
    println!(
        "  {label:<28} : {:8.2} ms | {:7.2} GF/s | max={:.2e} rel_l2={:.2e} | {:5.2}x 1c | {:5.2}x {cores}c",
        ms,
        flops / (ms * 1e6),
        err.0,
        err.1,
        cpu_1c / ms,
        cpu_all / ms
    );
}

fn benchmark_size(n: usize, iters: u32) -> Result<(), GpuError> {
    let a_data = random_vec(n * n, 0x1357_9bdf ^ (n as u32));
    let b_data = random_vec(n * n, 0x2468_ace1 ^ (n as u32));
    let flops = 2.0 * (n as f64).powi(3);
    let cores = std::thread::available_parallelism().map(usize::from).unwrap_or(1);

    let t0 = Instant::now();
    let reference = cpu::matmul_single_core(&a_data, &b_data, n, n, n);
    let cpu_1c = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let parallel = cpu::matmul_parallel(&a_data, &b_data, n, n, n, cores);
    let cpu_all = t1.elapsed().as_secs_f64() * 1000.0;

    println!("\n=== MatMul {n}x{n} ({:.1} MFLOPs) ===", flops / 1e6);
    println!("  {:<28} : {:8.2} ms | {:7.2} GF/s | reference", "CPU 1-core ikj (f32)", cpu_1c, flops / (cpu_1c * 1e6));
    print_row(&format!("CPU {cores}-core ikj (f32)"), cpu_all, flops, error_metrics(&parallel, &reference), cpu_1c, cpu_all, cores);

    if !default_gpu().is_gpu() {
        return Ok(());
    }

    let a = Matrix::new(n, n, &a_data);
    let b = Matrix::new(n, n, &b_data);

    for (label, algo) in [
        ("GPU Naive (f32)", MatmulAlgo::Naive),
        ("GPU 8x8 Tiled (f32)", MatmulAlgo::SharedTiled8),
        ("GPU 32x32 RegTiled (f32)", MatmulAlgo::RegTiled32),
    ] {
        let (ms, out) = measure_ms(iters, || a.try_matmul_with(&b, algo))?;
        let err = error_metrics(&out.to_vec(), &reference);
        print_row(label, ms, flops, err, cpu_1c, cpu_all, cores);
        assert!(err.0 < 1e-2, "{label} max_err exceeded tolerance: {}", err.0);
    }

    let (a16, b16) = (a.to_f16(), b.to_f16());
    let (ms, out16) = measure_ms(iters, || a16.try_matmul(&b16))?;
    let err16 = error_metrics(&out16.to_vec_f32(), &reference);
    print_row("GPU 32x32 RegTiled (f16x2)", ms, flops, err16, cpu_1c, cpu_all, cores);
    assert!(err16.1 < 2e-2, "f16 rel_l2 exceeded tolerance: {}", err16.1);

    Ok(())
}

fn main() -> Result<(), GpuError> {
    let info = device_info();
    println!("Device: {} ({})", info.name, info.backend.label());

    for &(size, iters) in SIZES {
        benchmark_size(size, iters)?;
    }

    Ok(())
}
