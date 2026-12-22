//! Custom thread-indexed GPU kernels compiled via [`kernel!`].
//!
//! Each kernel compiles once to GLSL 3.10 ES (Linux Mali/Mesa) or Apple Metal 3 (macOS):
//! 1. 1D kernel (`|thread|`): masked scaling across a 1D grid.
//! 2. 2D kernel (`|col, row|`): explicit matrix multiplication verified against [`Matrix::matmul`].

use ironwooda::{
    DEFAULT_WORKGROUP_1D, Gpu, GpuError, Grid, MATMUL_WORKGROUP_EDGE, Matrix, gpu, kernel,
};

/// 1D custom kernel: each GPU thread scales one element when `mask[tid] != 0`.
fn run_1d_masked_scale(device: &Gpu) -> Result<(), GpuError> {
    let spec = kernel! {
        block(64);
        in  src:  [f32],
        in  mask: [u32],
        out dst:  [f32],
        n: u32,
        scale: f32,
        |tid| {
            if (tid < n) {
                dst[tid] = (mask[tid] != 0u) ? (src[tid] * scale) : 0.0;
            }
        }
    };

    let program = device.compile(&spec)?;

    let src = device.buf(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let mask = device.buf(&[1u32, 0, 1, 1, 0, 1])?;
    let dst = device.zeros::<f32>(src.len())?;

    let grid = Grid::fit(src.len(), DEFAULT_WORKGROUP_1D)?;
    device.run(&program, grid, (&src, &mask, &dst), (src.len() as u32, 3.0_f32))?;

    println!("1D masked scale kernel:");
    println!("  src    = {:?}", src.read()?);
    println!("  mask   = {:?}", mask.read()?);
    println!("  output = {:?}\n", dst.read()?);

    Ok(())
}

/// 2D custom kernel: each GPU thread computes one output cell `(row, col)` of `C = A * B`.
fn run_2d_matmul(device: &Gpu) -> Result<(), GpuError> {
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

    let program = device.compile(&spec)?;

    let (m, k, n) = (4usize, 3usize, 4usize);
    let a_host: Vec<f32> = (0..m * k).map(|i| (i + 1) as f32).collect();
    let b_host: Vec<f32> = (0..k * n).map(|i| (i % 4 + 1) as f32).collect();

    let a_buf = device.buf(&a_host)?;
    let b_buf = device.buf(&b_host)?;
    let c_buf = device.zeros::<f32>(m * n)?;

    let grid = Grid::grid_2d(n, m, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;
    device.run(&program, grid, (&a_buf, &b_buf, &c_buf), (m as u32, k as u32, n as u32))?;

    let c_custom = Matrix::new(m, n, &c_buf.read()?);
    let c_auto = Matrix::new(m, k, &a_host).matmul(&Matrix::new(k, n, &b_host));

    println!("2D MatMul kernel ({m}x{k} * {k}x{n}) vs Matrix::matmul:");
    println!("  max error = {:.2e}", c_custom.max_diff(&c_auto));
    println!("{c_custom}");

    Ok(())
}

fn main() -> Result<(), GpuError> {
    let device = gpu()?;
    let info = device.info();

    println!("Active device: {} ({})\n", info.name, info.backend.label());

    if !device.is_gpu() {
        println!("Custom shader compilation requires a hardware GPU backend; skipping.");
        return Ok(());
    }

    run_1d_masked_scale(&device)?;
    run_2d_matmul(&device)?;

    Ok(())
}
