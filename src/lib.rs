//! # Ironwooda (`ironwooda`)
//!
//! Portable GPU compute runtime in Rust 2024 targeting Linux DRM/Mali/Mesa GPUs,
//! macOS Apple Metal 3 GPUs, and multi-core host CPUs.
//!
//! ## Architecture
//!
//! - [`sci`]: High-level scientific computing types ([`Array`], [`Matrix`], [`MatrixF16`],
//!   [`Precision`]) with automatic GPU discovery via [`default_gpu`], native arithmetic
//!   operators, pure Rust algebraic GPU maps, and compact [`std::fmt::Display`] formatting.
//! - [`core`]: 3D launch geometry ([`Dim3`], [`Grid`]) and typed [`UniformArgs`].
//! - [`dsl`]: Algebraic expression AST ([`Expr`], [`KernelBody`], [`ShaderLang`]) and
//!   [`KernelSpec`] lowering cleanly to GLSL 3.10 ES, Apple Metal 3, and CPU evaluation.
//! - [`ops`]: IEEE 754 binary16 packing ([`pack_f16x2`], [`F16_MAX_FINITE`]), tiled GEMM shaders,
//!   and single-pass fused [`Pipe`] chains.
//! - [`runtime`]: Explicit [`Gpu`], [`Buf<T>`], [`Mat<T>`], [`Kernel`], and alignment constants
//!   ([`DEFAULT_WORKGROUP_1D`], [`REG32_TILE_M`], [`REG32_TILE_K`], [`REG32_TILE_N`]).
//! - [`backend`]: Execution backends for Linux DRM/GLES, macOS Metal 3, and multi-core CPUs.
//! - [`drm`]: Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 job descriptors.

#![warn(missing_docs)]

pub mod backend;
pub mod core;
pub mod drm;
pub mod dsl;
pub mod error;
pub mod ops;
pub mod runtime;
pub mod sci;

pub use backend::{BackendKind, DeviceInfo};
pub use core::{Dim3, Grid, Uniform, UniformArgs};
#[cfg(target_os = "linux")]
pub use drm::MaliBuffer;
pub use drm::{MaliDrmDevice, MaliInfo, MaliJobHeader, MaliWriteValueJob};
pub use dsl::{
    Access, BinOp, BufferParam, CmpOp, Cond, CoordinateMode, Expr, GpuScalar, KernelBody,
    KernelSpec, Scalar, ShaderLang, UnaryOp, UniformParam,
};
pub use error::GpuError;
pub use ops::{F16_MAX_FINITE, Pipe, f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};
pub use runtime::{
    Buf, BufArgs, DEFAULT_WORKGROUP_1D, Gpu, Kernel, MATMUL_WORKGROUP_EDGE, Mat, MatmulAlgo,
    REG32_TILE_K, REG32_TILE_M, REG32_TILE_N, WATCHDOG_STRIPE_NAIVE_ROWS,
    WATCHDOG_STRIPE_THRESHOLD_ROWS, WATCHDOG_STRIPE_TILED_ROWS,
};
pub use sci::{Array, Matrix, MatrixF16, Precision, default_gpu, device_info};

/// Opens an explicit compute device handle (hardware GPU on Linux or macOS, else multi-core CPU).
///
/// For everyday numerical computing without passing a [`Gpu`] handle around, use [`Array`],
/// [`Matrix`], and [`MatrixF16`] directly.
///
/// # Errors
///
/// Returns [`GpuError`] if device initialization fails.
pub fn gpu() -> Result<Gpu, GpuError> {
    Gpu::auto()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_fit_and_2d() -> Result<(), GpuError> {
        let grid_1d = Grid::fit(1000, DEFAULT_WORKGROUP_1D)?;
        assert_eq!(grid_1d.blocks, Dim3::new(16, 1, 1));
        assert_eq!(grid_1d.threads, Dim3::new(DEFAULT_WORKGROUP_1D, 1, 1));

        let grid_2d = Grid::grid_2d(512, 512, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;
        assert_eq!(grid_2d.total_blocks(), 4096);
        assert_eq!(grid_2d.total_threads(), 262_144);

        Ok(())
    }

    #[test]
    fn job_header_packs_type_and_index() {
        let header = MaliJobHeader::new(MaliJobHeader::JOB_TYPE_WRITE_VALUE, 1);
        assert_eq!(header.flags_and_index, 1 | (2 << 1) | (1 << 16));
    }

    #[test]
    fn f16_round_trip_exact_binary_fractions() {
        for &val in &[-3.5_f32, -0.375, -0.125, 0.0, 0.25, 1.5, 42.0] {
            assert_eq!(f16_to_f32(f32_to_f16(val)), val);
        }

        // Verify mantissa-rounding carry near powers of two (0.4999 -> 0.5, not 0.25).
        assert_eq!(f16_to_f32(f32_to_f16(0.4999_f32)), 0.5_f32);
        assert_eq!(f16_to_f32(f32_to_f16(-0.9999_f32)), -1.0_f32);
    }

    #[test]
    fn algebraic_expr_evaluates_and_lowers_cleanly() {
        let x = Expr::var("x");
        let y = Expr::var("y");
        let formula = Expr::select(x.clone().gt(0.0), x * 2.0 + y, Expr::lit(0.0));

        assert_eq!(formula.eval(&[("x", 3.0), ("y", 1.0)]), 7.0);
        assert_eq!(formula.eval(&[("x", -2.0), ("y", 5.0)]), 0.0);
        assert!(formula.to_shader(ShaderLang::GlslEs31).contains('?'));
        assert!(formula.to_shader(ShaderLang::Metal3).contains('?'));
    }

    #[test]
    fn scientific_array_and_matrix_workflow() {
        let x = array![-4.0, -1.0, 2.0, 5.0];
        let y = array![1.0, 2.0, 3.0, 4.0];

        let activated = (&x + &y)
            .mul(2.0)
            .add(1.0)
            .relu()
            .clamp(0.0, 15.0);

        assert_eq!(activated.to_vec(), vec![0.0, 3.0, 11.0, 15.0]);
        assert!((x.dot(&y) - 20.0).abs() < 1e-4);

        let probs = array![1.0, 2.0, 3.0].softmax();
        assert!((probs.sum() - 1.0).abs() < 1e-4);

        let quad = x.square() + &y;
        assert_eq!(quad.to_vec(), vec![17.0, 3.0, 7.0, 29.0]);

        let ramp = array!(start = 1.0, end = 7.0, steps = 4);
        assert_eq!(ramp.to_vec(), vec![1.0, 3.0, 5.0, 7.0]);

        let a = matrix![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ];
        let b = matrix![
            [7.0, 8.0],
            [9.0, 10.0],
            [11.0, 12.0],
        ];
        let c = a.matmul(&b);

        assert_eq!(c.shape(), (2, 2));
        assert_eq!(c.to_vec(), vec![58.0, 64.0, 139.0, 154.0]);

        let filled = matrix!(rows = 4, cols = 4, fill = 0.5);
        assert_eq!(filled.shape(), (4, 4));
    }

    #[test]
    fn masked_scale_uses_native_array_operators() {
        let values = array![1.0, 2.0, 3.0, 4.0];
        let mask = array![1.0, 0.0, 1.0, 1.0];

        let scaled = (&values * &mask) * 3.0;

        assert_eq!(scaled.to_vec(), vec![3.0, 0.0, 9.0, 12.0]);
    }

    #[test]
    fn matmul_f32_and_f16_agree_with_cpu_reference() -> Result<(), GpuError> {
        let n = 64usize;
        let a_data: Vec<f32> = (0..n * n)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        let b_data: Vec<f32> = (0..n * n)
            .map(|i| ((i % 3) as f32 - 1.0) * 0.25)
            .collect();

        let ref_c = Matrix::new(
            n,
            n,
            &backend::cpu::matmul_single_core(&a_data, &b_data, n, n, n),
        );
        let a = Matrix::new(n, n, &a_data);
        let b = Matrix::new(n, n, &b_data);

        let c_f32 = a.matmul(&b);
        let c_f16 = a.to_f16().matmul(&b.to_f16()).to_f32();

        assert!(c_f32.max_diff(&ref_c) < 1e-4);
        assert!(c_f16.max_diff(&ref_c) < 1e-2);
        Ok(())
    }

    #[test]
    fn matmul_f32_and_f16_accurate_on_non_exact_floats() {
        let n = 64usize;
        let mut state = 0x1357_9bdf_u32;
        let mut next_f32 = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32) / (u32::MAX as f32) - 0.5
        };

        let a_data: Vec<f32> = (0..n * n).map(|_| next_f32()).collect();
        let b_data: Vec<f32> = (0..n * n).map(|_| next_f32()).collect();

        let ref_c = Matrix::new(
            n,
            n,
            &backend::cpu::matmul_single_core(&a_data, &b_data, n, n, n),
        );
        let a = Matrix::new(n, n, &a_data);
        let b = Matrix::new(n, n, &b_data);

        let c_f32 = a.matmul(&b);
        let c_f16 = a.to_f16().matmul(&b.to_f16()).to_f32();

        assert!(c_f32.max_diff(&ref_c) < 1e-4);
        assert!(c_f16.max_diff(&ref_c) < 5e-2);
    }

    #[test]
    fn custom_2d_matmul_kernel_runs_on_gpu() -> Result<(), GpuError> {
        let device = gpu()?;

        if !device.is_gpu() {
            return Ok(());
        }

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
        let a_host = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_host = [7.0_f32, 8.0, 9.0, 10.0, 11.0, 12.0];

        let a_buf = device.buf(&a_host)?;
        let b_buf = device.buf(&b_host)?;
        let c_buf = device.zeros::<f32>(4)?;

        let grid = Grid::grid_2d(2, 2, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;
        device.run(&program, grid, (&a_buf, &b_buf, &c_buf), (2u32, 3u32, 2u32))?;

        assert_eq!(c_buf.read()?, vec![58.0, 64.0, 139.0, 154.0]);
        Ok(())
    }
}
