//! Two-dimensional scientific matrices [`Matrix`] (`f32`) and [`MatrixF16`] (packed `f16x2`)
//! backed by GPU device memory.
//!
//! Both types bind automatically to [`default_gpu`] and dispatch register-tiled GPU kernels
//! ([`MatmulAlgo::RegTiled32`]) with automatic watchdog row striping on embedded Linux GPUs.

use std::fmt;
use std::ops::{Add, Mul, Sub};

use crate::core::Grid;
use crate::dsl::{Expr, KernelSpec};
use crate::error::GpuError;
use crate::ops::{pack_f16x2, unpack_f16x2};
use crate::runtime::device::MATMUL_WORKGROUP_EDGE;
use crate::runtime::{Buf, Mat, MatmulAlgo};
use crate::sci::default_gpu;

/// Maximum rows and columns shown per axis by [`fmt::Display`] on [`Matrix`] and [`MatrixF16`].
pub const MATRIX_DISPLAY_LIMIT: usize = 4;

/// Floating-point storage precision selector for matrix workloads.
///
/// Using an algebraic sum type lets callers select between full 32-bit precision and packed
/// 16-bit half precision without opaque boolean flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// IEEE 754 binary32 (`4 bytes/elem`), backed by [`Matrix`].
    F32,
    /// Packed IEEE 754 binary16 (`f16x2` / `half4`, `2 bytes/elem`), backed by [`MatrixF16`].
    F16,
}

impl Precision {
    /// Returns the storage size in bytes per matrix element (`4` for `F32`, `2` for `F16`).
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Two-dimensional row-major `f32` matrix resident on the active GPU (or multi-core CPU).
///
/// Supports automated GPU matrix multiplication ([`Matrix::matmul`], [`Matrix::matmul_with`]),
/// half-precision conversion ([`Matrix::to_f16`]) into [`MatrixF16`], elementwise arithmetic
/// (`+`, `-`, `*`), host row iteration ([`Matrix::rows_vec`]), and compact previews via
/// [`fmt::Display`]. Construct easily with [`crate::matrix!`].
pub struct Matrix {
    mat: Mat<f32>,
}

impl Matrix {
    /// Creates an `m x n` matrix on the active GPU from row-major `data`.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count (must be greater than zero).
    /// - `n`: Column count (must be greater than zero).
    /// - `data`: Row-major slice of exact length `m * n`.
    ///
    /// # Panics
    ///
    /// Panics if `m == 0`, `n == 0`, or `data.len() != m * n`. Use [`Matrix::try_new`] for
    /// fallible construction.
    pub fn new(m: usize, n: usize, data: &[f32]) -> Self {
        Self::try_new(m, n, data).expect("failed to upload Matrix to compute device")
    }

    /// Fallible constructor creating an `m x n` matrix from row-major `data`.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count.
    /// - `n`: Column count.
    /// - `data`: Row-major slice of exact length `m * n`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if dimensions are zero or `data.len() != m * n`.
    pub fn try_new(m: usize, n: usize, data: &[f32]) -> Result<Self, GpuError> {
        let mat = default_gpu().mat(m, n, data)?;
        Ok(Self { mat })
    }

    /// Allocates an `m x n` matrix initialized to zero.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count (must be greater than zero).
    /// - `n`: Column count (must be greater than zero).
    pub fn zeros(m: usize, n: usize) -> Self {
        let mat = default_gpu()
            .mat_zeros::<f32>(m, n)
            .expect("Matrix::zeros requires positive dimensions");

        Self { mat }
    }

    /// Allocates an `m x n` matrix filled with `1.0`.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count (must be greater than zero).
    /// - `n`: Column count (must be greater than zero).
    pub fn ones(m: usize, n: usize) -> Self {
        Self::fill(m, n, 1.0)
    }

    /// Allocates an `m x n` matrix filled with `value`.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count (must be greater than zero).
    /// - `n`: Column count (must be greater than zero).
    /// - `value`: Constant `f32` written to every cell.
    pub fn fill(m: usize, n: usize, value: f32) -> Self {
        Self::new(m, n, &vec![value; m * n])
    }

    /// Creates an `n x n` identity matrix with `1.0` on the main diagonal and `0.0` elsewhere.
    ///
    /// # Parameters
    ///
    /// - `n`: Square matrix edge length (must be greater than zero).
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0_f32; n * n];

        for i in 0..n {
            data[i * n + i] = 1.0;
        }

        Self::new(n, n, &data)
    }

    /// Builds an `m x n` matrix on the host by evaluating `f(row, col)` for every cell.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count.
    /// - `n`: Column count.
    /// - `f`: Host closure invoked with `(row, col)` coordinates in `0..m` and `0..n`.
    pub fn from_fn(m: usize, n: usize, f: impl Fn(usize, usize) -> f32) -> Self {
        let mut data = Vec::with_capacity(m * n);

        for row in 0..m {
            for col in 0..n {
                data.push(f(row, col));
            }
        }

        Self::new(m, n, &data)
    }

    /// Generates an `m x n` matrix directly on the GPU from a pure Rust [`Expr`] closure.
    ///
    /// The closure receives `(row, col)` as `f32` [`Expr`] variables and returns an algebraic
    /// expression lowered cleanly to GLSL 3.10 ES, Apple Metal 3, or host CPU threads.
    ///
    /// Example: `Matrix::tabulate_gpu(4, 4, |row, col| row * 4.0 + col)`.
    ///
    /// # Parameters
    ///
    /// - `m`: Row count (must be greater than zero).
    /// - `n`: Column count (must be greater than zero).
    /// - `build`: Closure constructing the per-cell [`Expr`] from `(row, col)`.
    pub fn tabulate_gpu(m: usize, n: usize, build: impl FnOnce(Expr, Expr) -> Expr) -> Self {
        Self::try_tabulate_gpu(m, n, build).expect("Matrix::tabulate_gpu failed")
    }

    /// Fallible version of [`Matrix::tabulate_gpu`].
    ///
    /// # Parameters
    ///
    /// - `m`: Row count.
    /// - `n`: Column count.
    /// - `build`: Closure mapping `(row, col)` [`Expr`] variables to the cell output [`Expr`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `m == 0 || n == 0` or [`GpuError`] on dispatch error.
    pub fn try_tabulate_gpu(
        m: usize,
        n: usize,
        build: impl FnOnce(Expr, Expr) -> Expr,
    ) -> Result<Self, GpuError> {
        if m == 0 || n == 0 {
            return Err(GpuError::InvalidGeometry(
                "tabulate_gpu requires non-zero dimensions",
            ));
        }

        let device = default_gpu();
        let expr = build(Expr::var("row_f"), Expr::var("col_f"));

        if !device.is_gpu() {
            let mut data = Vec::with_capacity(m * n);

            for r in 0..m {
                for c in 0..n {
                    data.push(expr.eval(&[("row_f", r as f32), ("col_f", c as f32)]));
                }
            }

            return Self::try_new(m, n, &data);
        }

        let spec = KernelSpec::tabulate_2d(expr);
        let kernel = device.compile(&spec)?;
        let out = device.zeros::<f32>(m * n)?;
        let grid = Grid::grid_2d(n, m, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;

        device.run(&kernel, grid, &out, (m as u32, n as u32))?;

        Ok(Self {
            mat: Mat {
                buffer: out,
                rows: m,
                cols: n,
            },
        })
    }

    /// Returns the number of rows (`m`).
    pub const fn rows(&self) -> usize {
        self.mat.rows()
    }

    /// Returns the number of columns (`n`).
    pub const fn cols(&self) -> usize {
        self.mat.cols()
    }

    /// Returns `(rows, cols)`.
    pub const fn shape(&self) -> (usize, usize) {
        self.mat.shape()
    }

    /// Returns [`Precision::F32`], the element precision of this matrix.
    pub const fn precision(&self) -> Precision {
        Precision::F32
    }

    /// Borrows the underlying low-level [`Mat<f32>`].
    pub const fn as_mat(&self) -> &Mat<f32> {
        &self.mat
    }

    /// Copies all matrix elements into a flat row-major host `Vec<f32>`.
    pub fn to_vec(&self) -> Vec<f32> {
        self.mat
            .read()
            .expect("failed to read Matrix from compute device")
    }

    /// Copies the matrix into a `Vec<Vec<f32>>` of rows for standard Rust `for` loop iteration.
    pub fn rows_vec(&self) -> Vec<Vec<f32>> {
        let flat = self.to_vec();
        let n = self.cols();

        flat.chunks(n).map(|row| row.to_vec()).collect()
    }

    /// Returns the maximum absolute elementwise difference `max |self[i,j] - other[i,j]|`.
    ///
    /// # Parameters
    ///
    /// - `other`: Reference matrix with identical `(rows, cols)` shape.
    ///
    /// # Panics
    ///
    /// Panics if `self.shape() != other.shape()`.
    pub fn max_diff(&self, other: &Matrix) -> f32 {
        assert_eq!(
            self.shape(),
            other.shape(),
            "Matrix::max_diff requires identical shapes"
        );

        let a = self.to_vec();
        let b = other.to_vec();

        a.iter()
            .zip(&b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    /// Packs this `f32` matrix into a half-precision [`MatrixF16`] on the active GPU.
    ///
    /// Keeps packed `f16x2` storage resident in GPU memory so repeated [`MatrixF16::matmul`]
    /// calls incur zero host-side repacking overhead.
    pub fn to_f16(&self) -> MatrixF16 {
        MatrixF16::from_f32(self)
    }

    /// Computes matrix product `self * rhs` using the fastest aligned [`MatmulAlgo`] kernel.
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n` where `k == self.cols()`.
    pub fn matmul(&self, rhs: &Matrix) -> Self {
        self.try_matmul(rhs)
            .expect("Matrix::matmul requires self.cols() == rhs.rows()")
    }

    /// Fallible version of [`Matrix::matmul`].
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `self.cols() != rhs.rows()`.
    pub fn try_matmul(&self, rhs: &Matrix) -> Result<Self, GpuError> {
        let mat = self.mat.matmul(&rhs.mat)?;
        Ok(Self { mat })
    }

    /// Computes matrix product `self * rhs` using an explicit [`MatmulAlgo`] kernel tier.
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n`.
    /// - `algo`: Explicit [`MatmulAlgo`] tier (`Naive`, `SharedTiled8`, `RegTiled32`, or `Auto`).
    pub fn matmul_with(&self, rhs: &Matrix, algo: MatmulAlgo) -> Self {
        self.try_matmul_with(rhs, algo)
            .expect("Matrix::matmul_with failed")
    }

    /// Fallible version of [`Matrix::matmul_with`].
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n`.
    /// - `algo`: Explicit [`MatmulAlgo`] tier.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if shapes disagree or dispatch fails.
    pub fn try_matmul_with(&self, rhs: &Matrix, algo: MatmulAlgo) -> Result<Self, GpuError> {
        let mat = self
            .mat
            .as_buf()
            .device()
            .matmul_with(&self.mat, &rhs.mat, algo)?;

        Ok(Self { mat })
    }

    /// Computes matrix product `self * rhs` in half precision (`f16x2` / `half4`) and returns `f32`.
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n`.
    pub fn matmul_f16(&self, rhs: &Matrix) -> Self {
        self.try_matmul_f16(rhs)
            .expect("Matrix::matmul_f16 requires m % 32 == 0, k % 8 == 0, n % 32 == 0")
    }

    /// Fallible version of [`Matrix::matmul_f16`].
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand operand matrix of shape `k x n`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if shapes are incompatible or unaligned.
    pub fn try_matmul_f16(&self, rhs: &Matrix) -> Result<Self, GpuError> {
        let mat = self.mat.matmul_f16(&rhs.mat)?;
        Ok(Self { mat })
    }

    /// Transposes this `m x n` matrix into an `n x m` matrix.
    pub fn transpose(&self) -> Self {
        let src = self.to_vec();
        let (m, n) = self.shape();
        let mut dst = vec![0.0_f32; m * n];

        for row in 0..m {
            for col in 0..n {
                dst[col * m + row] = src[row * n + col];
            }
        }

        Self::new(n, m, &dst)
    }

    /// Scales every entry by `factor` on the compute device.
    ///
    /// # Parameters
    ///
    /// - `factor`: Constant scalar multiplier applied to every matrix cell.
    pub fn scale(&self, factor: f32) -> Self {
        let buffer = self
            .mat
            .as_buf()
            .scale(factor)
            .expect("Matrix::scale failed");

        Self {
            mat: Mat {
                buffer,
                rows: self.rows(),
                cols: self.cols(),
            },
        }
    }

    /// Applies elementwise ReLU (`max(x, 0.0)`) on the compute device.
    pub fn relu(&self) -> Self {
        let buffer = self.mat.as_buf().relu().expect("Matrix::relu failed");

        Self {
            mat: Mat {
                buffer,
                rows: self.rows(),
                cols: self.cols(),
            },
        }
    }
}

impl Clone for Matrix {
    fn clone(&self) -> Self {
        Self::new(self.rows(), self.cols(), &self.to_vec())
    }
}

macro_rules! impl_matrix_binop {
    ($trait_name:ident, $method:ident, $op:tt, $msg:expr) => {
        impl $trait_name<&Matrix> for &Matrix {
            type Output = Matrix;

            fn $method(self, rhs: &Matrix) -> Matrix {
                assert_eq!(self.shape(), rhs.shape(), $msg);
                let buffer = (self.mat.as_buf() $op rhs.mat.as_buf())
                    .expect("Matrix binary op failed");
                Matrix {
                    mat: Mat {
                        buffer,
                        rows: self.rows(),
                        cols: self.cols(),
                    },
                }
            }
        }

        impl $trait_name<Matrix> for Matrix {
            type Output = Matrix;

            fn $method(self, rhs: Matrix) -> Matrix {
                (&self $op &rhs)
            }
        }

        impl $trait_name<&Matrix> for Matrix {
            type Output = Matrix;

            fn $method(self, rhs: &Matrix) -> Matrix {
                (&self $op rhs)
            }
        }

        impl $trait_name<Matrix> for &Matrix {
            type Output = Matrix;

            fn $method(self, rhs: Matrix) -> Matrix {
                (self $op &rhs)
            }
        }
    };
}

impl_matrix_binop!(Add, add, +, "Matrix addition requires identical shapes");
impl_matrix_binop!(Sub, sub, -, "Matrix subtraction requires identical shapes");
impl_matrix_binop!(
    Mul,
    mul,
    *,
    "elementwise Matrix multiplication requires identical shapes; use .matmul() for matrix product"
);

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_matrix_preview(f, "Matrix", self.rows(), self.cols(), &self.to_vec())
    }
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

/// Two-dimensional packed IEEE 754 half-precision (`f16x2`) matrix resident on the active GPU.
///
/// Stores two `f16` elements per 32-bit word (`2 bytes/elem`), halving memory bandwidth compared
/// to [`Matrix`] and unlocking dual-rate FP16 throughput on ARM Mali-G52 and Apple Metal 3 GPUs.
/// Convert from [`Matrix`] with [`Matrix::to_f16`] and back with [`MatrixF16::to_f32`].
pub struct MatrixF16 {
    packed: Buf<u32>,
    rows: usize,
    cols: usize,
}

impl MatrixF16 {
    /// Packs an `f32` [`Matrix`] into a GPU-resident [`MatrixF16`].
    ///
    /// # Parameters
    ///
    /// - `matrix`: Source `f32` matrix with an even total element count (`m * n % 2 == 0`).
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() * matrix.cols()` is odd.
    pub fn from_f32(matrix: &Matrix) -> Self {
        let (m, n) = matrix.shape();
        assert!(
            (m * n) % 2 == 0,
            "MatrixF16 requires an even total element count"
        );

        let words = pack_f16x2(&matrix.to_vec());
        let packed = default_gpu()
            .buf(&words)
            .expect("failed to upload MatrixF16 to compute device");

        Self {
            packed,
            rows: m,
            cols: n,
        }
    }

    /// Returns the number of rows (`m`).
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns (`n`).
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `(rows, cols)`.
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns [`Precision::F16`], the element precision of this matrix.
    pub const fn precision(&self) -> Precision {
        Precision::F16
    }

    /// Computes half-precision matrix product `self * rhs` directly on the GPU.
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand [`MatrixF16`] with `self.cols() == rhs.rows()` and aligned dimensions
    ///   (`m % 32 == 0`, `k % 8 == 0`, `n % 32 == 0`).
    pub fn matmul(&self, rhs: &MatrixF16) -> Self {
        self.try_matmul(rhs)
            .expect("MatrixF16::matmul requires m % 32 == 0, k % 8 == 0, n % 32 == 0")
    }

    /// Fallible version of [`MatrixF16::matmul`].
    ///
    /// # Parameters
    ///
    /// - `rhs`: Right-hand [`MatrixF16`] operand.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if dimensions disagree or violate tile alignment.
    pub fn try_matmul(&self, rhs: &MatrixF16) -> Result<Self, GpuError> {
        if self.cols != rhs.rows {
            return Err(GpuError::InvalidGeometry(
                "MatrixF16::matmul requires self.cols() == rhs.rows()",
            ));
        }

        let (m, k, n) = (self.rows, self.cols, rhs.cols);
        let device = self.packed.device();
        let out = device.zeros::<u32>((m * n) / 2)?;

        device.matmul_f16_packed(&self.packed, &rhs.packed, &out, m, k, n)?;

        Ok(Self {
            packed: out,
            rows: m,
            cols: n,
        })
    }

    /// Unpacks this half-precision matrix back into a host `Vec<f32>`.
    pub fn to_vec_f32(&self) -> Vec<f32> {
        let words = self
            .packed
            .read()
            .expect("failed to read MatrixF16 from compute device");

        unpack_f16x2(&words)
    }

    /// Unpacks this half-precision matrix into a single-precision [`Matrix`] on the active GPU.
    pub fn to_f32(&self) -> Matrix {
        Matrix::new(self.rows, self.cols, &self.to_vec_f32())
    }
}

impl fmt::Display for MatrixF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_matrix_preview(f, "MatrixF16", self.rows, self.cols, &self.to_vec_f32())
    }
}

impl fmt::Debug for MatrixF16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

fn format_matrix_preview(
    f: &mut fmt::Formatter<'_>,
    label: &str,
    m: usize,
    n: usize,
    values: &[f32],
) -> fmt::Result {
    let preview_m = m.min(MATRIX_DISPLAY_LIMIT);
    let preview_n = n.min(MATRIX_DISPLAY_LIMIT);

    writeln!(f, "{label}({m}x{n}) [")?;

    for row in 0..preview_m {
        write!(f, "  [")?;

        for col in 0..preview_n {
            if col > 0 {
                write!(f, ", ")?;
            }

            write!(f, "{:.3}", values[row * n + col])?;
        }

        if n > preview_n {
            write!(f, ", ...")?;
        }

        writeln!(f, "]")?;
    }

    if m > preview_m {
        writeln!(f, "  ... ({} more rows)", m - preview_m)?;
    }

    write!(f, "]")
}
