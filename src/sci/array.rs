//! One-dimensional scientific vector [`Array`] backed by GPU device memory.
//!
//! All elementwise arithmetic, fused transforms, and algebraic [`Expr`] maps execute on
//! the active compute device returned by [`default_gpu`], using workgroup width
//! [`DEFAULT_WORKGROUP_1D`] on GPUs or [`Expr::eval`] across host threads on CPUs.

use std::fmt;
use std::ops::{Add, Div, Mul, Sub};

use crate::core::Grid;
use crate::dsl::{Expr, KernelSpec};
use crate::error::GpuError;
use crate::runtime::device::DEFAULT_WORKGROUP_1D;
use crate::runtime::{Buf, Gpu};
use crate::sci::default_gpu;

/// Maximum number of elements printed inline by [`fmt::Display`] before showing a summary count.
pub const ARRAY_DISPLAY_LIMIT: usize = 8;

/// One-dimensional `f32` scientific array resident on the active GPU (or multi-core CPU).
///
/// Supports native arithmetic operators (`+`, `-`, `*`, `/`) with both [`Array`] and `f32`
/// scalars, chainable math methods (`.sin`, `.cos`, `.mul`, `.add`, `.relu`, `.sigmoid`,
/// `.tanh`, `.softmax`, `.normalize`), reductions (`.sum`, `.mean`, `.dot`, `.norm`, `.max_diff`),
/// and compact formatting via [`fmt::Display`]. Construct easily with [`crate::array!`].
pub struct Array {
    buffer: Buf<f32>,
}

impl Array {
    /// Uploads a host `f32` slice onto the active compute device as an [`Array`].
    ///
    /// # Parameters
    ///
    /// - `values`: Non-empty slice of `f32` elements to upload.
    ///
    /// # Panics
    ///
    /// Panics if `values` is empty or device allocation fails. Use [`Array::try_from_slice`]
    /// for fallible error handling.
    pub fn from_slice(values: &[f32]) -> Self {
        Self::try_from_slice(values).expect("failed to upload Array to compute device")
    }

    /// Fallible constructor uploading `values` onto the active [`Gpu`].
    ///
    /// # Parameters
    ///
    /// - `values`: Non-empty slice of `f32` elements to upload.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `values` is empty.
    pub fn try_from_slice(values: &[f32]) -> Result<Self, GpuError> {
        let buffer = default_gpu().buf(values)?;
        Ok(Self { buffer })
    }

    /// Allocates an [`Array`] of `n` zeros on the device.
    ///
    /// # Parameters
    ///
    /// - `n`: Number of `f32` elements (must be greater than zero).
    pub fn zeros(n: usize) -> Self {
        let buffer = default_gpu()
            .zeros::<f32>(n)
            .expect("Array::zeros requires n > 0");

        Self { buffer }
    }

    /// Allocates an [`Array`] of `n` ones on the device.
    ///
    /// # Parameters
    ///
    /// - `n`: Number of `f32` elements (must be greater than zero).
    pub fn ones(n: usize) -> Self {
        Self::fill(n, 1.0)
    }

    /// Allocates an [`Array`] of length `n` filled with `value`.
    ///
    /// # Parameters
    ///
    /// - `n`: Number of `f32` elements (must be greater than zero).
    /// - `value`: Constant `f32` written to every element.
    pub fn fill(n: usize, value: f32) -> Self {
        Self::from_slice(&vec![value; n])
    }

    /// Creates `n` evenly spaced values spanning `[start, end]`.
    ///
    /// # Parameters
    ///
    /// - `start`: First sample value (index `0`).
    /// - `end`: Final sample value (index `n - 1` when `n > 1`).
    /// - `n`: Total sample count (must be greater than zero).
    pub fn linspace(start: f32, end: f32, n: usize) -> Self {
        assert!(n > 0, "Array::linspace requires n > 0");

        if n == 1 {
            return Self::from_slice(&[start]);
        }

        let step = (end - start) / (n - 1) as f32;
        let values: Vec<f32> = (0..n).map(|i| start + step * i as f32).collect();

        Self::from_slice(&values)
    }

    /// Creates the integer ramp `[0.0, 1.0, ..., (n - 1) as f32]`.
    ///
    /// # Parameters
    ///
    /// - `n`: Number of elements to generate (must be greater than zero).
    pub fn arange(n: usize) -> Self {
        let values: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Self::from_slice(&values)
    }

    /// Generates an [`Array`] of length `n` directly on the GPU from a pure Rust [`Expr`] closure.
    ///
    /// The closure receives `i` (`Expr::var("i_f")`, the element index cast to `f32`) and returns
    /// an algebraic [`Expr`] tree compiled to GLSL 3.10 ES, Apple Metal 3, or host CPU threads.
    ///
    /// # Parameters
    ///
    /// - `n`: Number of elements to generate (must be greater than zero).
    /// - `build`: Closure constructing the per-index [`Expr`] (for example `|i| (i * 0.1).sin()`).
    pub fn tabulate_gpu(n: usize, build: impl FnOnce(Expr) -> Expr) -> Self {
        Self::try_tabulate_gpu(n, build).expect("Array::tabulate_gpu failed")
    }

    /// Fallible version of [`Array::tabulate_gpu`].
    ///
    /// # Parameters
    ///
    /// - `n`: Number of elements to generate.
    /// - `build`: Closure mapping index variable `i` to an algebraic [`Expr`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `n == 0` or [`GpuError::ShaderCompile`] on driver error.
    pub fn try_tabulate_gpu(n: usize, build: impl FnOnce(Expr) -> Expr) -> Result<Self, GpuError> {
        if n == 0 {
            return Err(GpuError::InvalidGeometry("tabulate_gpu requires n > 0"));
        }

        let device = default_gpu();
        let expr = build(Expr::var("i_f"));

        if !device.is_gpu() {
            let indices: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let out = device.par_map(&indices, |&i_f| expr.eval(&[("i_f", i_f)]));
            return Self::try_from_slice(&out);
        }

        let spec = KernelSpec::tabulate_1d(expr);
        let kernel = device.compile(&spec)?;
        let out = device.zeros::<f32>(n)?;
        let grid = Grid::fit(n, DEFAULT_WORKGROUP_1D)?;

        device.run(&kernel, grid, &out, n as u32)?;

        Ok(Self { buffer: out })
    }

    /// Returns the number of elements in this array.
    pub const fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Returns `true` when this array contains zero elements.
    pub const fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// Borrows the underlying low-level device storage buffer [`Buf<f32>`].
    pub const fn as_buf(&self) -> &Buf<f32> {
        &self.buffer
    }

    /// Copies all elements into a host `Vec<f32>` for standard Rust iteration or inspection.
    pub fn to_vec(&self) -> Vec<f32> {
        self.buffer
            .read()
            .expect("failed to read Array from compute device")
    }

    /// Returns the maximum absolute elementwise difference `max |self[i] - other[i]|`.
    ///
    /// # Parameters
    ///
    /// - `other`: Reference array of identical length to compare against.
    ///
    /// # Panics
    ///
    /// Panics if `self.len() != other.len()`.
    pub fn max_diff(&self, other: &Array) -> f32 {
        assert_eq!(
            self.len(),
            other.len(),
            "Array::max_diff requires matching lengths"
        );

        let a = self.to_vec();
        let b = other.to_vec();

        a.iter()
            .zip(&b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    /// Adds scalar `c` to every element on the compute device.
    ///
    /// # Parameters
    ///
    /// - `c`: Constant scalar added to each lane.
    pub fn add(&self, c: f32) -> Self {
        self.apply_pipe(|pipe| pipe.add(c))
    }

    /// Subtracts scalar `c` from every element on the compute device.
    ///
    /// # Parameters
    ///
    /// - `c`: Constant scalar subtracted from each lane.
    pub fn sub(&self, c: f32) -> Self {
        self.apply_pipe(|pipe| pipe.sub(c))
    }

    /// Multiplies every element by `scale` on the compute device.
    ///
    /// # Parameters
    ///
    /// - `scale`: Constant multiplier applied to each lane.
    pub fn mul(&self, scale: f32) -> Self {
        self.apply_pipe(|pipe| pipe.mul(scale))
    }

    /// Divides every element by `divisor` on the compute device.
    ///
    /// # Parameters
    ///
    /// - `divisor`: Non-zero scalar divisor applied to each lane.
    pub fn div(&self, divisor: f32) -> Self {
        self.apply_pipe(|pipe| pipe.div(divisor))
    }

    /// Applies rectified linear activation `max(x, 0.0)` on the compute device.
    pub fn relu(&self) -> Self {
        self.apply_pipe(|pipe| pipe.relu())
    }

    /// Applies logistic sigmoid `1 / (1 + exp(-x))` on the compute device.
    pub fn sigmoid(&self) -> Self {
        self.apply_pipe(|pipe| pipe.sigmoid())
    }

    /// Applies trigonometric sine (`sin(x)` in radians) on the compute device.
    pub fn sin(&self) -> Self {
        self.apply_pipe(|pipe| pipe.sin())
    }

    /// Applies trigonometric cosine (`cos(x)` in radians) on the compute device.
    pub fn cos(&self) -> Self {
        self.apply_pipe(|pipe| pipe.cos())
    }

    /// Applies hyperbolic tangent `tanh(x)` on the compute device.
    pub fn tanh(&self) -> Self {
        self.apply_pipe(|pipe| pipe.tanh())
    }

    /// Applies elementwise natural exponential `exp(x)` on the compute device.
    pub fn exp(&self) -> Self {
        self.apply_pipe(|pipe| pipe.exp())
    }

    /// Squares every element (`x * x`) on the compute device.
    pub fn square(&self) -> Self {
        self.apply_pipe(|pipe| pipe.square())
    }

    /// Computes elementwise square root (`sqrt(max(x, 0.0))`) on the compute device.
    pub fn sqrt(&self) -> Self {
        self.apply_pipe(|pipe| pipe.sqrt())
    }

    /// Computes elementwise absolute value (`abs(x)`) on the compute device.
    pub fn abs(&self) -> Self {
        self.apply_pipe(|pipe| pipe.abs())
    }

    /// Clamps every element into `[lo, hi]` on the compute device.
    ///
    /// # Parameters
    ///
    /// - `lo`: Inclusive lower bound.
    /// - `hi`: Inclusive upper bound.
    pub fn clamp(&self, lo: f32, hi: f32) -> Self {
        self.apply_pipe(|pipe| pipe.clamp(lo, hi))
    }

    /// Applies a native Rust closure in parallel across host CPU cores and returns a new [`Array`].
    ///
    /// # Parameters
    ///
    /// - `transform`: Thread-safe Rust closure applied to each `f32` element on the host.
    pub fn map(&self, transform: impl Fn(f32) -> f32 + Sync) -> Self {
        let host = self.to_vec();
        let mapped = self.device().par_map(&host, |&x| transform(x));

        Self::from_slice(&mapped)
    }

    /// Zips two equal-length arrays and applies a native Rust closure across host CPU cores.
    ///
    /// # Parameters
    ///
    /// - `other`: Second array with length equal to `self.len()`.
    /// - `combine`: Thread-safe Rust closure combining paired elements `(x, y)`.
    pub fn zip(&self, other: &Array, combine: impl Fn(f32, f32) -> f32 + Sync) -> Self {
        assert_eq!(self.len(), other.len(), "Array::zip requires equal lengths");

        let a = self.to_vec();
        let b = other.to_vec();
        let out = self.device().par_zip(&a, &b, |&x, &y| combine(x, y));

        Self::from_slice(&out)
    }

    /// Computes the sum of all elements (`sum_i self[i]`).
    pub fn sum(&self) -> f32 {
        self.to_vec().into_iter().sum()
    }

    /// Computes the arithmetic mean of all elements (`self.sum() / self.len()`).
    pub fn mean(&self) -> f32 {
        self.sum() / self.len() as f32
    }

    /// Returns the minimum element in the array.
    pub fn min(&self) -> f32 {
        self.to_vec()
            .into_iter()
            .fold(f32::INFINITY, f32::min)
    }

    /// Returns the maximum element in the array.
    pub fn max(&self) -> f32 {
        self.to_vec()
            .into_iter()
            .fold(f32::NEG_INFINITY, f32::max)
    }

    /// Computes the Euclidean L2 norm `sqrt(sum(x_i^2))`.
    pub fn norm(&self) -> f32 {
        self.square().sum().sqrt()
    }

    /// Computes the inner (dot) product `sum(self[i] * other[i])`.
    ///
    /// # Parameters
    ///
    /// - `other`: Vector of identical length to form the dot product with.
    pub fn dot(&self, other: &Array) -> f32 {
        self.buffer
            .dot(&other.buffer)
            .expect("Array::dot requires equal lengths")
    }

    /// Computes numerically stable softmax `exp(x - max(x)) / sum(exp(x - max(x)))`.
    pub fn softmax(&self) -> Self {
        let peak = self.max();
        let weights = self.sub(peak).exp();
        let total = weights.sum();

        weights.div(total)
    }

    /// Normalizes the array to unit L2 length (`self / self.norm()`).
    pub fn normalize(&self) -> Self {
        let magnitude = self.norm();

        if magnitude == 0.0 {
            return self.clone();
        }

        self.div(magnitude)
    }

    fn device(&self) -> &Gpu {
        self.buffer.device()
    }

    fn apply_pipe(&self, build: impl FnOnce(crate::ops::Pipe<'_>) -> crate::ops::Pipe<'_>) -> Self {
        let buffer = build(self.buffer.pipe())
            .run()
            .expect("Array transform failed on compute device");

        Self { buffer }
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        Self::from_slice(&self.to_vec())
    }
}

impl<const N: usize> From<[f32; N]> for Array {
    fn from(values: [f32; N]) -> Self {
        Self::from_slice(&values)
    }
}

impl From<&[f32]> for Array {
    fn from(values: &[f32]) -> Self {
        Self::from_slice(values)
    }
}

impl From<Vec<f32>> for Array {
    fn from(values: Vec<f32>) -> Self {
        Self::from_slice(&values)
    }
}

impl fmt::Display for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values = self.to_vec();
        let preview = values.len().min(ARRAY_DISPLAY_LIMIT);

        write!(f, "[")?;

        for (i, val) in values.iter().take(preview).enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }

            write!(f, "{val:.4}")?;
        }

        if values.len() > preview {
            write!(f, ", ... ({} elems)", values.len())?;
        }

        write!(f, "]")
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Array(len={}, {})", self.len(), self)
    }
}

macro_rules! impl_array_binop {
    ($trait_name:ident, $method:ident, $op:tt) => {
        impl $trait_name<&Array> for &Array {
            type Output = Array;

            fn $method(self, rhs: &Array) -> Array {
                let buffer = (&self.buffer $op &rhs.buffer)
                    .expect("Array binary operation requires matching lengths");
                Array { buffer }
            }
        }

        impl $trait_name<Array> for Array {
            type Output = Array;

            fn $method(self, rhs: Array) -> Array {
                (&self $op &rhs)
            }
        }

        impl $trait_name<&Array> for Array {
            type Output = Array;

            fn $method(self, rhs: &Array) -> Array {
                (&self $op rhs)
            }
        }

        impl $trait_name<Array> for &Array {
            type Output = Array;

            fn $method(self, rhs: Array) -> Array {
                (self $op &rhs)
            }
        }
    };
}

impl_array_binop!(Add, add, +);
impl_array_binop!(Sub, sub, -);
impl_array_binop!(Mul, mul, *);
impl_array_binop!(Div, div, /);

macro_rules! impl_array_scalar_op {
    ($trait_name:ident, $method:ident) => {
        impl $trait_name<f32> for &Array {
            type Output = Array;

            fn $method(self, scalar: f32) -> Array {
                Array::$method(self, scalar)
            }
        }

        impl $trait_name<f32> for Array {
            type Output = Array;

            fn $method(self, scalar: f32) -> Array {
                Array::$method(&self, scalar)
            }
        }
    };
}

impl_array_scalar_op!(Add, add);
impl_array_scalar_op!(Sub, sub);
impl_array_scalar_op!(Mul, mul);
impl_array_scalar_op!(Div, div);
