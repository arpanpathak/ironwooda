//! Fused single-pass functional pipeline ([`Pipe`]) over GPU [`Buf<f32>`] storage.
//!
//! Each chained method wraps the pipeline's internal algebraic [`Expr`] tree rather than
//! launching an intermediate GPU pass. Calling [`Pipe::run`] lowers the complete expression
//! tree once through [`KernelSpec`] on GPUs or evaluates it directly with [`Expr::eval`]
//! on multi-core CPUs, eliminating intermediate DRAM round-trips.

use crate::core::Grid;
use crate::dsl::{Expr, KernelSpec};
use crate::error::GpuError;
use crate::runtime::{Buf, DEFAULT_WORKGROUP_1D};

/// Lazy, single-pass fused functional pipeline over a device [`Buf<f32>`].
///
/// Created via [`Buf::pipe`]. Internally accumulates a pure Rust algebraic [`Expr`] tree
/// rooted at `Expr::var("x")` so every stage fuses into one kernel dispatch on [`Pipe::run`].
pub struct Pipe<'buf> {
    source: &'buf Buf<f32>,
    expr: Expr,
}

impl<'buf> Pipe<'buf> {
    /// Starts a new identity pipeline over `source` (`expr = x`).
    pub(crate) fn new(source: &'buf Buf<f32>) -> Self {
        Self {
            source,
            expr: Expr::var("x"),
        }
    }

    /// Adds scalar `c` to every element (`x + c`).
    ///
    /// # Parameters
    ///
    /// - `c`: Scalar offset added to each lane.
    pub fn add(mut self, c: f32) -> Self {
        self.expr = self.expr + c;
        self
    }

    /// Subtracts scalar `c` from every element (`x - c`).
    ///
    /// # Parameters
    ///
    /// - `c`: Scalar offset subtracted from each lane.
    pub fn sub(mut self, c: f32) -> Self {
        self.expr = self.expr - c;
        self
    }

    /// Multiplies every element by `scale` (`x * scale`).
    ///
    /// # Parameters
    ///
    /// - `scale`: Scalar multiplier applied to each lane.
    pub fn mul(mut self, scale: f32) -> Self {
        self.expr = self.expr * scale;
        self
    }

    /// Divides every element by `divisor` (`x / divisor`).
    ///
    /// # Parameters
    ///
    /// - `divisor`: Non-zero scalar divisor applied to each lane.
    pub fn div(mut self, divisor: f32) -> Self {
        self.expr = self.expr / divisor;
        self
    }

    /// Applies rectified linear activation (`max(x, 0.0)`).
    pub fn relu(mut self) -> Self {
        self.expr = self.expr.relu();
        self
    }

    /// Applies logistic sigmoid (`1 / (1 + exp(-x))`).
    pub fn sigmoid(mut self) -> Self {
        self.expr = self.expr.sigmoid();
        self
    }

    /// Applies trigonometric sine (`sin(x)` in radians).
    pub fn sin(mut self) -> Self {
        self.expr = self.expr.sin();
        self
    }

    /// Applies trigonometric cosine (`cos(x)` in radians).
    pub fn cos(mut self) -> Self {
        self.expr = self.expr.cos();
        self
    }

    /// Applies hyperbolic tangent (`tanh(x)`).
    pub fn tanh(mut self) -> Self {
        self.expr = self.expr.tanh();
        self
    }

    /// Applies elementwise natural exponential (`exp(x)`).
    pub fn exp(mut self) -> Self {
        self.expr = self.expr.exp();
        self
    }

    /// Squares every element (`x * x`).
    pub fn square(mut self) -> Self {
        self.expr = self.expr.square();
        self
    }

    /// Computes elementwise square root (`sqrt(max(x, 0.0))`).
    pub fn sqrt(mut self) -> Self {
        self.expr = self.expr.sqrt();
        self
    }

    /// Computes elementwise absolute value (`abs(x)`).
    pub fn abs(mut self) -> Self {
        self.expr = self.expr.abs();
        self
    }

    /// Clamps every element into the closed interval `[lo, hi]`.
    ///
    /// # Parameters
    ///
    /// - `lo`: Inclusive lower bound.
    /// - `hi`: Inclusive upper bound.
    pub fn clamp(mut self, lo: f32, hi: f32) -> Self {
        self.expr = self.expr.clamp(lo, hi);
        self
    }

    /// Composes an arbitrary algebraic [`Expr`] transformation into this fused pipeline.
    ///
    /// # Parameters
    ///
    /// - `f`: Pure Rust closure mapping the current pipeline [`Expr`] to a new [`Expr`].
    pub fn map_expr(mut self, f: impl FnOnce(Expr) -> Expr) -> Self {
        self.expr = f(self.expr);
        self
    }

    /// Executes all chained stages in one fused pass and returns the output [`Buf<f32>`].
    ///
    /// Lowers the accumulated [`Expr`] tree through [`KernelSpec`] on GPU backends,
    /// or evaluates it in parallel across host CPU cores with [`Expr::eval`] when running
    /// on [`crate::BackendKind::Cpu`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if shader compilation, allocation, or dispatch fails.
    pub fn run(self) -> Result<Buf<f32>, GpuError> {
        let device = self.source.device();
        let n = self.source.len();

        if !device.is_gpu() {
            let host = self.source.read()?;
            let expr = &self.expr;
            let out = device.par_map(&host, |&val| expr.eval(&[("x", val)]));

            return device.buf(&out);
        }

        let spec = KernelSpec::map_1d(self.expr);
        let kernel = device.compile(&spec)?;
        let out = device.zeros::<f32>(n)?;
        let grid = Grid::fit(n, DEFAULT_WORKGROUP_1D)?;

        device.run(&kernel, grid, (self.source, &out), n as u32)?;

        Ok(out)
    }
}
