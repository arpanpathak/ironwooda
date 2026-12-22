//! Hardware-agnostic compute device [`Gpu`] and compiled [`Kernel`] handle.
//!
//! [`Gpu`] is a lightweight reference-counted handle (`Clone`) to an active Linux DRM/GLES,
//! macOS Metal 3, or multi-core CPU context, so [`Buf<T>`], [`Mat<T>`], [`crate::Array`],
//! [`crate::Matrix`], and [`Kernel`] values carry no lifetime parameters and can be returned
//! freely from functions.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::size_of;
use std::rc::Rc;

use crate::backend::{Backend, BackendKind, BufList, DeviceInfo, RawBuffer, RawKernel, cpu};
use crate::core::{Grid, Uniform, UniformArgs};
use crate::dsl::{Expr, KernelSpec};
use crate::error::GpuError;
use crate::ops::matmul_shaders::{
    MATMUL_F16_REG32_GLSL, MATMUL_F16_REG32_MSL, MATMUL_F32_NAIVE_GLSL, MATMUL_F32_NAIVE_MSL,
    MATMUL_F32_REG32_GLSL, MATMUL_F32_REG32_MSL, MATMUL_F32_TILED_GLSL, MATMUL_F32_TILED_MSL,
};
use crate::ops::{pack_f16x2, unpack_f16x2};
use crate::runtime::buffer::{Buf, BufArgs};
use crate::runtime::matrix::Mat;

/// Default 1D workgroup size (64 threads) used by built-in elementwise and [`crate::Pipe`] kernels.
///
/// 64 is a common multiple of 8-wide (Mali Bifrost), 16-wide (Mali Valhall), 32-wide (Metal/CUDA),
/// and 64-wide (AMD RDNA) SIMD execution widths.
pub const DEFAULT_WORKGROUP_1D: u32 = 64;

/// Shared-memory workgroup tile edge (8x8 = 64 threads) used by [`MatmulAlgo::SharedTiled8`] and
/// [`MatmulAlgo::RegTiled32`].
pub const MATMUL_WORKGROUP_EDGE: u32 = 8;

/// Row (`m`) alignment multiple required by [`MatmulAlgo::RegTiled32`] and [`Gpu::matmul_f16_packed`].
pub const REG32_TILE_M: usize = 32;

/// Inner (`k`) alignment multiple required by [`MatmulAlgo::RegTiled32`] and [`Gpu::matmul_f16_packed`].
pub const REG32_TILE_K: usize = 8;

/// Column (`n`) alignment multiple required by [`MatmulAlgo::RegTiled32`] and [`Gpu::matmul_f16_packed`].
pub const REG32_TILE_N: usize = 32;

/// Minimum row count `m` on Linux [`BackendKind::LinuxGles`] that activates watchdog row striping.
///
/// Linux `panfrost` enforces a 500 ms per-job hardware watchdog; large dispatches are split into
/// stripes of [`WATCHDOG_STRIPE_NAIVE_ROWS`] or [`WATCHDOG_STRIPE_TILED_ROWS`] rows.
pub const WATCHDOG_STRIPE_THRESHOLD_ROWS: usize = 1024;

/// Row stripe height used for [`MatmulAlgo::Naive`] dispatches above [`WATCHDOG_STRIPE_THRESHOLD_ROWS`].
pub const WATCHDOG_STRIPE_NAIVE_ROWS: usize = 128;

/// Row stripe height used for tiled matmul dispatches above [`WATCHDOG_STRIPE_THRESHOLD_ROWS`].
pub const WATCHDOG_STRIPE_TILED_ROWS: usize = 256;

#[derive(Clone, Copy)]
pub(crate) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Matrix multiplication algorithm tier selectable via [`Gpu::matmul_with`] or
/// [`crate::Matrix::matmul_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulAlgo {
    /// Selects [`Self::RegTiled32`] when `m %` [`REG32_TILE_M`] `== 0`, `k %` [`REG32_TILE_K`]
    /// `== 0`, and `n %` [`REG32_TILE_N`] `== 0`; otherwise falls back to [`Self::SharedTiled8`].
    Auto,
    /// Direct global-memory naive kernel (1 output per thread, `0.25` FLOPs/byte).
    Naive,
    /// General `8x8` shared-memory tiled kernel supporting arbitrary `(m, k, n)` (`2.0` FLOPs/byte).
    SharedTiled8,
    /// High-throughput `32x32` workgroup (`4x4` per thread, `vec4`) register-tiled kernel (`8.0` FLOPs/byte).
    RegTiled32,
}

#[derive(Default)]
struct BuiltinKernelCache {
    add_f32: Option<RawKernel>,
    sub_f32: Option<RawKernel>,
    mul_f32: Option<RawKernel>,
    div_f32: Option<RawKernel>,
    saxpy_f32: Option<RawKernel>,
    matmul_naive: Option<RawKernel>,
    matmul_tiled: Option<RawKernel>,
    matmul_reg32: Option<RawKernel>,
    matmul_f16_reg32: Option<RawKernel>,
}

struct GpuInner {
    backend: Backend,
    cache: RefCell<BuiltinKernelCache>,
}

impl Drop for GpuInner {
    fn drop(&mut self) {
        let cache = self.cache.get_mut();

        for slot in [
            &mut cache.add_f32,
            &mut cache.sub_f32,
            &mut cache.mul_f32,
            &mut cache.div_f32,
            &mut cache.saxpy_f32,
            &mut cache.matmul_naive,
            &mut cache.matmul_tiled,
            &mut cache.matmul_reg32,
            &mut cache.matmul_f16_reg32,
        ] {
            if let Some(mut raw_kernel) = slot.take() {
                self.backend.drop_kernel(&mut raw_kernel);
            }
        }
    }
}

/// Portable compute device handle targeting Linux DRM/GLES GPUs, macOS Metal 3 GPUs,
/// or multi-core host CPUs.
///
/// For everyday numerical computing without managing device handles manually, see
/// [`crate::Array`], [`crate::Matrix`], and [`crate::MatrixF16`].
#[derive(Clone)]
pub struct Gpu {
    inner: Rc<GpuInner>,
}

impl Gpu {
    /// Opens the fastest available hardware GPU, falling back cleanly to [`Gpu::cpu`].
    pub fn auto() -> Result<Self, GpuError> {
        Ok(Self::from_backend(Backend::auto()))
    }

    /// Opens a hardware GPU explicitly, returning an error if none is accessible.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if no hardware GPU driver can be initialized.
    pub fn open() -> Result<Self, GpuError> {
        Ok(Self::from_backend(Backend::open_gpu()?))
    }

    /// Opens an explicit Linux DRM render node path (for example, `"/dev/dri/renderD128"`).
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::UnsupportedPlatform`] on non-Linux hosts or [`GpuError::Io`] /
    /// [`GpuError::Runtime`] on initialization failure.
    pub fn open_drm(node_path: &str) -> Result<Self, GpuError> {
        Ok(Self::from_backend(Backend::open_drm_path(node_path)?))
    }

    /// Creates an explicit multi-core CPU compute device ([`BackendKind::Cpu`]).
    pub fn cpu() -> Self {
        Self::from_backend(Backend::cpu())
    }

    fn from_backend(backend: Backend) -> Self {
        Self {
            inner: Rc::new(GpuInner {
                backend,
                cache: RefCell::new(BuiltinKernelCache::default()),
            }),
        }
    }

    /// Returns hardware metadata ([`DeviceInfo`]) for the active backend.
    pub fn info(&self) -> &DeviceInfo {
        self.inner.backend.info()
    }

    /// Returns `true` when backed by a hardware GPU ([`BackendKind::LinuxGles`] or
    /// [`BackendKind::MacosMetal`]).
    pub fn is_gpu(&self) -> bool {
        self.inner.backend.is_gpu()
    }

    /// Returns the active [`BackendKind`].
    pub fn kind(&self) -> BackendKind {
        self.inner.backend.info().backend
    }

    /// Uploads a native Rust slice into a typed device buffer [`Buf<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `slice` is empty.
    pub fn buf<T: Copy>(&self, slice: &[T]) -> Result<Buf<T>, GpuError> {
        if slice.is_empty() {
            return Err(GpuError::InvalidGeometry("buffer slice must be non-empty"));
        }

        let byte_len = slice.len() * size_of::<T>();

        // SAFETY: `T: Copy`; viewing an initialized slice as bytes for copy upload is sound.
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
        let raw = self.inner.backend.alloc_bytes(bytes)?;

        Ok(Buf {
            device: self.clone(),
            raw,
            element_count: slice.len(),
            _marker: PhantomData,
        })
    }

    /// Allocates a zero-initialized device buffer containing `len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `len == 0`.
    pub fn zeros<T: Copy>(&self, len: usize) -> Result<Buf<T>, GpuError> {
        if len == 0 {
            return Err(GpuError::InvalidGeometry("buffer length must be non-zero"));
        }

        let raw = self.inner.backend.alloc_zeroed(len * size_of::<T>())?;

        Ok(Buf {
            device: self.clone(),
            raw,
            element_count: len,
            _marker: PhantomData,
        })
    }

    /// Uploads a row-major 2D matrix (`rows x cols`) into a typed device matrix [`Mat<T>`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if dimensions are zero or `data.len() != rows * cols`.
    pub fn mat<T: Copy>(&self, rows: usize, cols: usize, data: &[T]) -> Result<Mat<T>, GpuError> {
        if rows == 0 || cols == 0 || data.len() != rows.saturating_mul(cols) {
            return Err(GpuError::InvalidGeometry(
                "matrix dimensions must be non-zero and match data.len() == rows * cols",
            ));
        }

        Ok(Mat {
            buffer: self.buf(data)?,
            rows,
            cols,
        })
    }

    /// Allocates a zero-initialized `rows x cols` matrix on the device.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `rows == 0` or `cols == 0`.
    pub fn mat_zeros<T: Copy>(&self, rows: usize, cols: usize) -> Result<Mat<T>, GpuError> {
        if rows == 0 || cols == 0 {
            return Err(GpuError::InvalidGeometry("matrix dimensions must be non-zero"));
        }

        Ok(Mat {
            buffer: self.zeros(rows.saturating_mul(cols))?,
            rows,
            cols,
        })
    }

    /// Compiles a portable algebraic [`KernelSpec`] for this compute device.
    ///
    /// # Parameters
    ///
    /// - `spec`: Structured [`KernelSpec`] built from [`Expr`] and [`crate::dsl::KernelBody`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::ShaderCompile`] on compilation failure or
    /// [`GpuError::UnsupportedPlatform`] on the CPU fallback backend.
    pub fn compile(&self, spec: &KernelSpec) -> Result<Kernel, GpuError> {
        self.compile_raw(&spec.to_glsl(), &spec.to_msl(), spec.workgroup_size)
    }

    /// Compiles explicit GLSL 3.10 ES (Linux) and MSL (macOS) compute shader sources.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::ShaderCompile`] if compilation or linking fails.
    pub fn compile_raw(
        &self,
        glsl: &str,
        msl: &str,
        workgroup_size: (u32, u32, u32),
    ) -> Result<Kernel, GpuError> {
        let raw = self.inner.backend.compile_raw(glsl, msl, workgroup_size)?;

        Ok(Kernel {
            device: self.clone(),
            raw,
        })
    }

    /// Dispatches a compiled [`Kernel`] synchronously with heterogeneous buffers and uniforms.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if backend dispatch fails.
    pub fn run<'a>(
        &self,
        kernel: &Kernel,
        grid: Grid,
        buffers: impl BufArgs<'a>,
        uniforms: impl UniformArgs,
    ) -> Result<(), GpuError> {
        self.dispatch_internal(kernel, grid, buffers, uniforms, true)
    }

    /// Enqueues a compiled [`Kernel`] without blocking; call [`Gpu::sync`] before reading results.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if backend dispatch fails.
    pub fn enqueue<'a>(
        &self,
        kernel: &Kernel,
        grid: Grid,
        buffers: impl BufArgs<'a>,
        uniforms: impl UniformArgs,
    ) -> Result<(), GpuError> {
        self.dispatch_internal(kernel, grid, buffers, uniforms, false)
    }

    /// Blocks until all previously enqueued GPU compute jobs finish executing.
    pub fn sync(&self) {
        self.inner.backend.sync();
    }

    /// Computes `out[i] = alpha * x[i] + y[i]` on the active device.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `x.len() != y.len()`.
    pub fn saxpy(&self, alpha: f32, x: &Buf<f32>, y: &Buf<f32>) -> Result<Buf<f32>, GpuError> {
        if x.len() != y.len() {
            return Err(GpuError::InvalidGeometry("saxpy requires equal buffer lengths"));
        }

        if !self.is_gpu() {
            let x_host = x.read()?;
            let y_host = y.read()?;
            let out = cpu::parallel_zip(&x_host, &y_host, self.cpu_worker_count(), |&a, &b| {
                alpha * a + b
            });

            return self.buf(&out);
        }

        self.ensure_saxpy_kernel()?;

        let out = self.zeros::<f32>(x.len())?;
        let cache = self.inner.cache.borrow();
        let raw_kernel = cache
            .saxpy_f32
            .as_ref()
            .ok_or_else(|| GpuError::Runtime("missing cached saxpy kernel".into()))?;

        let grid = Grid::fit(x.len(), DEFAULT_WORKGROUP_1D)?;
        let uniforms = [Uniform::U32(x.len() as u32), Uniform::F32(alpha)];

        self.inner
            .backend
            .dispatch(raw_kernel, grid, &[&x.raw, &y.raw, &out.raw], &uniforms, true)?;

        Ok(out)
    }

    /// Applies `transform` across `src` in parallel on host CPU cores.
    pub fn par_map<In: Sync, Out: Send>(
        &self,
        src: &[In],
        transform: impl Fn(&In) -> Out + Sync,
    ) -> Vec<Out> {
        cpu::parallel_map(src, self.cpu_worker_count(), transform)
    }

    /// Zips `a` and `b` and applies `combine` in parallel on host CPU cores.
    pub fn par_zip<A: Sync, B: Sync, Out: Send>(
        &self,
        a: &[A],
        b: &[B],
        combine: impl Fn(&A, &B) -> Out + Sync,
    ) -> Vec<Out> {
        cpu::parallel_zip(a, b, self.cpu_worker_count(), combine)
    }

    /// Computes matrix product `C = A * B` (`m x k` times `k x n`) using an explicit [`MatmulAlgo`].
    ///
    /// Automatically stripes row counts above [`WATCHDOG_STRIPE_THRESHOLD_ROWS`] on Linux GLES
    /// backends to stay below the `panfrost` 500 ms hardware watchdog.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `a.cols != b.rows` or if [`MatmulAlgo::RegTiled32`]
    /// alignment constraints ([`REG32_TILE_M`], [`REG32_TILE_K`], [`REG32_TILE_N`]) are not met.
    pub fn matmul_with(
        &self,
        a: &Mat<f32>,
        b: &Mat<f32>,
        algo: MatmulAlgo,
    ) -> Result<Mat<f32>, GpuError> {
        validate_matmul_shapes(a.rows, a.cols, b.rows, b.cols, algo)?;

        if !self.is_gpu() {
            return self.matmul_on_cpu(a, b);
        }

        let c = self.mat_zeros::<f32>(a.rows, b.cols)?;
        let tier = resolve_matmul_tier(a.rows, a.cols, b.cols, algo);
        let stripe_rows = self.watchdog_stripe_rows(a.rows, tier);

        self.ensure_matmul_kernel(tier)?;
        self.dispatch_striped_matmul(a, b, &c, tier, stripe_rows)?;

        Ok(c)
    }

    /// Runs packed IEEE 754 half-precision (`f16x2` / `half4`) register-tiled GEMM on
    /// pre-packed [`Buf<u32>`] matrices of shapes `A (m x k)`, `B (k x n)`, `C (m x n)`.
    ///
    /// Prefer [`crate::MatrixF16::matmul`] for ergonomic half-precision matrix multiplication.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `(m, k, n)` are not multiples of
    /// `(`[`REG32_TILE_M`]`, `[`REG32_TILE_K`]`, `[`REG32_TILE_N`]`)` or buffer lengths do not
    /// match `(rows * cols) / 2`.
    pub fn matmul_f16_packed(
        &self,
        a: &Buf<u32>,
        b: &Buf<u32>,
        c: &Buf<u32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        validate_f16_packed_args(a.len(), b.len(), c.len(), m, k, n)?;

        if !self.is_gpu() {
            return self.matmul_f16_on_cpu(a, b, c, m, k, n);
        }

        self.ensure_matmul_f16_kernel()?;

        let stripe_rows = self.watchdog_stripe_rows(m, MatmulAlgo::RegTiled32);
        let cache = self.inner.cache.borrow();
        let raw_kernel = cache
            .matmul_f16_reg32
            .as_ref()
            .ok_or_else(|| GpuError::Runtime("missing cached matmul_f16_reg32 kernel".into()))?;

        dispatch_reg32_stripes(
            &self.inner.backend,
            raw_kernel,
            &[&a.raw, &b.raw, &c.raw],
            m,
            k,
            n,
            stripe_rows,
        )
    }

    pub(crate) fn read_raw(&self, raw: &RawBuffer, byte_len: usize) -> Result<Vec<u8>, GpuError> {
        self.inner.backend.read_bytes(raw, byte_len)
    }

    pub(crate) fn drop_raw_buffer(&self, raw: &mut RawBuffer) {
        self.inner.backend.drop_buffer(raw);
    }

    pub(crate) fn run_binary_op(
        &self,
        op: BinaryOp,
        a: &Buf<f32>,
        b: &Buf<f32>,
    ) -> Result<Buf<f32>, GpuError> {
        if a.len() != b.len() {
            return Err(GpuError::InvalidGeometry(
                "elementwise operations require equal buffer lengths",
            ));
        }

        if !self.is_gpu() {
            return self.run_binary_op_cpu(op, a, b);
        }

        self.ensure_binary_kernel(op)?;

        let out = self.zeros::<f32>(a.len())?;
        let cache = self.inner.cache.borrow();
        let raw_kernel = match op {
            BinaryOp::Add => cache.add_f32.as_ref(),
            BinaryOp::Sub => cache.sub_f32.as_ref(),
            BinaryOp::Mul => cache.mul_f32.as_ref(),
            BinaryOp::Div => cache.div_f32.as_ref(),
        }
        .ok_or_else(|| GpuError::Runtime("missing cached binary kernel".into()))?;

        let grid = Grid::fit(a.len(), DEFAULT_WORKGROUP_1D)?;
        let uniforms = [Uniform::U32(a.len() as u32)];

        self.inner
            .backend
            .dispatch(raw_kernel, grid, &[&a.raw, &b.raw, &out.raw], &uniforms, true)?;

        Ok(out)
    }

    fn dispatch_internal<'a>(
        &self,
        kernel: &Kernel,
        grid: Grid,
        buffers: impl BufArgs<'a>,
        uniforms: impl UniformArgs,
        sync_after: bool,
    ) -> Result<(), GpuError> {
        let mut buf_list = BufList::with_capacity(6);
        buffers.collect_bufs(&mut buf_list);

        let mut uniform_list = Vec::with_capacity(6);
        uniforms.collect_uniforms(&mut uniform_list);

        self.inner.backend.dispatch(
            &kernel.raw,
            grid,
            &buf_list.handles,
            &uniform_list,
            sync_after,
        )
    }

    fn cpu_worker_count(&self) -> usize {
        match &self.inner.backend {
            Backend::Cpu(cpu_backend) => cpu_backend.worker_count(),
            _ => std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        }
    }

    fn watchdog_stripe_rows(&self, m: usize, algo: MatmulAlgo) -> usize {
        if self.kind() != BackendKind::LinuxGles || m < WATCHDOG_STRIPE_THRESHOLD_ROWS {
            return m;
        }

        if algo == MatmulAlgo::Naive {
            WATCHDOG_STRIPE_NAIVE_ROWS
        } else {
            WATCHDOG_STRIPE_TILED_ROWS
        }
    }

    fn matmul_on_cpu(&self, a: &Mat<f32>, b: &Mat<f32>) -> Result<Mat<f32>, GpuError> {
        let a_host = a.read()?;
        let b_host = b.read()?;
        let c_host = cpu::matmul_parallel(
            &a_host,
            &b_host,
            a.rows,
            a.cols,
            b.cols,
            self.cpu_worker_count(),
        );

        self.mat(a.rows, b.cols, &c_host)
    }

    fn matmul_f16_on_cpu(
        &self,
        a: &Buf<u32>,
        b: &Buf<u32>,
        c: &Buf<u32>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let a_f32 = unpack_f16x2(&a.read()?);
        let b_f32 = unpack_f16x2(&b.read()?);
        let c_f32 = cpu::matmul_parallel(&a_f32, &b_f32, m, k, n, self.cpu_worker_count());
        let packed = pack_f16x2(&c_f32);

        if let RawBuffer::Cpu(storage) = &c.raw {
            let byte_len = packed.len() * size_of::<u32>();

            // SAFETY: `packed` is a valid initialized `Vec<u32>` of `byte_len` bytes.
            let bytes =
                unsafe { std::slice::from_raw_parts(packed.as_ptr() as *const u8, byte_len) };
            storage.borrow_mut().copy_from_slice(bytes);
        }

        Ok(())
    }

    fn dispatch_striped_matmul(
        &self,
        a: &Mat<f32>,
        b: &Mat<f32>,
        c: &Mat<f32>,
        algo: MatmulAlgo,
        stripe_rows: usize,
    ) -> Result<(), GpuError> {
        let cache = self.inner.cache.borrow();
        let raw_kernel = match algo {
            MatmulAlgo::Naive => cache.matmul_naive.as_ref(),
            MatmulAlgo::SharedTiled8 => cache.matmul_tiled.as_ref(),
            MatmulAlgo::RegTiled32 | MatmulAlgo::Auto => cache.matmul_reg32.as_ref(),
        }
        .ok_or_else(|| GpuError::Runtime("missing cached matmul kernel".into()))?;

        let handles = [&a.buffer.raw, &b.buffer.raw, &c.buffer.raw];
        let (m, k, n) = (a.rows, a.cols, b.cols);

        if algo == MatmulAlgo::RegTiled32 {
            return dispatch_reg32_stripes(
                &self.inner.backend,
                raw_kernel,
                &handles,
                m,
                k,
                n,
                stripe_rows,
            );
        }

        let mut row_offset = 0usize;

        while row_offset < m {
            let rows = stripe_rows.min(m - row_offset);
            let grid = Grid::grid_2d(n, rows, MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE)?;
            let uniforms = [
                Uniform::U32(m as u32),
                Uniform::U32(k as u32),
                Uniform::U32(n as u32),
                Uniform::U32(row_offset as u32),
            ];

            self.inner
                .backend
                .dispatch(raw_kernel, grid, &handles, &uniforms, true)?;

            row_offset += rows;
        }

        Ok(())
    }

    fn run_binary_op_cpu(
        &self,
        op: BinaryOp,
        a: &Buf<f32>,
        b: &Buf<f32>,
    ) -> Result<Buf<f32>, GpuError> {
        let a_host = a.read()?;
        let b_host = b.read()?;
        let workers = self.cpu_worker_count();

        let out = match op {
            BinaryOp::Add => cpu::parallel_zip(&a_host, &b_host, workers, |&x, &y| x + y),
            BinaryOp::Sub => cpu::parallel_zip(&a_host, &b_host, workers, |&x, &y| x - y),
            BinaryOp::Mul => cpu::parallel_zip(&a_host, &b_host, workers, |&x, &y| x * y),
            BinaryOp::Div => cpu::parallel_zip(&a_host, &b_host, workers, |&x, &y| x / y),
        };

        self.buf(&out)
    }

    fn ensure_binary_kernel(&self, op: BinaryOp) -> Result<(), GpuError> {
        let mut cache = self.inner.cache.borrow_mut();
        let slot = match op {
            BinaryOp::Add => &mut cache.add_f32,
            BinaryOp::Sub => &mut cache.sub_f32,
            BinaryOp::Mul => &mut cache.mul_f32,
            BinaryOp::Div => &mut cache.div_f32,
        };

        if slot.is_some() {
            return Ok(());
        }

        let (a, b) = (Expr::var("a"), Expr::var("b"));
        let expr = match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
        };

        let spec = KernelSpec::zip_1d(expr);

        *slot = Some(self.inner.backend.compile_raw(
            &spec.to_glsl(),
            &spec.to_msl(),
            spec.workgroup_size,
        )?);

        Ok(())
    }

    fn ensure_saxpy_kernel(&self) -> Result<(), GpuError> {
        let mut cache = self.inner.cache.borrow_mut();

        if cache.saxpy_f32.is_some() {
            return Ok(());
        }

        let expr = Expr::var("alpha") * Expr::var("a") + Expr::var("b");
        let spec = KernelSpec::zip_1d(expr).uniform::<f32>("alpha");

        cache.saxpy_f32 = Some(self.inner.backend.compile_raw(
            &spec.to_glsl(),
            &spec.to_msl(),
            spec.workgroup_size,
        )?);

        Ok(())
    }

    fn ensure_matmul_kernel(&self, algo: MatmulAlgo) -> Result<(), GpuError> {
        let mut cache = self.inner.cache.borrow_mut();

        let (slot, glsl, msl) = match algo {
            MatmulAlgo::Naive => (
                &mut cache.matmul_naive,
                MATMUL_F32_NAIVE_GLSL,
                MATMUL_F32_NAIVE_MSL,
            ),
            MatmulAlgo::SharedTiled8 => (
                &mut cache.matmul_tiled,
                MATMUL_F32_TILED_GLSL,
                MATMUL_F32_TILED_MSL,
            ),
            MatmulAlgo::RegTiled32 | MatmulAlgo::Auto => (
                &mut cache.matmul_reg32,
                MATMUL_F32_REG32_GLSL,
                MATMUL_F32_REG32_MSL,
            ),
        };

        if slot.is_none() {
            *slot = Some(self.inner.backend.compile_raw(
                glsl,
                msl,
                (MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE, 1),
            )?);
        }

        Ok(())
    }

    fn ensure_matmul_f16_kernel(&self) -> Result<(), GpuError> {
        let mut cache = self.inner.cache.borrow_mut();

        if cache.matmul_f16_reg32.is_none() {
            cache.matmul_f16_reg32 = Some(self.inner.backend.compile_raw(
                MATMUL_F16_REG32_GLSL,
                MATMUL_F16_REG32_MSL,
                (MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE, 1),
            )?);
        }

        Ok(())
    }
}

/// Compiled GPU compute kernel bound to a [`Gpu`] device.
pub struct Kernel {
    device: Gpu,
    raw: RawKernel,
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.device.inner.backend.drop_kernel(&mut self.raw);
    }
}

fn validate_matmul_shapes(
    m: usize,
    a_cols: usize,
    b_rows: usize,
    n: usize,
    algo: MatmulAlgo,
) -> Result<(), GpuError> {
    if a_cols != b_rows {
        return Err(GpuError::InvalidGeometry("matmul requires a.cols == b.rows"));
    }

    let k = a_cols;

    if algo == MatmulAlgo::RegTiled32
        && (m % REG32_TILE_M != 0 || k % REG32_TILE_K != 0 || n % REG32_TILE_N != 0)
    {
        return Err(GpuError::InvalidGeometry(
            "RegTiled32 requires m % 32 == 0, k % 8 == 0, n % 32 == 0",
        ));
    }

    Ok(())
}

const fn resolve_matmul_tier(m: usize, k: usize, n: usize, requested: MatmulAlgo) -> MatmulAlgo {
    match requested {
        MatmulAlgo::Auto => {
            if m % REG32_TILE_M == 0 && k % REG32_TILE_K == 0 && n % REG32_TILE_N == 0 {
                MatmulAlgo::RegTiled32
            } else {
                MatmulAlgo::SharedTiled8
            }
        }
        explicit => explicit,
    }
}

fn validate_f16_packed_args(
    a_words: usize,
    b_words: usize,
    c_words: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), GpuError> {
    if m == 0
        || k == 0
        || n == 0
        || m % REG32_TILE_M != 0
        || k % REG32_TILE_K != 0
        || n % REG32_TILE_N != 0
    {
        return Err(GpuError::InvalidGeometry(
            "matmul_f16_packed requires m % 32 == 0, k % 8 == 0, n % 32 == 0",
        ));
    }

    if a_words != (m * k) / 2 || b_words != (k * n) / 2 || c_words != (m * n) / 2 {
        return Err(GpuError::InvalidGeometry(
            "packed f16x2 buffer lengths do not match m, k, n",
        ));
    }

    Ok(())
}

fn dispatch_reg32_stripes(
    backend: &Backend,
    raw_kernel: &RawKernel,
    handles: &[&RawBuffer],
    m: usize,
    k: usize,
    n: usize,
    stripe_rows: usize,
) -> Result<(), GpuError> {
    let mut row_offset = 0usize;

    while row_offset < m {
        let rows = stripe_rows.min(m - row_offset);
        let grid = Grid::new(
            ((n / REG32_TILE_N) as u32, (rows / REG32_TILE_M) as u32),
            (MATMUL_WORKGROUP_EDGE, MATMUL_WORKGROUP_EDGE),
        )?;

        let uniforms = [
            Uniform::U32(m as u32),
            Uniform::U32(k as u32),
            Uniform::U32(n as u32),
            Uniform::U32(row_offset as u32),
        ];

        backend.dispatch(raw_kernel, grid, handles, &uniforms, true)?;
        row_offset += rows;
    }

    Ok(())
}
