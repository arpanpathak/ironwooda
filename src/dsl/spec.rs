//! Typed intermediate representation ([`KernelSpec`], [`KernelBody`]) for portable GPU kernels.
//!
//! Every kernel captures its workgroup geometry, storage buffer bindings, scalar uniforms,
//! thread coordinate mapping, and a closed algebraic [`KernelBody`] describing the computation.
//! Lower a [`KernelSpec`] into target shader source with [`KernelSpec::to_shader`].

use crate::runtime::device::{DEFAULT_WORKGROUP_1D, MATMUL_WORKGROUP_EDGE};

use super::expr::{Expr, ShaderLang};

/// Portable scalar element type supported in GPU storage buffers and uniform parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scalar {
    /// 32-bit IEEE 754 single-precision float (`f32`).
    F32,
    /// 32-bit unsigned integer (`u32`).
    U32,
    /// 32-bit signed integer (`i32`).
    I32,
}

impl Scalar {
    /// Returns the shader scalar keyword for `lang` (`"float"`, `"uint"`, or `"int"`).
    ///
    /// # Parameters
    ///
    /// - `lang`: Target [`ShaderLang`] dialect.
    pub const fn type_name(self, lang: ShaderLang) -> &'static str {
        match (lang, self) {
            (ShaderLang::GlslEs31 | ShaderLang::Metal3, Self::F32) => "float",
            (ShaderLang::GlslEs31 | ShaderLang::Metal3, Self::U32) => "uint",
            (ShaderLang::GlslEs31 | ShaderLang::Metal3, Self::I32) => "int",
        }
    }

    /// Returns the GLSL 3.10 ES type keyword for this scalar.
    pub const fn glsl_type(self) -> &'static str {
        self.type_name(ShaderLang::GlslEs31)
    }

    /// Returns the Metal Shading Language (MSL) type keyword for this scalar.
    pub const fn msl_type(self) -> &'static str {
        self.type_name(ShaderLang::Metal3)
    }
}

/// Maps native Rust scalar primitives (`f32`, `u32`, `i32`) to their portable [`Scalar`] tag.
pub trait GpuScalar: Copy + 'static {
    /// Portable [`Scalar`] descriptor corresponding to this Rust primitive type.
    const SCALAR: Scalar;
}

impl GpuScalar for f32 {
    const SCALAR: Scalar = Scalar::F32;
}

impl GpuScalar for u32 {
    const SCALAR: Scalar = Scalar::U32;
}

impl GpuScalar for i32 {
    const SCALAR: Scalar = Scalar::I32;
}

/// Memory access qualifier for a GPU storage buffer binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Read-only input buffer (`in`).
    Read,
    /// Write-only output buffer (`out`).
    Write,
    /// Read-write storage buffer (`inout`).
    ReadWrite,
}

/// Storage buffer parameter declaration inside a [`KernelSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferParam {
    /// Variable identifier exposed inside the generated shader body.
    pub name: String,
    /// Element [`Scalar`] type stored in the buffer.
    pub scalar: Scalar,
    /// Read/write [`Access`] direction enforced by the shader qualifier.
    pub access: Access,
}

/// Scalar uniform parameter declaration inside a [`KernelSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformParam {
    /// Variable identifier exposed inside the generated shader body.
    pub name: String,
    /// Scalar type passed from host memory at dispatch time.
    pub scalar: Scalar,
}

/// Automatic global thread coordinate aliases injected at kernel entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinateMode {
    /// No automatic coordinate bindings injected.
    None,
    /// Binds a 1D global thread index variable (`uint <name>`).
    OneD(String),
    /// Binds 2D global thread coordinate variables (`uint <col>`, `uint <row>`).
    TwoD(String, String),
}

/// Closed algebraic sum type describing the structured computation of a [`KernelSpec`].
///
/// Every variant guarantees bounds checks (`index < len` or `row < m && col < n`) and valid
/// shader lowering across both [`ShaderLang::GlslEs31`] and [`ShaderLang::Metal3`].
#[derive(Debug, Clone, PartialEq)]
pub enum KernelBody {
    /// Reads `var = src[idx]` for `idx < len`, evaluates `expr`, and stores into `dst[idx]`.
    Map1D {
        /// Name of the read-only `f32` source buffer binding.
        src: &'static str,
        /// Name of the write-only `f32` destination buffer binding.
        dst: &'static str,
        /// Name of the `u32` element count uniform.
        len: &'static str,
        /// Name of the `f32` input variable bound inside `expr`.
        var: &'static str,
        /// Algebraic [`Expr`] evaluated per element.
        expr: Expr,
    },
    /// Reads `a = lhs[idx]` and `b = rhs[idx]` for `idx < len`, evaluates `expr`, and writes `dst[idx]`.
    Zip1D {
        /// Name of the first read-only `f32` source buffer binding.
        lhs: &'static str,
        /// Name of the second read-only `f32` source buffer binding.
        rhs: &'static str,
        /// Name of the write-only `f32` destination buffer binding.
        dst: &'static str,
        /// Name of the `u32` element count uniform.
        len: &'static str,
        /// Variable names `(a_var, b_var)` bound inside `expr`.
        vars: (&'static str, &'static str),
        /// Algebraic [`Expr`] evaluated per element pair.
        expr: Expr,
    },
    /// Evaluates `expr` over `float(idx)` for `idx < len` and stores into `dst[idx]`.
    Tabulate1D {
        /// Name of the write-only `f32` destination buffer binding.
        dst: &'static str,
        /// Name of the `u32` element count uniform.
        len: &'static str,
        /// Name of the `f32` index variable bound inside `expr`.
        var: &'static str,
        /// Algebraic [`Expr`] evaluated per index.
        expr: Expr,
    },
    /// Evaluates `expr` over `(float(row), float(col))` for `row < m && col < n` into `dst`.
    Tabulate2D {
        /// Name of the write-only `f32` row-major destination buffer binding.
        dst: &'static str,
        /// Name of the `u32` row count uniform (`m`).
        m: &'static str,
        /// Name of the `u32` column count uniform (`n`).
        n: &'static str,
        /// Variable names `(row_var, col_var)` bound as `f32` inside `expr`.
        vars: (&'static str, &'static str),
        /// Algebraic [`Expr`] evaluated per `(row, col)` cell.
        expr: Expr,
    },
    /// Custom thread-indexed kernel body declared via [`crate::kernel!`].
    Custom(String),
}

/// Complete portable compute kernel specification lowered to GLSL 3.10 ES or Apple Metal 3.
#[derive(Debug, Clone)]
pub struct KernelSpec {
    /// Workgroup thread extents `(x, y, z)`.
    pub workgroup_size: (u32, u32, u32),
    /// Ordered storage buffer parameters mapped to binding slots `0..N`.
    pub buffer_params: Vec<BufferParam>,
    /// Ordered scalar uniform parameters mapped to uniform slots `0..M`.
    pub uniform_params: Vec<UniformParam>,
    /// Optional automatic global thread coordinate bindings.
    pub coordinate_mode: CoordinateMode,
    /// Closed algebraic [`KernelBody`] AST executed per GPU thread.
    pub body: KernelBody,
}

impl KernelSpec {
    /// Builds a complete 1D unary map kernel (`dst[idx] = expr(src[idx])`) from an [`Expr`].
    ///
    /// Configures [`DEFAULT_WORKGROUP_1D`] threads per workgroup, bindings `(src_buf, dst_buf)`,
    /// uniform `n: u32`, and automatic bounds checking.
    ///
    /// # Parameters
    ///
    /// - `expr`: Algebraic [`Expr`] referencing `Expr::var("x")` as the input element.
    pub(crate) fn map_1d(expr: Expr) -> Self {
        Self::new(DEFAULT_WORKGROUP_1D, 1, 1, KernelBody::Map1D {
            src: "src_buf",
            dst: "dst_buf",
            len: "n",
            var: "x",
            expr,
        })
        .read::<f32>("src_buf")
        .write::<f32>("dst_buf")
        .uniform::<u32>("n")
        .id_1d("idx")
    }

    /// Builds a complete 1D binary zip kernel (`dst[idx] = expr(a[idx], b[idx])`) from an [`Expr`].
    ///
    /// Configures [`DEFAULT_WORKGROUP_1D`] threads per workgroup, bindings `(a_buf, b_buf, dst_buf)`,
    /// uniform `n: u32`, and automatic bounds checking.
    ///
    /// # Parameters
    ///
    /// - `expr`: Algebraic [`Expr`] referencing `Expr::var("a")` and `Expr::var("b")`.
    pub(crate) fn zip_1d(expr: Expr) -> Self {
        Self::new(DEFAULT_WORKGROUP_1D, 1, 1, KernelBody::Zip1D {
            lhs: "a_buf",
            rhs: "b_buf",
            dst: "dst_buf",
            len: "n",
            vars: ("a", "b"),
            expr,
        })
        .read::<f32>("a_buf")
        .read::<f32>("b_buf")
        .write::<f32>("dst_buf")
        .uniform::<u32>("n")
        .id_1d("idx")
    }

    /// Builds a complete 1D index tabulation kernel (`dst[idx] = expr(float(idx))`).
    ///
    /// # Parameters
    ///
    /// - `expr`: Algebraic [`Expr`] referencing `Expr::var("i_f")` as the element index.
    pub(crate) fn tabulate_1d(expr: Expr) -> Self {
        Self::new(DEFAULT_WORKGROUP_1D, 1, 1, KernelBody::Tabulate1D {
            dst: "dst_buf",
            len: "n",
            var: "i_f",
            expr,
        })
        .write::<f32>("dst_buf")
        .uniform::<u32>("n")
        .id_1d("idx")
    }

    /// Builds a complete 2D matrix tabulation kernel (`dst[row * n + col] = expr(row, col)`).
    ///
    /// Configures `MATMUL_WORKGROUP_EDGE x MATMUL_WORKGROUP_EDGE` workgroups, output binding
    /// `dst_buf`, and shape uniforms `(m: u32, n: u32)`.
    ///
    /// # Parameters
    ///
    /// - `expr`: Algebraic [`Expr`] referencing `Expr::var("row_f")` and `Expr::var("col_f")`.
    pub(crate) fn tabulate_2d(expr: Expr) -> Self {
        Self::new(
            MATMUL_WORKGROUP_EDGE,
            MATMUL_WORKGROUP_EDGE,
            1,
            KernelBody::Tabulate2D {
                dst: "dst_buf",
                m: "m",
                n: "n",
                vars: ("row_f", "col_f"),
                expr,
            },
        )
        .write::<f32>("dst_buf")
        .uniform::<u32>("m")
        .uniform::<u32>("n")
        .id_2d("col", "row")
    }

    /// Starts an empty custom kernel specification with block extents `(x, y, z)`.
    ///
    /// Used by [`crate::kernel!`]; attach statements with [`KernelSpec::custom_body`].
    #[doc(hidden)]
    pub fn custom_empty(x: u32, y: u32, z: u32) -> Self {
        Self::new(x, y, z, KernelBody::Custom(String::new()))
    }

    /// Sets the custom kernel body statements (used by [`crate::kernel!`]).
    #[doc(hidden)]
    pub fn custom_body(mut self, statements: impl Into<String>) -> Self {
        self.body = KernelBody::Custom(statements.into());
        self
    }

    /// Starts a custom kernel specification with workgroup dimensions `(x, y, z)` and `body`.
    ///
    /// # Parameters
    ///
    /// - `x`, `y`, `z`: Threads per workgroup along each axis (clamped to at least `1`).
    /// - `body`: Closed algebraic [`KernelBody`] AST describing the thread computation.
    pub fn new(x: u32, y: u32, z: u32, body: KernelBody) -> Self {
        Self {
            workgroup_size: (x.max(1), y.max(1), z.max(1)),
            buffer_params: Vec::new(),
            uniform_params: Vec::new(),
            coordinate_mode: CoordinateMode::None,
            body,
        }
    }

    /// Appends a read-only storage buffer parameter (`in`) named `name`.
    ///
    /// # Parameters
    ///
    /// - `name`: Identifier bound to this buffer slot inside the generated shader.
    pub fn read<T: GpuScalar>(mut self, name: &str) -> Self {
        self.buffer_params.push(BufferParam {
            name: name.to_string(),
            scalar: T::SCALAR,
            access: Access::Read,
        });
        self
    }

    /// Appends a write-only storage buffer parameter (`out`) named `name`.
    ///
    /// # Parameters
    ///
    /// - `name`: Identifier bound to this buffer slot inside the generated shader.
    pub fn write<T: GpuScalar>(mut self, name: &str) -> Self {
        self.buffer_params.push(BufferParam {
            name: name.to_string(),
            scalar: T::SCALAR,
            access: Access::Write,
        });
        self
    }

    /// Appends a read-write storage buffer parameter (`inout`) named `name`.
    ///
    /// # Parameters
    ///
    /// - `name`: Identifier bound to this buffer slot inside the generated shader.
    pub fn read_write<T: GpuScalar>(mut self, name: &str) -> Self {
        self.buffer_params.push(BufferParam {
            name: name.to_string(),
            scalar: T::SCALAR,
            access: Access::ReadWrite,
        });
        self
    }

    /// Appends a scalar uniform parameter (`f32`, `u32`, or `i32`) named `name`.
    ///
    /// # Parameters
    ///
    /// - `name`: Uniform identifier accessible inside the kernel expression.
    pub fn uniform<T: GpuScalar>(mut self, name: &str) -> Self {
        self.uniform_params.push(UniformParam {
            name: name.to_string(),
            scalar: T::SCALAR,
        });
        self
    }

    /// Injects a 1D global thread index variable named `index_name`.
    ///
    /// # Parameters
    ///
    /// - `index_name`: `uint` variable receiving `global_id.x`.
    pub fn id_1d(mut self, index_name: &str) -> Self {
        self.coordinate_mode = CoordinateMode::OneD(index_name.to_string());
        self
    }

    /// Injects 2D global thread coordinate variables named `col_name` and `row_name`.
    ///
    /// # Parameters
    ///
    /// - `col_name`: `uint` variable receiving `global_id.x` (column index).
    /// - `row_name`: `uint` variable receiving `global_id.y` (row index).
    pub fn id_2d(mut self, col_name: &str, row_name: &str) -> Self {
        self.coordinate_mode = CoordinateMode::TwoD(col_name.to_string(), row_name.to_string());
        self
    }

    /// Lowers this kernel specification into shader source for `lang`.
    ///
    /// # Parameters
    ///
    /// - `lang`: Target [`ShaderLang`] (`GlslEs31` or `Metal3`).
    pub fn to_shader(&self, lang: ShaderLang) -> String {
        super::codegen::emit_shader(self, lang)
    }

    /// Generates GLSL 3.10 ES compute shader source for Linux DRM/GLES backends.
    pub fn to_glsl(&self) -> String {
        self.to_shader(ShaderLang::GlslEs31)
    }

    /// Generates Metal Shading Language (MSL) compute kernel source for macOS Metal 3.
    pub fn to_msl(&self) -> String {
        self.to_shader(ShaderLang::Metal3)
    }
}
