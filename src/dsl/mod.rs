//! Algebraic expression IR ([`Expr`], [`KernelBody`]), custom GPU [`crate::kernel!`] definitions,
//! and multi-backend shader code generation.
//!
//! Two portable layers lower cleanly to [`ShaderLang::GlslEs31`] (Linux DRM / Mali / Mesa)
//! and [`ShaderLang::Metal3`] (macOS Metal 3):
//!
//! - **Algebraic Expressions ([`Expr`]):** Pure Rust expression trees behind [`crate::Array`]
//!   operators and fused [`crate::Pipe`] chains across GPU and CPU backends.
//! - **Custom Kernels ([`crate::kernel!`]):** Explicit thread-indexed GPU kernels
//!   (`|tid|` or `|col, row|`) compiled via [`crate::Gpu::compile`].

pub mod codegen;
pub mod expr;
pub mod spec;

pub use expr::{BinOp, CmpOp, Cond, Expr, ShaderLang, UnaryOp};
pub use spec::{
    Access, BufferParam, CoordinateMode, GpuScalar, KernelBody, KernelSpec, Scalar, UniformParam,
};

/// Declares a portable thread-indexed GPU kernel lowered to GLSL 3.10 ES and Apple Metal 3.
///
/// Each GPU thread receives its global coordinate (`|tid|` for 1D grids or `|col, row|`
/// for 2D grids). Compile the resulting [`KernelSpec`] once with [`crate::Gpu::compile`]
/// and launch with [`crate::Gpu::run`].
///
/// Avoid Metal reserved keywords such as `thread`, `device`, or `constant` as parameter names.
///
/// ```
/// use ironwooda::kernel;
///
/// let spec = kernel! {
///     block(64);
///     in  src: [f32],
///     out dst: [f32],
///     n: u32,
///     scale: f32,
///     |tid| {
///         if (tid < n) {
///             dst[tid] = src[tid] * scale;
///         }
///     }
/// };
/// assert!(spec.to_glsl().contains("layout(local_size_x = 64"));
/// assert!(spec.to_msl().contains("kernel void iron_main"));
/// ```
#[macro_export]
macro_rules! kernel {
    (block($bx:expr); $( $rest:tt )*) => {
        $crate::__kernel_parse!($crate::dsl::KernelSpec::custom_empty($bx, 1, 1); $( $rest )*)
    };
    (block($bx:expr, $by:expr); $( $rest:tt )*) => {
        $crate::__kernel_parse!($crate::dsl::KernelSpec::custom_empty($bx, $by, 1); $( $rest )*)
    };
    (block($bx:expr, $by:expr, $bz:expr); $( $rest:tt )*) => {
        $crate::__kernel_parse!($crate::dsl::KernelSpec::custom_empty($bx, $by, $bz); $( $rest )*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __kernel_parse {
    ($spec:expr; in $name:ident : [$scalar_ty:ty], $( $rest:tt )*) => {
        $crate::__kernel_parse!($spec.read::<$scalar_ty>(stringify!($name)); $( $rest )*)
    };
    ($spec:expr; out $name:ident : [$scalar_ty:ty], $( $rest:tt )*) => {
        $crate::__kernel_parse!($spec.write::<$scalar_ty>(stringify!($name)); $( $rest )*)
    };
    ($spec:expr; inout $name:ident : [$scalar_ty:ty], $( $rest:tt )*) => {
        $crate::__kernel_parse!($spec.read_write::<$scalar_ty>(stringify!($name)); $( $rest )*)
    };
    ($spec:expr; $name:ident : $scalar_ty:ty, $( $rest:tt )*) => {
        $crate::__kernel_parse!($spec.uniform::<$scalar_ty>(stringify!($name)); $( $rest )*)
    };
    ($spec:expr; |$thread:ident| { $( $body:tt )* }) => {
        $spec.id_1d(stringify!($thread)).custom_body(stringify!($( $body )*))
    };
    ($spec:expr; |$col:ident, $row:ident| { $( $body:tt )* }) => {
        $spec.id_2d(stringify!($col), stringify!($row)).custom_body(stringify!($( $body )*))
    };
}
