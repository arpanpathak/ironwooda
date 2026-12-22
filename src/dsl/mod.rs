//! Algebraic expression IR ([`Expr`], [`KernelBody`]) and multi-backend shader codegen.
//!
//! Callers compose pure Rust expression trees with native arithmetic operators (`+`, `-`, `*`,
//! `/`) and math methods (`.sin()`, `.exp()`, `.relu()`, `.clamp()`, `.select()`). Each
//! [`KernelSpec`] lowers cleanly without raw C strings into three targets:
//!
//! - [`ShaderLang::GlslEs31`] for Linux DRM / Mali / Mesa compute backends
//! - [`ShaderLang::Metal3`] for macOS Apple Metal 3 compute backends
//! - Direct host evaluation via [`Expr::eval`] for multi-core CPU backends

pub mod codegen;
pub mod expr;
pub mod spec;

pub use expr::{BinOp, CmpOp, Cond, Expr, ShaderLang, UnaryOp};
pub use spec::{
    Access, BufferParam, CoordinateMode, GpuScalar, KernelBody, KernelSpec, Scalar, UniformParam,
};
