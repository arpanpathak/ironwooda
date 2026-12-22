//! Built-in numerical operations: IEEE 754 `f16` packing, tiled GEMM shaders, and fused [`Pipe`].

pub mod f16;
pub mod matmul_shaders;
pub mod pipe;

pub use f16::{F16_MAX_FINITE, f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};
pub use pipe::Pipe;
