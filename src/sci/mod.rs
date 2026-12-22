//! High-level scientific computing types: [`Array`], [`Matrix`], [`MatrixF16`], and [`Precision`].
//!
//! Each type binds automatically to a thread-local [`Gpu`] context (Linux DRM/GLES,
//! macOS Metal 3, or multi-core host CPU) initialized lazily by [`default_gpu`].
//! Use [`crate::array!`] and [`crate::matrix!`] for concise named-parameter construction.

pub mod array;
pub mod macros;
pub mod matrix;

use std::cell::OnceCell;

use crate::backend::DeviceInfo;
use crate::runtime::Gpu;

pub use array::Array;
pub use matrix::{Matrix, MatrixF16, Precision};

thread_local! {
    static ACTIVE_GPU: OnceCell<Gpu> = const { OnceCell::new() };
}

/// Returns the thread-local active [`Gpu`] handle, initializing it once on first use.
///
/// Automatically selects the fastest available hardware GPU (Linux DRM/GLES or macOS Metal 3)
/// and falls back cleanly to [`Gpu::cpu`] when no GPU is accessible.
pub fn default_gpu() -> Gpu {
    ACTIVE_GPU.with(|cell| {
        cell.get_or_init(|| Gpu::auto().unwrap_or_else(|_| Gpu::cpu()))
            .clone()
    })
}

/// Returns hardware metadata ([`DeviceInfo`]) for the active thread-local compute device.
pub fn device_info() -> DeviceInfo {
    default_gpu().info().clone()
}
