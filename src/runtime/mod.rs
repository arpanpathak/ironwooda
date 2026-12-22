//! Runtime device, typed storage buffers, 2D matrices, compiled kernels, and tuning constants.

pub mod buffer;
pub mod device;
pub mod matrix;

pub use buffer::{Buf, BufArgs};
pub use device::{
    DEFAULT_WORKGROUP_1D, Gpu, Kernel, MATMUL_WORKGROUP_EDGE, MatmulAlgo, REG32_TILE_K,
    REG32_TILE_M, REG32_TILE_N, WATCHDOG_STRIPE_NAIVE_ROWS, WATCHDOG_STRIPE_THRESHOLD_ROWS,
    WATCHDOG_STRIPE_TILED_ROWS,
};
pub use matrix::Mat;
