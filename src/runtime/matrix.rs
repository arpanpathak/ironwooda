//! Owned row-major 2D matrix abstraction [`Mat<T>`] resident on a [`crate::Gpu`] device.

use crate::error::GpuError;
use crate::ops::{pack_f16x2, unpack_f16x2};
use crate::runtime::buffer::Buf;
use crate::runtime::device::MatmulAlgo;

/// Row-major 2D matrix stored in contiguous device memory.
pub struct Mat<T: Copy> {
    pub(crate) buffer: Buf<T>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl<T: Copy> Mat<T> {
    /// Returns the number of rows in the matrix.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns in the matrix.
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `(rows, cols)`.
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Borrows the underlying flat row-major [`Buf<T>`].
    pub const fn as_buf(&self) -> &Buf<T> {
        &self.buffer
    }

    /// Reads all elements back into a row-major host `Vec<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if reading fails.
    pub fn read(&self) -> Result<Vec<T>, GpuError> {
        self.buffer.read()
    }
}

impl Mat<f32> {
    /// Computes matrix product `self * rhs` using the fastest aligned hardware kernel.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `self.cols() != rhs.rows()`.
    pub fn matmul(&self, rhs: &Mat<f32>) -> Result<Mat<f32>, GpuError> {
        self.buffer.device().matmul_with(self, rhs, MatmulAlgo::Auto)
    }

    /// Computes half-precision (`f16x2` / `half4`) register-tiled matrix product `self * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] on incompatible or unaligned shapes.
    pub fn matmul_f16(&self, rhs: &Mat<f32>) -> Result<Mat<f32>, GpuError> {
        if self.cols != rhs.rows {
            return Err(GpuError::InvalidGeometry(
                "matmul_f16 requires left.cols == right.rows",
            ));
        }
        let device = self.buffer.device();
        let left_packed = device.buf(&pack_f16x2(&self.read()?))?;
        let right_packed = device.buf(&pack_f16x2(&rhs.read()?))?;
        let output_packed = device.zeros::<u32>((self.rows * rhs.cols) / 2)?;
        device.matmul_f16_packed(
            &left_packed,
            &right_packed,
            &output_packed,
            self.rows,
            self.cols,
            rhs.cols,
        )?;
        let unpacked = unpack_f16x2(&output_packed.read()?);
        device.mat(self.rows, rhs.cols, &unpacked)
    }
}
