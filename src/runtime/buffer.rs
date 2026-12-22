//! Owned typed device storage buffer [`Buf<T>`] and heterogeneous tuple arguments.

use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::{Add, Div, Mul, Sub};

use crate::backend::{BufList, RawBuffer};
use crate::error::GpuError;
use crate::ops::Pipe;
use crate::runtime::device::{BinaryOp, Gpu};

/// Typed storage buffer resident on a [`Gpu`] device.
///
/// Releases its underlying GPU buffer object or Metal allocation deterministically on `Drop`.
pub struct Buf<T: Copy> {
    pub(crate) device: Gpu,
    pub(crate) raw: RawBuffer,
    pub(crate) element_count: usize,
    pub(crate) _marker: PhantomData<T>,
}

impl<T: Copy> Buf<T> {
    /// Returns the number of elements stored in this buffer.
    pub const fn len(&self) -> usize {
        self.element_count
    }

    /// Returns `true` when the buffer holds zero elements.
    pub const fn is_empty(&self) -> bool {
        self.element_count == 0
    }

    pub(crate) fn device(&self) -> &Gpu {
        &self.device
    }

    /// Reads all elements back into a host `Vec<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Runtime`] if mapping or reading device storage fails.
    pub fn read(&self) -> Result<Vec<T>, GpuError> {
        let byte_length = self.element_count * size_of::<T>();
        let raw_bytes = self.device.read_raw(&self.raw, byte_length)?;
        if raw_bytes.len() != byte_length {
            return Err(GpuError::Runtime("short read from GPU buffer".into()));
        }
        let mut output = Vec::<T>::with_capacity(self.element_count);
        // SAFETY: `T: Copy`, `raw_bytes` has exact length `element_count * size_of::<T>()`,
        // and `copy_nonoverlapping` handles arbitrary source byte alignment safely.
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw_bytes.as_ptr(),
                output.as_mut_ptr() as *mut u8,
                byte_length,
            );
            output.set_len(self.element_count);
        }
        Ok(output)
    }

    /// Alias for [`Buf::read`].
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Runtime`] if reading fails.
    pub fn to_vec(&self) -> Result<Vec<T>, GpuError> {
        self.read()
    }
}

impl Buf<f32> {
    /// Starts a lazy, single-pass fused functional pipeline over this `f32` buffer.
    pub fn pipe(&self) -> Pipe<'_> {
        Pipe::new(self)
    }

    /// Computes elementwise ReLU (`max(x, 0.0)`) on the device.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if execution fails.
    pub fn relu(&self) -> Result<Buf<f32>, GpuError> {
        self.pipe().relu().run()
    }

    /// Scales every element by `factor` on the device.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if execution fails.
    pub fn scale(&self, factor: f32) -> Result<Buf<f32>, GpuError> {
        self.pipe().mul(factor).run()
    }

    /// Computes the dot product `sum(self[i] * rhs[i])`.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if buffer lengths disagree.
    pub fn dot(&self, rhs: &Buf<f32>) -> Result<f32, GpuError> {
        let products = (self * rhs)?;
        products.sum()
    }

    /// Computes the sum of all elements in the buffer.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError`] if reading fails.
    pub fn sum(&self) -> Result<f32, GpuError> {
        Ok(self.read()?.iter().copied().sum())
    }
}

impl<T: Copy> Drop for Buf<T> {
    fn drop(&mut self) {
        self.device.drop_raw_buffer(&mut self.raw);
    }
}

impl Add<&Buf<f32>> for &Buf<f32> {
    type Output = Result<Buf<f32>, GpuError>;

    fn add(self, rhs: &Buf<f32>) -> Self::Output {
        self.device.run_binary_op(BinaryOp::Add, self, rhs)
    }
}

impl Sub<&Buf<f32>> for &Buf<f32> {
    type Output = Result<Buf<f32>, GpuError>;

    fn sub(self, rhs: &Buf<f32>) -> Self::Output {
        self.device.run_binary_op(BinaryOp::Sub, self, rhs)
    }
}

impl Mul<&Buf<f32>> for &Buf<f32> {
    type Output = Result<Buf<f32>, GpuError>;

    fn mul(self, rhs: &Buf<f32>) -> Self::Output {
        self.device.run_binary_op(BinaryOp::Mul, self, rhs)
    }
}

impl Div<&Buf<f32>> for &Buf<f32> {
    type Output = Result<Buf<f32>, GpuError>;

    fn div(self, rhs: &Buf<f32>) -> Self::Output {
        self.device.run_binary_op(BinaryOp::Div, self, rhs)
    }
}

/// Heterogeneous tuple of device buffer references (`&Buf<T>`) passed to [`Gpu::run`].
pub trait BufArgs<'a> {
    /// Collects opaque backend buffer handles in declaration order.
    #[doc(hidden)]
    fn collect_bufs(self, list: &mut BufList<'a>);
}

impl<'a, T: Copy> BufArgs<'a> for &'a Buf<T> {
    fn collect_bufs(self, list: &mut BufList<'a>) {
        list.push(&self.raw);
    }
}

macro_rules! impl_buf_args_tuple {
    ( $( $generic:ident : $index:tt ),+ ) => {
        impl<'a, $( $generic: Copy ),+ > BufArgs<'a> for ( $( &'a Buf<$generic>, )+ ) {
            fn collect_bufs(self, list: &mut BufList<'a>) {
                $( list.push(&self.$index.raw); )+
            }
        }
    };
}

impl_buf_args_tuple!(T0: 0);
impl_buf_args_tuple!(T0: 0, T1: 1);
impl_buf_args_tuple!(T0: 0, T1: 1, T2: 2);
impl_buf_args_tuple!(T0: 0, T1: 1, T2: 2, T3: 3);
impl_buf_args_tuple!(T0: 0, T1: 1, T2: 2, T3: 3, T4: 4);
impl_buf_args_tuple!(T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5);
