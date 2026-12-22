//! Typed scalar uniform values and tuple argument collection for kernel dispatches.
//!
//! Callers pass native Rust scalars (`u32`, `i32`, `f32`) or tuples directly without
//! manual uniform slot indexing or wrapper enums.

/// Scalar uniform parameter bound to a compute kernel at dispatch time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Uniform {
    /// 32-bit unsigned integer (`u32`).
    U32(u32),
    /// 32-bit signed integer (`i32`).
    I32(i32),
    /// 32-bit IEEE 754 single-precision float (`f32`).
    F32(f32),
}

impl From<u32> for Uniform {
    fn from(value: u32) -> Self {
        Self::U32(value)
    }
}

impl From<i32> for Uniform {
    fn from(value: i32) -> Self {
        Self::I32(value)
    }
}

impl From<f32> for Uniform {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}

impl Uniform {
    /// Serializes the uniform's 4-byte native-endian representation into `destination`.
    #[cfg(target_os = "macos")]
    pub(crate) fn write_bytes(self, destination: &mut Vec<u8>) {
        match self {
            Self::U32(value) => destination.extend_from_slice(&value.to_ne_bytes()),
            Self::I32(value) => destination.extend_from_slice(&value.to_ne_bytes()),
            Self::F32(value) => destination.extend_from_slice(&value.to_ne_bytes()),
        }
    }
}

/// Converts a native scalar or tuple of scalars into an ordered list of kernel uniforms.
pub trait UniformArgs {
    /// Appends all uniform values in declaration order into `output`.
    fn collect_uniforms(self, output: &mut Vec<Uniform>);
}

impl UniformArgs for () {
    fn collect_uniforms(self, _output: &mut Vec<Uniform>) {}
}

impl<ScalarValue: Into<Uniform>> UniformArgs for ScalarValue {
    fn collect_uniforms(self, output: &mut Vec<Uniform>) {
        output.push(self.into());
    }
}

impl UniformArgs for &[Uniform] {
    fn collect_uniforms(self, output: &mut Vec<Uniform>) {
        output.extend_from_slice(self);
    }
}

macro_rules! impl_uniform_tuple {
    ( $( $generic:ident : $index:tt ),+ ) => {
        impl< $( $generic: Into<Uniform> ),+ > UniformArgs for ( $( $generic, )+ ) {
            fn collect_uniforms(self, output: &mut Vec<Uniform>) {
                $( output.push(self.$index.into()); )+
            }
        }
    };
}

impl_uniform_tuple!(U0: 0);
impl_uniform_tuple!(U0: 0, U1: 1);
impl_uniform_tuple!(U0: 0, U1: 1, U2: 2);
impl_uniform_tuple!(U0: 0, U1: 1, U2: 2, U3: 3);
impl_uniform_tuple!(U0: 0, U1: 1, U2: 2, U3: 3, U4: 4);
