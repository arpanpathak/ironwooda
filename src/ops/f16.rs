//! IEEE 754 binary16 (`f16`) conversion and packed `f16x2` (`u32`) encoding helpers.
//!
//! Packing two 16-bit floats into one 32-bit word halves DRAM footprint and bus traffic while
//! targeting native dual-rate FP16 pipelines on ARM Mali-G52 and Apple Metal 3 GPUs.
//! See [`crate::MatrixF16`] for the high-level half-precision matrix abstraction built on
//! [`pack_f16x2`] and [`unpack_f16x2`].

/// Largest finite magnitude representable in IEEE 754 binary16 (`(2 - 2^-10) * 2^15 = 65504.0`).
///
/// Values exceeding this magnitude saturate to signed infinity in [`f32_to_f16`].
pub const F16_MAX_FINITE: f32 = 65_504.0;

/// Exponent bias for IEEE 754 binary32 (`f32`).
const F32_EXP_BIAS: i32 = 127;

/// Exponent bias for IEEE 754 binary16 (`f16`).
const F16_EXP_BIAS: i32 = 15;

/// Biased exponent sentinel representing infinity or NaN in binary16.
const F16_EXP_INF_NAN: u16 = 0x7c00;

/// Encodes an IEEE 754 `f32` (1 sign, 8 exponent, 23 mantissa bits) into binary16 (`u16`:
/// 1 sign, 5 exponent, 10 mantissa bits).
///
/// Subnormal magnitudes flush to signed zero; values above [`F16_MAX_FINITE`] saturate to
/// signed infinity. Decode back to `f32` with [`f16_to_f32`].
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0 {
        return sign;
    }

    if exp == 0xff {
        let nan_bit = if frac != 0 { 0x0200 } else { 0 };
        return sign | F16_EXP_INF_NAN | nan_bit;
    }

    let mut half_exp = exp - F32_EXP_BIAS + F16_EXP_BIAS;

    if half_exp <= 0 {
        return sign;
    }

    let mut rounded_frac = (frac + 0x1000) >> 13;

    // Handle mantissa rounding carry (for example, 0.4999 rounds to 0.5000, not 0.2500).
    if rounded_frac == 0x0400 {
        rounded_frac = 0;
        half_exp += 1;
    }

    if half_exp >= 31 {
        return sign | F16_EXP_INF_NAN;
    }

    sign | ((half_exp as u16) << 10) | (rounded_frac as u16)
}

/// Decodes an IEEE 754 binary16 (`u16`) bit pattern produced by [`f32_to_f16`] back into `f32`.
pub fn f16_to_f32(half_bits: u16) -> f32 {
    let sign = ((half_bits & 0x8000) as u32) << 16;
    let exp = ((half_bits >> 10) & 0x1f) as u32;
    let frac = (half_bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }

        return f32::from_bits(sign) + (frac as f32) * 2.0_f32.powi(-24);
    }

    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }

    let full_exp = (exp + (F32_EXP_BIAS - F16_EXP_BIAS) as u32) << 23;
    f32::from_bits(sign | full_exp | (frac << 13))
}

/// Packs consecutive `f32` pairs into 32-bit `f16x2` words (`lo | (hi << 16)`).
///
/// Inverse of [`unpack_f16x2`]. Consumed by [`crate::Gpu::matmul_f16_packed`] and
/// [`crate::MatrixF16::from_f32`].
pub fn pack_f16x2(values: &[f32]) -> Vec<u32> {
    values
        .chunks_exact(2)
        .map(|pair| {
            let lo = f32_to_f16(pair[0]) as u32;
            let hi = f32_to_f16(pair[1]) as u32;
            lo | (hi << 16)
        })
        .collect()
}

/// Unpacks 32-bit `f16x2` words produced by [`pack_f16x2`] back into `f32` values.
pub fn unpack_f16x2(words: &[u32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(words.len() * 2);

    for &word in words {
        out.push(f16_to_f32((word & 0xffff) as u16));
        out.push(f16_to_f32((word >> 16) as u16));
    }

    out
}
