//! Ergonomic named-parameter macros [`crate::array!`] and [`crate::matrix!`] for building
//! [`crate::Array`] and [`crate::Matrix`] values without positional argument guesswork.

/// Constructs an [`crate::Array`] using literal elements or self-documenting named arguments.
///
/// # Forms
///
/// - `array![a, b, c]`: uploads literal `f32` elements onto the active GPU
/// - `array!(start = 0.0, end = 3.14, steps = 6)`: evenly spaced samples across `[start, end]`
/// - `array!(len = 64, fill = 0.5)`: `len` copies of `fill`
/// - `array!(zeros = 64)`: `64` zeros
/// - `array!(ones = 64)`: `64` ones
#[macro_export]
macro_rules! array {
    (start = $start:expr, end = $end:expr, steps = $steps:expr $(,)?) => {
        $crate::Array::linspace($start, $end, $steps)
    };
    (len = $len:expr, fill = $val:expr $(,)?) => {
        $crate::Array::fill($len, $val)
    };
    (zeros = $len:expr $(,)?) => {
        $crate::Array::zeros($len)
    };
    (ones = $len:expr $(,)?) => {
        $crate::Array::ones($len)
    };
    ($($elem:expr),+ $(,)?) => {
        $crate::Array::from([$($elem),+])
    };
}

/// Constructs a [`crate::Matrix`] using named arguments (`rows`, `cols`, `fill`, `data`)
/// or literal 2D row syntax.
///
/// # Forms
///
/// - `matrix!(rows = 64, cols = 64, fill = 0.25)`: constant-filled matrix
/// - `matrix!(rows = 4, cols = 3, data = &slice)`: row-major slice upload
/// - `matrix!(rows = 64, cols = 64, zeros)`: zero-initialized matrix
/// - `matrix!(rows = 64, cols = 64, ones)`: all-ones matrix
/// - `matrix!(eye = 4)`: `4 x 4` identity matrix
/// - `matrix![[1.0, 2.0], [3.0, 4.0]]`: inline 2D literal matrix
#[macro_export]
macro_rules! matrix {
    (rows = $rows:expr, cols = $cols:expr, fill = $val:expr $(,)?) => {
        $crate::Matrix::fill($rows, $cols, $val)
    };
    (rows = $rows:expr, cols = $cols:expr, data = $data:expr $(,)?) => {
        $crate::Matrix::new($rows, $cols, $data)
    };
    (rows = $rows:expr, cols = $cols:expr, zeros $(,)?) => {
        $crate::Matrix::zeros($rows, $cols)
    };
    (rows = $rows:expr, cols = $cols:expr, ones $(,)?) => {
        $crate::Matrix::ones($rows, $cols)
    };
    (eye = $n:expr $(,)?) => {
        $crate::Matrix::eye($n)
    };
    ($([$($elem:expr),+ $(,)?]),+ $(,)?) => {{
        let rows_data: &[&[f32]] = &[$(&[$($elem),+]),+];
        let m = rows_data.len();
        let n = rows_data[0].len();
        let mut flat = ::std::vec::Vec::with_capacity(m * n);

        for row in rows_data {
            assert_eq!(row.len(), n, "matrix! literal rows must have equal length");
            flat.extend_from_slice(row);
        }

        $crate::Matrix::new(m, n, &flat)
    }};
}
