//! Scientific computing quickstart for [`ironwooda`].
//!
//! Demonstrates [`array!`] and [`matrix!`] named-parameter macros alongside [`ironwooda::Array`],
//! [`ironwooda::Matrix`], and [`ironwooda::MatrixF16`]:
//! 1. Automatic hardware discovery on Linux DRM/Mali/Mesa, macOS Metal 3, or multi-core CPU.
//! 2. 1D vector arithmetic with inline comments showing every intermediate value.
//! 3. Natural vector math (`.sin()`, `.square()`, `+`, `*`) executing directly on the GPU.
//! 4. Side-by-side manual loop matrix multiplication vs automated GPU multiplication (`f32` & `f16`).
//! 5. Iterating over GPU outputs in standard Rust `for` loops.

use std::f32::consts::PI;

use ironwooda::{array, device_info, matrix};

/// Explicit manual matrix multiplication `C (m x n) = A (m x k) * B (k x n)`.
///
/// # Parameters
///
/// - `a`: Row-major left matrix slice of length `m * k`.
/// - `b`: Row-major right matrix slice of length `k * n`.
/// - `m`: Output row count.
/// - `k`: Shared inner contraction dimension.
/// - `n`: Output column count.
///
/// Looping in `row -> k -> col` order walks both `b` and `c` sequentially across contiguous
/// cache lines. This reference loop matches the math executed in parallel by [`ironwooda::Matrix::matmul`].
fn manual_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0_f32; m * n];

    for row in 0..m {
        for k_idx in 0..k {
            let a_val = a[row * k + k_idx];

            for col in 0..n {
                c[row * n + col] += a_val * b[k_idx * n + col];
            }
        }
    }

    c
}

fn main() {
    // -------------------------------------------------------------------------
    // 1. Hardware Discovery
    // -------------------------------------------------------------------------
    // `device_info()` initializes the active compute backend once on first call:
    //   - Linux: headless DRM/GBM/EGL/GLES 3.1 compute (Mali, Adreno, Intel, AMD)
    //   - macOS: native Apple Metal 3 compute
    //   - Other: multi-core host CPU fallback
    let info = device_info();

    println!("Active device: {} ({})\n", info.name, info.backend.label());

    // -------------------------------------------------------------------------
    // 2. 1D Vectors, Native Operators, and Step-by-Step Chaining
    // -------------------------------------------------------------------------
    // Upload two 4-element vectors directly into GPU memory using `array!`.
    let x = array![-4.0, -1.0, 2.0, 5.0];
    let y = array![1.0, 2.0, 3.0, 4.0];

    // Apply a 5-stage math pipeline on the GPU (intermediate values shown per line):
    let activated = (&x + &y)    // Step 1: add each pair         -> [-3.0,  1.0,  5.0,  9.0]
        .mul(2.0)                // Step 2: multiply each by 2.0  -> [-6.0,  2.0, 10.0, 18.0]
        .add(1.0)                // Step 3: add bias 1.0          -> [-5.0,  3.0, 11.0, 19.0]
        .relu()                  // Step 4: clamp negatives to 0  -> [ 0.0,  3.0, 11.0, 19.0]
        .clamp(0.0, 15.0);       // Step 5: cap maximum at 15.0   -> [ 0.0,  3.0, 11.0, 15.0]

    // Convert activations into normalized probabilities summing to 1.0.
    let probs = activated.softmax();

    println!("activated = {activated}");
    println!("softmax   = {probs}");
    println!("dot(x, y) = {:.2}", x.dot(&y));
    println!("L2 norm   = {:.4}\n", activated.norm());

    // -------------------------------------------------------------------------
    // 3. Natural Vector Math on the GPU
    // -------------------------------------------------------------------------
    // Build 6 evenly spaced angles from 0 to PI using named macro parameters.
    let angles = array!(start = 0.0, end = PI, steps = 6);

    // Compute `sin(angle) * 2.0 + 1.0` directly on the GPU with natural math calls.
    let wave = angles.sin() * 2.0 + 1.0;

    // Combine two vectors elementwise: compute `x^2 + y` directly with operators.
    let quad = x.square() + &y;

    // Mask and scale with standard arithmetic: active lanes (1.0) scale by 3.0,
    // masked lanes (0.0) become 0.0.
    let mask = array![1.0, 0.0, 1.0, 1.0];
    let masked = (&y * &mask) * 3.0;

    println!("wave      = {wave}");
    println!("x^2 + y   = {quad}");
    println!("masked    = {masked}\n");

    // -------------------------------------------------------------------------
    // 4. Manual Loop vs Automated GPU Matrix Multiplication
    // -------------------------------------------------------------------------
    // Define explicit matrix dimensions: A is 4x3, B is 3x4, so C = A * B is 4x4.
    let (m, k, n) = (4, 3, 4);

    let a_host: Vec<f32> = (0..m * k).map(|i| (i + 1) as f32).collect();
    let b_host: Vec<f32> = (0..k * n).map(|i| (i % 4 + 1) as f32).collect();

    // Compute C manually on the CPU using the explicit `row -> k -> col` loop above.
    let c_manual = matrix!(rows = m, cols = n, data = &manual_matmul(&a_host, &b_host, m, k, n));

    // Compute C automatically on the GPU from the exact same matrices.
    let a = matrix!(rows = m, cols = k, data = &a_host);
    let b = matrix!(rows = k, cols = n, data = &b_host);
    let c_gpu = a.matmul(&b);

    println!("Manual vs GPU max error = {:.2e}", c_gpu.max_diff(&c_manual));
    println!("{c_gpu}\n");

    // -------------------------------------------------------------------------
    // 5. Iterating Over GPU Results in Standard Rust Loops
    // -------------------------------------------------------------------------
    // Pull rows back as `Vec<Vec<f32>>` to inspect or aggregate with plain Rust code.
    println!("Row sums from GPU product:");

    for (row, values) in c_gpu.rows_vec().iter().enumerate() {
        let row_sum: f32 = values.iter().sum();
        println!("  row {row}: sum = {row_sum:.1}");
    }

    // -------------------------------------------------------------------------
    // 6. Half-Precision (f16x2 / half4) Matrix Multiplication
    // -------------------------------------------------------------------------
    // Create two 64x64 matrices using named macro parameters and pack once into GPU f16x2.
    let big_a = matrix!(rows = 64, cols = 64, fill = 0.25).to_f16();
    let big_b = matrix!(rows = 64, cols = 64, fill = 0.50).to_f16();

    // Multiply directly in packed half precision without repacking on the host.
    let big_c = big_a.matmul(&big_b);

    println!("\n{big_c}");
}
