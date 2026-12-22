//! Multi-core host CPU compute backend built on [`std::thread::scope`].
//!
//! Provides portable parallel execution on every operating system, serving both as the
//! automatic fallback when no GPU is accessible and as the numerical reference for
//! [`crate::Matrix`] benchmarks.

use std::thread;

use super::{BackendKind, DeviceInfo};

/// Minimum output element count (`m * n`) required before [`matmul_parallel`] spawns worker threads.
///
/// Below this threshold, thread spawn and synchronization overhead outweighs multi-core speedup,
/// so [`matmul_parallel`] delegates directly to [`matmul_single_core`].
pub const CPU_PARALLEL_MATMUL_MIN_ELEMS: usize = 4096;

/// Minimum vector length required before [`parallel_map`] and [`parallel_zip`] spawn worker threads.
pub const CPU_PARALLEL_VEC_MIN_ELEMS: usize = 2048;

/// Multi-core CPU compute backend utilizing all available host hardware threads.
pub struct CpuBackend {
    info: DeviceInfo,
    workers: usize,
}

impl CpuBackend {
    /// Creates a [`CpuBackend`] sized to [`std::thread::available_parallelism`].
    pub fn new() -> Self {
        let workers = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);

        let info = DeviceInfo {
            backend: BackendKind::Cpu,
            name: format!("Host Multi-Core CPU ({workers} threads)"),
            driver: format!("Rust {} std::thread::scope", std::env::consts::ARCH),
            max_threads_per_group: 1024,
            warp_size: 8,
        };

        Self { info, workers }
    }

    /// Returns hardware metadata ([`DeviceInfo`]) describing this host CPU backend.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Returns the number of worker threads spawned for parallel operations.
    pub const fn worker_count(&self) -> usize {
        self.workers
    }
}

/// Computes rows `row_start..row_start + rows` of `C = A * B` in cache-friendly `i-k-j` order.
///
/// Matrix dimensions follow standard linear-algebra notation:
/// - `a` has shape `m x k` (row-major)
/// - `b` has shape `k x n` (row-major)
/// - `c_stripe` holds `rows x n` contiguous output rows starting at `row_start`
///
/// Placing the `k` loop outside the `j` loop streams both `b_row` and `c_row` sequentially
/// across 64-byte cache lines and enables hardware SIMD vectorization of the inner `j` loop.
fn multiply_rows(a: &[f32], b: &[f32], c_stripe: &mut [f32], row_start: usize, k: usize, n: usize) {
    let rows = c_stripe.len() / n;

    for r in 0..rows {
        let i = row_start + r;
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c_stripe[r * n..(r + 1) * n];

        for k_idx in 0..k {
            let a_ik = a_row[k_idx];
            let b_row = &b[k_idx * n..(k_idx + 1) * n];

            for j in 0..n {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

/// Cache-friendly single-core `i-k-j` matrix multiplication of `A (m x k)` and `B (k x n)`.
///
/// Returns the row-major product `C (m x n)`. Used directly for small matrices below
/// [`CPU_PARALLEL_MATMUL_MIN_ELEMS`] and as the single-threaded baseline in benchmarks.
pub fn matmul_single_core(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0_f32; m * n];
    multiply_rows(a, b, &mut c, 0, k, n);
    c
}

/// Multi-core `i-k-j` matrix multiplication partitioning output rows of `C (m x n)` across `workers`.
///
/// Delegates to [`matmul_single_core`] when `workers <= 1` or `m * n <`
/// [`CPU_PARALLEL_MATMUL_MIN_ELEMS`].
pub fn matmul_parallel(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    workers: usize,
) -> Vec<f32> {
    let active_workers = workers.clamp(1, m.max(1));

    if active_workers == 1 || m * n < CPU_PARALLEL_MATMUL_MIN_ELEMS {
        return matmul_single_core(a, b, m, k, n);
    }

    let mut c = vec![0.0_f32; m * n];
    let rows_per_worker = m.div_ceil(active_workers);
    let elems_per_stripe = rows_per_worker * n;

    thread::scope(|scope| {
        for (worker_id, c_stripe) in c.chunks_mut(elems_per_stripe).enumerate() {
            let row_start = worker_id * rows_per_worker;

            scope.spawn(move || {
                multiply_rows(a, b, c_stripe, row_start, k, n);
            });
        }
    });

    c
}

/// Applies `transform` to every element of `src` in parallel across `workers` threads.
///
/// Executes sequentially when `workers <= 1` or `src.len() <` [`CPU_PARALLEL_VEC_MIN_ELEMS`].
pub fn parallel_map<In: Sync, Out: Send>(
    src: &[In],
    workers: usize,
    transform: impl Fn(&In) -> Out + Sync,
) -> Vec<Out> {
    if src.is_empty() {
        return Vec::new();
    }

    let active_workers = workers.clamp(1, src.len());

    if active_workers == 1 || src.len() < CPU_PARALLEL_VEC_MIN_ELEMS {
        return src.iter().map(transform).collect();
    }

    let chunk_size = src.len().div_ceil(active_workers);
    let transform_ref = &transform;
    let mut partials = Vec::with_capacity(active_workers);

    thread::scope(|scope| {
        let handles: Vec<_> = src
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || chunk.iter().map(transform_ref).collect::<Vec<_>>()))
            .collect();

        for handle in handles {
            if let Ok(partial) = handle.join() {
                partials.push(partial);
            }
        }
    });

    flatten_chunks(partials, src.len())
}

/// Combines paired slices `a` and `b` element-by-element across `workers` threads.
///
/// Executes sequentially when `workers <= 1` or the length is below [`CPU_PARALLEL_VEC_MIN_ELEMS`].
pub fn parallel_zip<A: Sync, B: Sync, Out: Send>(
    a: &[A],
    b: &[B],
    workers: usize,
    combine: impl Fn(&A, &B) -> Out + Sync,
) -> Vec<Out> {
    let len = a.len().min(b.len());

    if len == 0 {
        return Vec::new();
    }

    let active_workers = workers.clamp(1, len);

    if active_workers == 1 || len < CPU_PARALLEL_VEC_MIN_ELEMS {
        return a[..len]
            .iter()
            .zip(&b[..len])
            .map(|(x, y)| combine(x, y))
            .collect();
    }

    let chunk_size = len.div_ceil(active_workers);
    let combine_ref = &combine;
    let mut partials = Vec::with_capacity(active_workers);

    thread::scope(|scope| {
        let handles: Vec<_> = a[..len]
            .chunks(chunk_size)
            .zip(b[..len].chunks(chunk_size))
            .map(|(a_chunk, b_chunk)| {
                scope.spawn(move || {
                    a_chunk
                        .iter()
                        .zip(b_chunk)
                        .map(|(x, y)| combine_ref(x, y))
                        .collect::<Vec<_>>()
                })
            })
            .collect();

        for handle in handles {
            if let Ok(partial) = handle.join() {
                partials.push(partial);
            }
        }
    });

    flatten_chunks(partials, len)
}

fn flatten_chunks<T>(chunks: Vec<Vec<T>>, total_len: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(total_len);

    for mut chunk in chunks {
        out.append(&mut chunk);
    }

    out
}
