# 2. The Parallel Execution Model and Lockstep Silicon

<img class="plate" src="art/ch02-plate.svg" alt="Section 02: Execution Model, 8-wide lockstep warp lanes and Roofline performance ceiling">

Adding two numbers in registers takes one clock cycle, whereas fetching a number from off-chip DRAM takes roughly `100` to `200` clock cycles. Every modern processor is built around hiding that `100x` speed gap, and CPUs and GPUs solve it in opposite ways.

A **CPU** tries to make one sequential thread finish as quickly as possible. To avoid waiting `200` cycles on DRAM, a CPU devotes most of its silicon area to large on-chip caches (hoping the next byte is already nearby), branch predictors (guessing which way an `if` will go), and out-of-order execution buffers (looking ahead for independent instructions). Only a modest fraction of a CPU core is actual arithmetic hardware.

A **GPU** targets workloads where thousands of elements undergo the same calculation independently: shading every pixel on a screen, rotating every vertex in a 3D mesh, filtering audio samples, or multiplying matrices. Instead of spending silicon on giant caches and speculation for one thread, a GPU fills the die with wide arithmetic pipelines (`ALUs`) and a large physical register file. It keeps dozens of thread groups loaded in that register file at once. The instant Group A stalls waiting for DRAM, the hardware executes Group B on the very next clock cycle, then Group C, then Group D, with zero save-and-restore overhead because every group keeps its own registers permanently resident. By the time the scheduler rotates back to Group A, its DRAM read has finished.

Keeping enough active thread groups resident in the register file to cover memory latency is called **occupancy**. If a kernel requests too many registers per thread, fewer groups fit in the register file at once and DRAM stalls reappear.

## 2.1 Organizing Parallel Work: Threads, Workgroups, and Grids

A parallel program should run unchanged whether the hardware contains `1` shader core (Orange Pi 3B Mali-G52), `64` execution units (Intel Iris Plus), or `132` streaming multiprocessors. GPU runtimes achieve this independence by describing work in a three-level geometric hierarchy rather than binding work to physical core numbers (Figure 2-1):

1. **Thread (Invocation):** One independent execution of the kernel function. Every thread has private registers and a unique coordinate (`gl_GlobalInvocationID` in GLSL; `thread_position_in_grid` in MSL; `blockIdx * blockDim + threadIdx` in CUDA).
2. **Workgroup (Thread Block):** A small 1D, 2D, or 3D team of threads (for example, `8 x 8 = 64` threads) that the hardware always schedules *together* onto one shader core. Because all threads in a workgroup run on the same core, they can share a small on-chip scratchpad (`shared` in GLSL; `threadgroup` in MSL) and wait for one another at an explicit synchronization checkpoint (`barrier()` / `threadgroup_barrier()`).
3. **Grid (Dispatch Domain):** The full array of independent workgroups covering the problem. Covering a `512 x 512` image with `8 x 8` workgroups launches a `64 x 64` grid (`4,096` workgroups, `262,144` threads). Hardware guarantees no execution order and provides no global barrier between separate workgroups. Because workgroups shall not depend on sibling workgroups, a single-core GPU executes them a few at a time while a wide GPU runs dozens in parallel, using the exact same compiled kernel.

<figure>
<img src="figures/ch02_grid_hierarchy.svg" alt="Parallel execution hierarchy mapping 2D Grid and 64-thread workgroups onto 8-wide Mali, 16-wide Valhall, 32-wide Metal/CUDA, and 64-wide RDNA warps"/>
</figure>

## 2.2 Lockstep Execution: Warps and Branch Divergence

Fetching and decoding an independent instruction stream for every single thread would consume huge silicon area. GPUs eliminate that cost by grouping consecutive threads along the fastest-varying (`X`) axis into a fixed-width lockstep bundle called a **warp** (also named a **subgroup** in Vulkan, a **SIMD-group** in Metal, and a **wavefront** in AMD RDNA).

All lanes in a warp share **one program counter**. On each cycle, the core fetches one instruction and executes it across every lane simultaneously, each lane reading and writing its own private registers (`SIMT`: Single Instruction, Multiple Threads).

Because different vendors choose different warp widths (`8` on Mali Bifrost, `16` on Mali Valhall, `32` on Metal and CUDA, `64` on AMD RDNA), workgroup sizes should be multiples of `64` threads (`64 x 1` in 1D or `8 x 8` in 2D). Sixty-four is the smallest common multiple of `8`, `16`, `32`, and `64`, so a `64`-thread workgroup fills every architecture in Table 2-1 evenly with zero wasted lanes.

**Table 2-1. Architectural terminology and lockstep execution widths across major GPU families.**

| Concept | ARM Mali-G52 (Bifrost v7) | ARM Immortalis (Valhall / 5th Gen) | Apple / Intel Metal 3 | NVIDIA CUDA | `ironwooda` Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Compute core | Shader Core (`2EE`) | Shader Core (`16`-wide) | GPU Core / Subslice | Streaming Multiprocessor | `DeviceInfo::name` |
| Lockstep group | Warp (`8` lanes) | Warp (`16` lanes) | SIMD-group (`32` lanes) | Warp (`32` lanes) | `DeviceInfo::warp_size` |
| Cooperating block | Workgroup | Workgroup | Threadgroup | Thread Block | `Grid::threads` (`Dim3`) |
| Full dispatch | Compute Job | Compute Job | Dispatch Grid | Launch Grid | `Grid::blocks` (`Dim3`) |
| On-chip fast tile | Workgroup memory (L1/L2) | Workgroup memory | `threadgroup` SRAM | `__shared__` SRAM | `shared` / `threadgroup` |
| Host-GPU memory | Unified LPDDR4 (`mmap`) | Unified LPDDR5 | Unified Shared Buffer | Separate VRAM (`PCIe`) | `Buf<T>` / `Mat<T>` |

### Warp Divergence and Predication

Suppose half the lanes in a warp evaluate `true` on an `if (cond) { A } else { B }` statement and half evaluate `false`. Because the warp has only one program counter, it cannot take both paths at once. Instead, hardware uses a predicate bitmask: it disables the `false` lanes while running path `A`, then flips the mask to disable the `true` lanes while running path `B`. The warp finishes in the *sum* of both branch times rather than the maximum. High-throughput kernels therefore avoid divergent branches inside inner loops and use branchless conditional selection (`Expr::select`) for elementwise choices.

## 2.3 Two Hands-On Examples: Linear Algebra and Procedural Graphics

Before examining memory coalescing and Roofline bounds, two runnable `ironwooda` examples show how grids and threads map cleanly to linear algebra and computer graphics.

### Example 2-1. Batch 2D Geometric Rotation via Matrix Multiplication

Rotating `N` 2D vertices `(x, y)` counter-clockwise by angle \\(\theta\\) applies a `2 x 2` orthogonal rotation matrix to each point independently:

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}$$

Storing `N` vertices as the rows of an `N x 2` matrix `P` transforms all `N` points in one GPU matrix product `P * R^T`:

```rust
use std::f32::consts::FRAC_PI_2;
use ironwooda::matrix;

fn rotate_vertices_90_deg() {
    let points = matrix![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];

    let c = FRAC_PI_2.cos();
    let s = FRAC_PI_2.sin();
    let rot_t = matrix![
        [ c, s],
        [-s, c],
    ];

    let rotated = points.matmul(&rot_t);
    println!("Rotated vertices:\n{rotated}");
}
```

The same call `points.matmul(&rot_t)` scales from `4` vertices to `100,000` vertices without altering the Rust source.

### Example 2-2. 2D Procedural Graphics via a Signed Distance Field

In computer graphics and procedural shading, a **Signed Distance Field (`SDF`)** assigns every pixel `(col, row)` its Euclidean distance from a shape boundary: negative inside, zero on the edge, and positive outside. For a circle of radius \\(R\\) centered at \\((c_x, c_y)\\):

$$d(\text{col}, \text{row}) = \sqrt{(\text{col} - c_x)^2 + (\text{row} - c_y)^2} - R$$

`Matrix::tabulate_gpu` compiles a Rust `Expr` closure into a 2D compute kernel where every GPU thread evaluates one pixel coordinate `(row, col)` independently:

```rust
use ironwooda::{Expr, Matrix};

fn render_circle_sdf(width: usize, height: usize) -> Matrix {
    let cx = (width as f32) * 0.5;
    let cy = (height as f32) * 0.5;
    let radius = (width.min(height) as f32) * 0.32;

    Matrix::tabulate_gpu(height, width, |row, col| {
        let dx = col - cx;
        let dy = row - cy;
        let dist = (dx.square() + dy.square()).sqrt() - radius;

        (Expr::lit(1.0) - dist * 0.5).clamp(0.0, 1.0)
    })
}
```

On a `512 x 512` grid, `262,144` independent threads evaluate the distance equation concurrently across the GPU (or multi-core host CPU), replacing nested host loops with hardware coordinates.

## 2.4 Memory Coalescing and 64-Byte Cache Lines

DRAM controllers do not fetch single 4-byte floats one at a time; they move aligned chunks called **cache lines** (typically `64` bytes, holding `16` consecutive `f32` values). In row-major matrix storage, element `(row, col)` of an `M x N` `f32` matrix sits at byte offset `(row * N + col) * 4`.

Picture an 8-lane Mali warp (`lane = 0..7`) reading from a `1024 x 1024` matrix (`4,096` bytes per row):

- **Row-wise (coalesced) access:** Lane `k` reads `(row, base + k)` at byte offsets `0, 4, 8, 12, 16, 20, 24, 28`. All eight requests land inside a single `64`-byte cache line, so the Load/Store Unit (`LSU`) merges them into one memory transaction.
- **Column-wise (strided) access:** Lane `k` reads `(base + k, col)` at byte offsets `0, 4096, 8192, ..., 28672`. Every lane lands on a different `64`-byte cache line, forcing the controller to fetch `8 x 64 = 512` bytes just to deliver `32` useful bytes (`6.25%` efficiency, wasting `93.75%` of DRAM bandwidth).

Inner memory loops should therefore map the fastest-varying thread index (`gl_LocalInvocationID.x` / `col`) along the contiguous row-major column dimension.

## 2.5 The Roofline Model: Memory-Bound versus Compute-Bound

When a kernel runs below peak speed, two different physical walls could be stopping it: either DRAM cannot deliver bytes fast enough, or the arithmetic units are already busy every cycle. The **Roofline model** distinguishes the two walls with one ratio called **operational intensity** \\(I\\):

$$I = \frac{\text{Total FLOPs}}{\text{Bytes Transferred from DRAM}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

For hardware with peak arithmetic rate \\(P_{\text{peak}}\\) (`GFLOP/s`) and sustained DRAM bandwidth \\(B_{\text{peak}}\\) (`GB/s`), real performance \\(P(I)\\) cannot exceed either ceiling (Figure 2-2):

$$P(I) \le \min\left(P_{\text{peak}},\; B_{\text{peak}} \cdot I\right)$$

The two ceilings meet at the **ridge point** \\(I_{\text{ridge}} = P_{\text{peak}} / B_{\text{peak}}\\):

- **Memory-bandwidth bound (\\(I < I_{\text{ridge}}\\)):** ALUs wait on DRAM. Vector addition `c[i] = a[i] + b[i]` performs `1` FLOP while reading `8` bytes and writing `4` bytes (`I = 1 / 12 = 0.083` FLOP/byte). Speed improves only by cutting DRAM bytes through tiling, kernel fusion, or narrower formats (`FP16`).
- **Compute bound (\\(I \ge I_{\text{ridge}}\\)):** Operands arrive faster than ALUs retire instructions. Speed scales with FMA issue rate, vectorization (`vec4` / `half4`), and instruction-level parallelism.

<figure>
<img src="figures/ch02_roofline.svg" alt="Roofline model plotting Memory-Bandwidth Bound slope, ALU Compute Bound ceiling, and measured Mali-G52 GEMM operating points from 0.25 to 16.0 FLOP/Byte"/>
</figure>

### Operational Intensity Across Four GEMM Designs

Multiplying two `N x N` matrices requires `2 N^3` FLOPs over only `2 N^2` input numbers (`8 N^2` bytes in `f32`). In principle, every input float can be reused `N` times; in practice, how we structure memory access decides where on the Roofline the kernel lands:

1. **Direct streaming (`MatmulAlgo::Naive`, `I = 0.25` FLOP/byte):** Loads `a[row][k]` (`4` bytes) and `b[k][col]` (`4` bytes) from DRAM per `2` FLOPs. At `1024 x 1024`, Mali-G52 stalls at `1.07 GFLOP/s`, slower than one Cortex-A55 CPU core.
2. **`8 x 8` shared-memory tiling (`I = 2.0` FLOP/byte):** Loads `64` floats of `A` and `64` floats of `B` (`512` bytes) into shared memory per `1,024` FLOPs (`8x` less global traffic). Mali-G52 rises to `2.50 GFLOP/s`.
3. **`32 x 32` register tiling (`4 x 4` per thread, `I = 8.0` FLOP/byte):** Loads `2,048` bytes of `A` and `B` per `16,384` FLOPs accumulated in per-thread registers. Mali-G52 reaches `8.47 GFLOP/s`, and Intel Iris Plus reaches `264` to `345 GFLOP/s`.
4. **`32 x 32` register-tiled packed `f16x2` / `half4` (`I = 16.0` FLOP/byte):** Halves element width to `2` bytes (`1,024` bytes per `16,384` FLOPs) and engages dual-rate FP16 pipelines. Mali-G52 reaches `11.38 GFLOP/s`, and Intel Iris Plus reaches `484` to `591 GFLOP/s`.

<div class="callout summary">
<span class="label">Summary</span>

GPUs hide DRAM latency by keeping many lockstep warps resident in a large register file and switching between them in a single cycle. Selecting `64`-thread workgroups fills `8`-, `16`-, `32`-, and `64`-wide warps evenly; indexing contiguous columns along `X` coalesces `64`-byte cache lines; and raising operational intensity from `0.25` to `16.0` FLOP/byte moves dense linear algebra onto the arithmetic Roofline ceiling.

</div>
