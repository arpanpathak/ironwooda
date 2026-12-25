# 2. The Parallel Execution Model and Lockstep Silicon

<img class="plate" src="art/ch02-plate.svg" alt="Section 02: Execution Model, 8-wide lockstep warp lanes and Roofline performance ceiling">

If someone asks why a graphics processor can multiply two `1024 x 1024` matrices ten to fifty times faster than a CPU sitting on the exact same chip, the common answer ("a GPU has more cores") misses the deeper computer architecture story. Both chips are built from the same transistors on the same silicon budget. The real difference is **what those transistors buy**.

A general-purpose CPU core is designed to make *one* unpredictable sequential thread finish as quickly as possible. To hide the ~`80 ns` delay of fetching a byte from DRAM, a CPU spends most of its silicon area on giant private caches, deep branch predictors, instruction-reordering buffers, and register renaming hardware. Very little of the die is actual arithmetic circuits.

A GPU makes the opposite bargain. Workloads such as shading pixels, transforming 3D meshes, filtering audio, and multiplying neural-network weight matrices perform the *same* arithmetic across thousands or millions of independent elements. Instead of spending silicon to make one thread fast, a GPU strips away speculative branch predictors and giant caches and packs the die with **wide banks of arithmetic units (ALUs) and huge register files**. When one group of threads stalls waiting for DRAM, the GPU scheduler switches to another ready group of threads in a single clock cycle, keeping the arithmetic pipelines busy.

This is the fundamental mental model of GPU computing: **CPUs minimize latency for one thread; GPUs maximize aggregate throughput across thousands of threads.**

## 2.1 Organizing Parallel Work: Threads, Workgroups, and Grids

A programmer writing a parallel algorithm should not have to rewrite the code every time hardware gains more cores. Whether a kernel runs on a single-core Mali-G52 (Orange Pi 3B), a 64-EU Intel Iris Plus (MacBook), or a 132-SM datacenter GPU, the code expresses the *geometry of the problem* using a three-level hierarchy (Figure 2-1):

1. **Thread (Invocation):** The smallest unit of work. Every thread runs the same kernel function, distinguished only by its unique coordinate (`tid` in 1D, or `(col, row)` in 2D) and its own private registers. In a 2D image shader, one thread typically computes one pixel; in matrix multiplication, one thread computes one output cell (or a small tile of cells).
2. **Workgroup (Thread Block):** A bounded 1D, 2D, or 3D team of threads (for example, `64` threads arranged as `8 x 8`) that the hardware schedules *together* onto a single shader core. Because every thread in a workgroup lives on the same core at the same time, they can exchange data through fast on-chip **workgroup memory** (`shared` in GLSL, `threadgroup` in Metal) and wait for one another at an explicit synchronization checkpoint (`barrier()`).
3. **Grid (Dispatch Domain):** The full array of independent workgroups needed to cover the dataset. For instance, covering a `512 x 512` image with `8 x 8` workgroups launches a `64 x 64` grid (`4,096` workgroups, `262,144` threads). For portability, hardware makes **zero guarantee** about the order in which different workgroups run. A single-core GPU executes those `4,096` workgroups a few at a time; a wide GPU runs dozens simultaneously. Neither requires changing a line of code.

<figure>
<img src="figures/ch02_grid_hierarchy.svg" alt="Parallel execution hierarchy mapping 2D Grid and 64-thread workgroups onto 8-wide Mali, 16-wide Valhall, 32-wide Metal/CUDA, and 64-wide RDNA warps"/>
</figure>

## 2.2 Lockstep Execution: Warps, Wavefronts, and SIMD-Groups

To keep instruction-fetch hardware tiny, a GPU does not decode a separate instruction stream for each individual thread. Instead, hardware bundles consecutive threads along the fastest-varying (`X`) dimension into a fixed-width lockstep unit called a **warp** (also named a **SIMD-group** in Metal, a **subgroup** in Vulkan, or a **wavefront** in AMD RDNA).

All threads inside a warp share **one program counter**. On every clock tick, the shader core fetches a single instruction (for example, `fadd r2, r0, r1`) and executes it simultaneously across all lanes of the warp, each lane using its own private registers. This model is called **SIMT** (Single Instruction, Multiple Threads).

**Table 2-1. Parallel execution vocabulary and hardware warp widths across major GPU families.**

| Concept | ARM Mali-G52 (Bifrost v7) | ARM Immortalis (Valhall) | Apple / Intel Metal 3 | NVIDIA CUDA | `ironwooda` Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Compute core | Shader Core (`2EE`) | Shader Core (`16`-wide) | GPU Core / Subslice | Streaming Multiprocessor | `DeviceInfo::name` |
| Lockstep group | Warp (`8` lanes) | Warp (`16` lanes) | SIMD-group (`32` lanes) | Warp (`32` lanes) | `DeviceInfo::warp_size` |
| Cooperating block | Workgroup | Workgroup | Threadgroup | Thread Block | `Grid::threads` (`Dim3`) |
| Full dispatch | Compute Job | Compute Job | Dispatch Grid | Launch Grid | `Grid::blocks` (`Dim3`) |
| On-chip fast tile | Workgroup memory | Workgroup memory | `threadgroup` SRAM | `__shared__` SRAM | `shared` / `threadgroup` |
| Host-GPU memory | Unified LPDDR4 | Unified LPDDR5 | Unified Shared Buffer | Separate VRAM (`PCIe`) | `Buf<T>` / `Mat<T>` |

Why does `ironwooda` default to `64` threads per workgroup (`DEFAULT_WORKGROUP_1D = 64` and `8 x 8 = 64` in 2D)? Check the warp widths in Table 2-1: `8`, `16`, `32`, and `64` (AMD RDNA). The number `64` is the smallest common multiple of all four. Launching `64`-thread workgroups fills `8` Mali warps, `4` Valhall warps, `2` Metal/CUDA SIMD-groups, or `1` AMD wavefront with zero idle trailing lanes on any vendor's silicon.

### What Happens at an `if` Statement: Warp Divergence

What if half the threads in a lockstep warp take the `then` branch of an `if` statement and the other half take the `else` branch? Because the warp has only one program counter, it cannot jump to two addresses at once. Hardware handles this via **predication**:

1. The warp masks off the `false` lanes and executes the `then` branch for the `true` lanes.
2. The warp flips the mask and executes the `else` branch for the `false` lanes.
3. Both sides reconverge after the `if`.

Notice the performance consequence: when threads inside the *same* warp diverge, total execution time equals the **sum** of both branches rather than one branch. Conversely, if every thread in a warp agrees on the branch condition (for example, an interior bounds check `row < height` where all 8 lanes are inside the matrix), zero divergence occurs. This is also why `Expr::select` lowers to branchless conditional selection rather than nested control flow.

## 2.3 Two Hands-On Examples: Linear Algebra and Procedural Graphics

Before examining cache lines and Roofline bounds, let us ground the grid-and-thread model in two concrete problems that run directly on `ironwooda`: transforming geometric points with linear algebra, and synthesizing a 2D procedural graphic on the GPU.

### Example A: Linear Algebra (Rotating 2D Geometry on the GPU)

In computer graphics, robotics, and physics simulations, rotating a cloud of `N` 2D points `(x, y)` by angle \\(\theta\\) applies a `2 x 2` rotation matrix to every point independently:

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}$$

If we pack `N` points as the rows of an `N x 2` matrix `P`, rotating all `N` points at once becomes a single matrix product `P * R^T` on the GPU:

```rust
use std::f32::consts::FRAC_PI_2;
use ironwooda::matrix;

fn rotate_points_90_degrees() {
    // Four 2D vertices forming a unit square: (0,0), (1,0), (1,1), (0,1).
    let points = matrix![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];

    // Transpose of the 90-degree counter-clockwise rotation matrix.
    let c = FRAC_PI_2.cos();
    let s = FRAC_PI_2.sin();
    let rot_t = matrix![
        [ c, s],
        [-s, c],
    ];

    // Every vertex transforms in parallel on the active GPU (or CPU fallback).
    let rotated = points.matmul(&rot_t);
    println!("Rotated vertices:\n{rotated}");
}
```

At `4` points this is an easy sanity check; at `100,000` vertices in a 3D mesh, the exact same `points.matmul(&rot_t)` dispatches thousands of parallel threads across the GPU without changing a line of Rust.

### Example B: Computer Graphics (A Procedural Signed-Distance Field on the GPU)

Every pixel on a screen can be computed as an independent mathematical function of its `(row, col)` coordinates. In computer graphics and generative art, a **Signed Distance Field (`SDF`)** assigns each pixel its distance to the boundary of a shape: negative inside the shape, zero on the edge, and positive outside.

For a circle of radius \\(R\\) centered at \\((c_x, c_y)\\), the signed distance at pixel `(col, row)` is:

$$d(\text{col}, \text{row}) = \sqrt{(\text{col} - c_x)^2 + (\text{row} - c_y)^2} - R$$

With `Matrix::tabulate_gpu`, we express that exact equation as a pure Rust `Expr` closure. Ironwooda compiles it into a 2D GPU compute kernel where each thread owns one `(col, row)` pixel:

```rust
use ironwooda::{Expr, Matrix};

fn render_soft_circle_sdf(width: usize, height: usize) -> Matrix {
    let cx = (width as f32) * 0.5;
    let cy = (height as f32) * 0.5;
    let radius = (width.min(height) as f32) * 0.32;

    // Each GPU thread evaluates one pixel coordinate (row, col) in parallel.
    Matrix::tabulate_gpu(height, width, |row, col| {
        let dx = col - cx;
        let dy = row - cy;
        let dist = (dx.square() + dy.square()).sqrt() - radius;

        // Convert signed distance into a smooth [0.0, 1.0] pixel brightness:
        // 1.0 inside the circle, smoothly anti-aliased across a 2-pixel edge.
        let shade = (Expr::lit(1.0) - dist * 0.5).clamp(0.0, 1.0);
        shade
    })
}
```

Notice what happens here from a computer science perspective: there is no `for row in 0..height { for col in 0..width { ... } }` loop in our code. The hardware grid *is* the loop. On a `512 x 512` canvas, `262,144` threads execute the exact same signed-distance formula concurrently across Mali, Metal, or multi-core CPU, and the host CPU can immediately save the resulting `Matrix` as a grayscale image or feed it into further image-processing kernels.

## 2.4 Memory Coalescing and 64-Byte Cache Lines

Once thousands of threads run concurrently, the next question is how fast DRAM can feed them. DRAM controllers do not read individual 4-byte floats one at a time; they fetch aligned chunks called **cache lines** (typically `64` bytes, or `16` consecutive `f32` values).

Consider a 2D matrix stored in standard **row-major** layout, where row `r` and column `c` lives at flat index `r * N + c`. Suppose an 8-lane Mali warp (`lane 0` through `lane 7`) executes a load instruction simultaneously:

- **Coalesced (Row-Wise) Access:** Lane `k` reads `matrix[row * N + (base + k)]`. All eight lanes ask for contiguous addresses spanning `32` bytes (`base` through `base + 7`). The Load/Store Unit (`LSU`) merges all eight requests into **one** `64`-byte memory transaction. Every transferred byte is useful.
- **Strided (Column-Wise) Access:** Lane `k` reads `matrix[(base + k) * N + col]`. When `N = 1024`, adjacent lanes are separated by `4,096` bytes across eight completely different cache lines. The memory controller must fetch **`8 x 64 = 512` bytes** just to deliver `32` bytes of useful floats, throwing away **`93.75%`** of available memory bandwidth.

The practical rule is simple and universal: **map the fastest-varying thread index (`gl_LocalInvocationID.x` / `col`) to the contiguous inner dimension of row-major arrays.**

## 2.5 The Roofline Performance Model

Suppose a kernel runs slower than expected. Should the engineer simplify the arithmetic, or redesign the memory access pattern? Guessing wastes days. The **Roofline model** (Williams, Waterman, and Patterson) answers that question with two lines on a single chart (Figure 2-2).

Define **operational intensity** \\(I\\) as the ratio of useful floating-point work to bytes moved from main memory:

$$I = \frac{\text{Total FLOPs}}{\text{Bytes Transferred from DRAM}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

Every processor has two hard physical ceilings:

1. Its peak arithmetic rate \\(P_{\text{peak}}\\) (measured in `GFLOP/s`), determined by ALU count and clock frequency.
2. Its sustained DRAM bandwidth \\(B_{\text{peak}}\\) (measured in `GB/s`), determined by the memory bus.

Even with infinite ALUs, a kernel cannot execute faster than memory delivers operands (`B_peak * I`). Even with infinite memory bandwidth, it cannot execute faster than its ALUs retire instructions (`P_peak`). Real performance \\(P(I)\\) therefore sits under both roofs:

$$P(I) \le \min\left(P_{\text{peak}},\; B_{\text{peak}} \cdot I\right)$$

The two ceilings intersect at the **ridge point** \\(I_{\text{ridge}} = P_{\text{peak}} / B_{\text{peak}}\\):

- **Left of the ridge (\\(I < I_{\text{ridge}}\\)): Memory-bandwidth bound.** Arithmetic units sit idle waiting on DRAM. A vector addition `c[i] = a[i] + b[i]` performs `1` FLOP while reading `8` bytes (`a[i]`, `b[i]`) and writing `4` bytes (`c[i]`): \\(I = 1 / 12 \approx 0.083\\) FLOPs/byte. No amount of ALU optimization speeds it up; only reducing DRAM traffic (for instance, fusing five vector operations into one `Pipe` pass) helps.
- **Right of the ridge (\\(I \ge I_{\text{ridge}}\\)): Compute bound.** Operands arrive faster than ALUs consume them. Here, vectorization (`vec4` / `half4`), fused multiply-add (`fma`), and dual-rate FP16 pipelines raise throughput directly.

<figure>
<img src="figures/ch02_roofline.svg" alt="Roofline model plotting Memory-Bandwidth Bound slope, ALU Compute Bound ceiling, and measured Mali-G52 GEMM operating points from 0.25 to 16.0 FLOP/Byte"/>
</figure>

### Watching Matrix Multiplication Climb the Roofline

Dense matrix multiplication \\(C = A \times B\\) for \\(N \times N\\) matrices requires \\(2N^3\\) FLOPs (`N` multiplications and `N` additions for each of `N^2` outputs), yet reads only \\(2N^2\\) input elements (`8N^2` bytes in `f32`). In principle, operational intensity can grow as large as \\(O(N)\\), which means matrix multiplication *ought* to be compute-bound. Whether it actually becomes compute-bound depends entirely on how we write the kernel:

1. **Direct streaming (`MatmulAlgo::Naive`, `I = 0.25` FLOPs/byte):** Each inner step loads `a[row][k]` (`4 B`) and `b[k][col]` (`4 B`) from DRAM to do `2` FLOPs (`2 / 8 = 0.25`). At `1024 x 1024`, Mali-G52 stalls at `1.07 GFLOP/s`, slower than one Cortex-A55 CPU core.
2. **`8 x 8` shared-memory tiling (`I = 2.0` FLOPs/byte):** Loading `8 x 8` blocks of `A` and `B` (`512` bytes total) into on-chip workgroup memory lets the workgroup perform `8 x 8 x 8 x 2 = 1,024` FLOPs before returning to DRAM (`1024 / 512 = 2.0`). Mali-G52 rises to `2.50 GFLOP/s`.
3. **`32 x 32` register tiling (`4 x 4` per thread, `I = 8.0` FLOPs/byte):** Each thread accumulates `16` outputs in registers from `32 x 8` and `8 x 32` tiles (`2,048` bytes loaded for `16,384` FLOPs). Mali-G52 jumps to `8.47 GFLOP/s`, and Intel Iris Plus jumps to `264–345 GFLOP/s`.
4. **Packed `f16x2` / `half4` register tiling (`I = 16.0` FLOPs/byte):** Halving element width to `2` bytes cuts tile traffic to `1,024` bytes for the same `16,384` FLOPs while engaging dual-rate FP16 pipelines. Mali-G52 reaches `11.38 GFLOP/s`, and Intel Iris Plus reaches `414–591 GFLOP/s`.

In Chapter 5, we derive the exact index math and register layout behind all four tiers. First, in Chapters 3 and 4, we examine how commands reach the GPU through the operating system kernel and how `ironwooda` structures its compiler and runtime.

<div class="callout summary">
<span class="label">Key Takeaways</span>

GPUs trade single-thread speculative hardware for wide lockstep SIMT lanes organized into threads, workgroups, and grids. Choosing `64`-thread workgroups fills warps cleanly across Mali, Metal, CUDA, and AMD; indexing contiguous columns along `X` coalesces `64`-byte cache lines; and the Roofline model separates memory-bound kernels from compute-bound kernels with exact arithmetic rather than guesswork.

</div>
