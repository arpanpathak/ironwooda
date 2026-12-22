# 2. The Parallel Execution Model and Lockstep Silicon

<img class="plate" src="art/ch02-plate.svg" alt="Chapter 02: Execution Model, 8-wide lockstep warp lanes and Roofline performance ceiling">

General-purpose CPU cores devote most of their silicon area and power budget to minimizing the latency of a single sequential instruction stream: deep out-of-order reorder buffers, speculative branch predictors, and large private caches. Graphics processors make the opposite architectural trade-off. They strip away speculative control logic and reinvest that transistor budget into wide arithmetic pipelines and large register files designed to maximize aggregate throughput across thousands of independent data elements.

This chapter derives the hierarchical GPU execution model (grids, workgroups, warps, and threads), compares lockstep hardware widths across ARM Mali, Apple Metal, NVIDIA CUDA, and AMD RDNA architectures, and establishes the Roofline performance model that dictates every optimization applied in later chapters.

## 2.1 The Three-Level Launch Hierarchy

To remain portable across devices whose shader-core counts differ by two orders of magnitude, compute APIs decouple logical problem geometry from physical core topology using a three-level hierarchy (Figure 2-1):

1. **Thread (Invocation):** The finest unit of computation. Each thread receives a unique coordinate (`gl_GlobalInvocationID` in GLSL; `thread_position_in_grid` in MSL; `blockIdx * blockDim + threadIdx` in CUDA) and holds private scalar or vector registers for its lifetime.
2. **Workgroup (Thread Block):** A bounded 1D, 2D, or 3D tile of cooperating threads scheduled atomically onto a single shader core. Threads inside one workgroup share low-latency on-chip workgroup memory (`shared` in GLSL; `threadgroup` in MSL) and coordinate memory visibility through explicit execution barriers (`barrier()` / `threadgroup_barrier()`).
3. **Grid (NDRange):** The complete collection of independent workgroups covering the problem domain. Hardware provides no execution-order guarantee and no global barrier between distinct workgroups. Because workgroups cannot depend on sibling workgroups, the hardware scheduler dispatches them onto `1` shader core (Orange Pi 3B Mali-G52), `48` execution units (Intel Iris Plus), or `132` streaming multiprocessors (datacenter GPU) without recompiling the algorithm.

<figure>
<img src="figures/ch02_grid_hierarchy.svg" alt="Parallel execution hierarchy mapping 2D Grid and 64-thread workgroups onto 8-wide Mali, 16-wide Valhall, 32-wide Metal/CUDA, and 64-wide RDNA warps"/>
</figure>

## 2.2 Lockstep Execution and Cross-Architecture Warp Widths

Hardware never fetches and decodes a separate instruction stream for each individual thread. Instead, the shader core groups consecutive threads along the fastest-varying (`X`) dimension into a fixed-width **warp** (called a **subgroup** in Vulkan/OpenCL, a **SIMD-group** in Metal, and a **wavefront** in AMD RDNA). Every active lane in a warp shares one program counter and executes the identical arithmetic or memory opcode in lockstep across private per-lane registers (`SIMT`: Single Instruction, Multiple Threads).

**Table 2-1. Architectural vocabulary and lockstep execution widths across major GPU families.**

| Concept | ARM Mali-G52 (Bifrost v7) | ARM Immortalis (Valhall / 5th Gen) | Apple / Intel Metal 3 | NVIDIA CUDA | `ironwooda` Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Compute core | Shader Core (`2EE`) | Shader Core (`16`-wide) | GPU Core / Subslice | Streaming Multiprocessor | `DeviceInfo::name` |
| Lockstep group | Warp (`8` lanes) | Warp (`16` lanes) | SIMD-group (`32` lanes) | Warp (`32` lanes) | `DeviceInfo::warp_size` |
| Cooperating block | Workgroup | Workgroup | Threadgroup | Thread Block | `Grid::threads` (`Dim3`) |
| Full dispatch | Compute Job | Compute Job | Dispatch Grid | Launch Grid | `Grid::blocks` (`Dim3`) |
| On-chip fast tile | Workgroup memory (L1/L2) | Workgroup memory | `threadgroup` SRAM | `__shared__` SRAM | `shared` / `threadgroup` |
| Host-GPU memory | Unified LPDDR4 (`mmap`) | Unified LPDDR5 | Unified Shared Buffer | Separate VRAM (`PCIe`) | `Buf<T>` / `Mat<T>` |

Selecting a workgroup size of `64` threads (`8 x 8` in 2D or `64 x 1` in 1D) is an exact integer multiple of `8`, `16`, `32`, and `64`. A `64`-thread workgroup therefore achieves `100%` active warp occupancy with zero wasted trailing lanes across every architecture listed in Table 2-1.

### Control-Flow Divergence and Predication

When threads inside the same warp take opposite sides of a conditional branch (`if (condition) { A } else { B }`), the hardware cannot advance two separate program counters simultaneously. Instead, the warp serializes both paths using an execution predicate mask: lanes evaluating `true` execute path `A` while `false` lanes are masked off, and then the mask inverts so `false` lanes execute path `B`. Total execution time equals the sum of both branches rather than the maximum. High-throughput kernels therefore keep inner arithmetic loops branch-free (as in Ironwooda's aligned `32 x 32` register-tiled GEMM) and reserve bounds checks for outer prologue or epilogue edges.

## 2.3 Memory Coalescing and 64-Byte Cache Lines

DRAM controllers transfer bytes in burst-aligned cache lines (typically `64` bytes on ARM Mali and desktop GPUs). When consecutive lanes in a warp (`lane 0`, `lane 1`, ..., `lane 7`) issue loads to contiguous `f32` addresses (`base + 0`, `base + 4`, ..., `base + 28`), the Load/Store Unit (`LSU`) **coalesces** all eight lane requests into a single `32`-byte or `64`-byte cache-line transaction.

Conversely, strided column reads (such as `b[k * N + col]` when `col` is fixed across lanes or when adjacent lanes access elements separated by `N` floats) scatter each lane onto a separate cache line. Even though each lane consumes only `4` bytes, the memory controller must fetch up to `8` full `64`-byte lines (`512` bytes transferred to consume `32` useful bytes, wasting `93.75%` of DRAM bandwidth). Structuring inner loops so that `gl_LocalInvocationID.x` always indexes the contiguous row-major column dimension ensures every load and store coalesces into wide burst transactions.

## 2.4 The Roofline Performance Model

To predict whether a kernel is limited by DRAM bandwidth or by arithmetic execution units, systems engineers compute the kernel's **operational intensity** \\(I\\), defined as floating-point operations executed per byte moved from main memory:

$$I = \frac{\text{Total FLOPs}}{\text{Bytes Transferred from DRAM}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

For a processor with peak arithmetic throughput \\(P_{\text{peak}}\\) (`GFLOP/s`) and sustained memory bandwidth \\(B_{\text{peak}}\\) (`GB/s`), achievable performance \\(P(I)\\) is bounded above by two straight lines meeting at the **ridge point** \\(I_{\text{ridge}} = P_{\text{peak}} / B_{\text{peak}}\\):

$$P(I) \le \min\left(P_{\text{peak}},\; B_{\text{peak}} \cdot I\right)$$

- **Memory-bandwidth bound (\\(I < I_{\text{ridge}}\\)):** Arithmetic pipelines stall waiting on DRAM cache misses. Increasing clock frequency or adding ALUs yields almost no speedup until memory traffic is reduced through caching, tiling, or narrower data types (`FP16`).
- **Compute bound (\\(I \ge I_{\text{ridge}}\\)):** Memory requests complete faster than arithmetic units retire FMAs. Performance scales directly with ALU issue rate, vectorization (`vec4` / `half4`), and instruction-level parallelism.

<figure>
<img src="figures/ch02_roofline.svg" alt="Roofline model plotting Memory-Bandwidth Bound slope, ALU Compute Bound ceiling, and measured Mali-G52 GEMM operating points from 0.25 to 16.0 FLOP/Byte"/>
</figure>

### Operational Intensity Across Four GEMM Designs

Consider dense matrix multiplication \\(C = A \times B\\) for square \\(N \times N\\) matrices (`2N^3` total FLOPs):

1. **Naive `f32` (`I = 0.25` FLOPs/byte):** Each inner-loop iteration loads `a[row][k]` (`4` bytes) and `b[k][col]` (`4` bytes) from global memory to perform `2` FLOPs (one multiply and one add): \\(2 / 8 = 0.25\\) FLOPs/byte. At `1024 x 1024`, Mali-G52 stalls at `1.05 GFLOP/s` (`2040.41 ms`), slower than a single Cortex-A55 CPU core.
2. **`8 x 8` Shared-Memory Tiled `f32` (`I = 2.0` FLOPs/byte):** Each `8 x 8` workgroup loads `64` floats of `A` and `64` floats of `B` (`512` bytes) into shared memory and performs `8 x 8 x 8 x 2 = 1024` FLOPs before reloading: \\(1024 / 512 = 2.0\\) FLOPs/byte (`8x` less global traffic). Mali-G52 rises to `2.51 GFLOP/s`, still bottlenecked by frequent `barrier()` synchronization and shared-memory read latency.
3. **`32 x 32` Register-Tiled `4 x 4` `f32` (`I = 8.0` FLOPs/byte):** Each `8 x 8` workgroup loads a `32 x 8` strip of `A` (`1024` bytes) and an `8 x 32` strip of `B` (`1024` bytes) via vectorized `vec4` loads (`2048` bytes total) and computes `32 x 32 x 8 x 2 = 16,384` FLOPs across per-thread register accumulators: \\(16384 / 2048 = 8.0\\) FLOPs/byte. Mali-G52 jumps to `7.94 GFLOP/s` (`7.22x` vs. 1-core CPU).
4. **`32 x 32` Register-Tiled Packed `f16x2` (`I = 16.0` FLOPs/byte):** Halving element width from `4` bytes to `2` bytes cuts tile loads to `1024` bytes for the same `16,384` FLOPs (\\(16.0\\) FLOPs/byte) while activating dual-rate FP16 execution paths. Mali-G52 reaches `11.44 GFLOP/s` (`10.40x` vs. 1-core CPU, `2.97x` vs. 4-core CPU), and Intel Iris Plus Metal 3 reaches `591.44 GFLOP/s` (`126.79x` vs. 1-core CPU, `55.12x` vs. 8-core CPU).

<div class="callout summary">
<span class="label">Chapter summary</span>

GPUs convert silicon area into lockstep SIMT throughput organized into grids, workgroups, and fixed-width warps (`8`, `16`, `32`, or `64` lanes). Because DRAM latency is orders of magnitude slower than register FMA latency, the Roofline model shows why raising operational intensity from `0.25` to `16.0` FLOPs/byte via register tiling and FP16 packing produces an order-of-magnitude speedup on identical silicon.

</div>
