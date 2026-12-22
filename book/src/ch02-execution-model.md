# 2. The Parallel Execution Model and Lockstep Silicon

<img class="plate" src="art/ch02-plate.svg" alt="Section 02: Execution Model, 8-wide lockstep warp lanes and Roofline performance ceiling">

General-purpose CPU cores devote most of their silicon area and power budget to minimizing single-thread latency through deep out-of-order reorder buffers, speculative branch predictors, and large private caches. Graphics processors allocate transistor area to wide arithmetic pipelines and large register files optimized for aggregate throughput across thousands of independent elements.

## 2.1 Three-Level Launch Hierarchy

Logical problem geometry is separated from physical shader-core counts through a three-level execution hierarchy (Figure 2-1):

1. **Thread (Invocation):** The atomic unit of execution. Each thread receives a unique coordinate (`gl_GlobalInvocationID` in GLSL; `thread_position_in_grid` in MSL; `blockIdx * blockDim + threadIdx` in CUDA) and holds private scalar or vector registers for its lifetime.
2. **Workgroup (Thread Block):** A bounded 1D, 2D, or 3D tile of cooperating threads scheduled atomically onto a single shader core. Threads within one workgroup share low-latency workgroup memory (`shared` in GLSL; `threadgroup` in MSL) and synchronize memory visibility through explicit execution barriers (`barrier()` / `threadgroup_barrier()`).
3. **Grid (NDRange):** The complete collection of independent workgroups covering the problem domain. Hardware provides no execution-order guarantee and no global barrier between distinct workgroups. Because workgroups shall not depend on sibling workgroups, the hardware scheduler dispatches them onto `1` shader core (Orange Pi 3B Mali-G52), `64` execution units (Intel Iris Plus), or `132` streaming multiprocessors without kernel recompilation.

<figure>
<img src="figures/ch02_grid_hierarchy.svg" alt="Parallel execution hierarchy mapping 2D Grid and 64-thread workgroups onto 8-wide Mali, 16-wide Valhall, 32-wide Metal/CUDA, and 64-wide RDNA warps"/>
</figure>

## 2.2 Lockstep Execution and Cross-Architecture Warp Widths

Shader cores do not fetch and decode an independent instruction stream per thread. Hardware groups consecutive threads along the fastest-varying (`X`) axis into a fixed-width **warp** (termed a **subgroup** in Vulkan/OpenCL, a **SIMD-group** in Metal, and a **wavefront** in AMD RDNA). Active lanes within a warp share one program counter and execute identical arithmetic or memory opcodes in lockstep across per-lane registers (`SIMT`: Single Instruction, Multiple Threads).

**Table 2-1. Architectural terminology and lockstep execution widths across major GPU families.**

| Concept | ARM Mali-G52 (Bifrost v7) | ARM Immortalis (Valhall / 5th Gen) | Apple / Intel Metal 3 | NVIDIA CUDA | `ironwooda` Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Compute core | Shader Core (`2EE`) | Shader Core (`16`-wide) | GPU Core / Subslice | Streaming Multiprocessor | `DeviceInfo::name` |
| Lockstep group | Warp (`8` lanes) | Warp (`16` lanes) | SIMD-group (`32` lanes) | Warp (`32` lanes) | `DeviceInfo::warp_size` |
| Cooperating block | Workgroup | Workgroup | Threadgroup | Thread Block | `Grid::threads` (`Dim3`) |
| Full dispatch | Compute Job | Compute Job | Dispatch Grid | Launch Grid | `Grid::blocks` (`Dim3`) |
| On-chip fast tile | Workgroup memory (L1/L2) | Workgroup memory | `threadgroup` SRAM | `__shared__` SRAM | `shared` / `threadgroup` |
| Host-GPU memory | Unified LPDDR4 (`mmap`) | Unified LPDDR5 | Unified Shared Buffer | Separate VRAM (`PCIe`) | `Buf<T>` / `Mat<T>` |

Workgroup sizes should be selected as multiples of `64` threads (`8 x 8` in 2D or `64 x 1` in 1D). Because `64` is an exact integer multiple of `8`, `16`, `32`, and `64`, a `64`-thread workgroup achieves `100%` active warp occupancy with zero unused trailing lanes across every architecture in Table 2-1.

### Control-Flow Divergence and Predication

When threads within one warp evaluate opposite sides of a conditional branch (`if (condition) { A } else { B }`), hardware serializes both paths using an execution predicate mask: lanes evaluating `true` execute path `A` while `false` lanes are masked off, and then the mask inverts so `false` lanes execute path `B`. Execution time equals the sum of both paths rather than the maximum. High-throughput kernels should therefore keep inner arithmetic loops branch-free (as in the aligned `32 x 32` register-tiled GEMM) and restrict bounds checks to outer edges.

## 2.3 Memory Coalescing and 64-Byte Cache Lines

DRAM controllers transfer data in burst-aligned cache lines (typically `64` bytes on ARM Mali and desktop GPUs). When consecutive lanes in a warp (`lane 0` through `lane 7`) issue loads to contiguous `f32` addresses (`base + 0` through `base + 28`), the Load/Store Unit (`LSU`) **coalesces** all eight lane requests into one `32`-byte or `64`-byte cache-line transaction.

Conversely, strided column accesses scatter adjacent lanes across separate cache lines. Even though each lane consumes `4` bytes, the memory controller fetches up to `8` full `64`-byte lines (`512` bytes transferred to consume `32` useful bytes, wasting `93.75%` of DRAM bandwidth). Inner memory loops should index the contiguous row-major column dimension with `gl_LocalInvocationID.x` so every load and store coalesces into wide burst transactions.

## 2.4 Roofline Performance Model

To determine whether a kernel is constrained by DRAM bandwidth or arithmetic pipelines, operational intensity \\(I\\) is defined as floating-point operations executed per byte transferred from main memory:

$$I = \frac{\text{Total FLOPs}}{\text{Bytes Transferred from DRAM}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

For a processor with peak arithmetic throughput \\(P_{\text{peak}}\\) (`GFLOP/s`) and sustained memory bandwidth \\(B_{\text{peak}}\\) (`GB/s`), achievable performance \\(P(I)\\) is bounded by two intersecting asymptotes meeting at the **ridge point** \\(I_{\text{ridge}} = P_{\text{peak}} / B_{\text{peak}}\\):

$$P(I) \le \min\left(P_{\text{peak}},\; B_{\text{peak}} \cdot I\right)$$

- **Memory-bandwidth bound (\\(I < I_{\text{ridge}}\\)):** Arithmetic pipelines stall waiting on DRAM cache misses. Increasing clock rate or adding ALUs produces minimal speedup until memory traffic is reduced through caching, tiling, or narrower element types (`FP16`).
- **Compute bound (\\(I \ge I_{\text{ridge}}\\)):** Memory requests complete faster than arithmetic units retire FMAs. Performance scales directly with ALU issue rate, vectorization (`vec4` / `half4`), and instruction-level parallelism.

<figure>
<img src="figures/ch02_roofline.svg" alt="Roofline model plotting Memory-Bandwidth Bound slope, ALU Compute Bound ceiling, and measured Mali-G52 GEMM operating points from 0.25 to 16.0 FLOP/Byte"/>
</figure>

### Operational Intensity Across Four GEMM Designs

Dense matrix multiplication \\(C = A \times B\\) for square \\(N \times N\\) matrices requires `2N^3` floating-point operations:

1. **Naive `f32` (`I = 0.25` FLOPs/byte):** Each inner-loop step loads `a[row][k]` (`4` bytes) and `b[k][col]` (`4` bytes) from global memory for `2` FLOPs: \\(2 / 8 = 0.25\\) FLOPs/byte. At `1024 x 1024`, Mali-G52 stalls at `1.07 GFLOP/s`, slower than one Cortex-A55 CPU core.
2. **`8 x 8` Shared-Memory Tiled `f32` (`I = 2.0` FLOPs/byte):** Each `8 x 8` workgroup loads `64` floats of `A` and `64` floats of `B` (`512` bytes) into shared memory and performs `8 x 8 x 8 x 2 = 1024` FLOPs before reloading: \\(1024 / 512 = 2.0\\) FLOPs/byte (`8x` lower global traffic). Mali-G52 reaches `2.50 GFLOP/s`, remaining constrained by frequent `barrier()` synchronization and shared-memory read latency.
3. **`32 x 32` Register-Tiled `4 x 4` `f32` (`I = 8.0` FLOPs/byte):** Each `8 x 8` workgroup loads a `32 x 8` strip of `A` (`1024` bytes) and an `8 x 32` strip of `B` (`1024` bytes) via vectorized `vec4` loads (`2048` bytes total) and evaluates `32 x 32 x 8 x 2 = 16,384` FLOPs across per-thread register accumulators: \\(16384 / 2048 = 8.0\\) FLOPs/byte. Mali-G52 reaches `8.47 GFLOP/s` (`7.74x` vs. 1-core CPU).
4. **`32 x 32` Register-Tiled Packed `f16x2` (`I = 16.0` FLOPs/byte):** Halving element width from `4` bytes to `2` bytes cuts tile loads to `1024` bytes for `16,384` FLOPs (\\(16.0\\) FLOPs/byte) while activating dual-rate FP16 execution paths. Mali-G52 reaches `11.38 GFLOP/s` (`10.41x` vs. 1-core CPU, `2.79x` vs. 4-core CPU), and Intel Iris Plus Metal 3 reaches `496 - 591 GFLOP/s`.

<div class="callout summary">
<span class="label">Summary</span>

GPUs convert transistor area into lockstep SIMT throughput organized into grids, workgroups, and fixed-width warps (`8`, `16`, `32`, or `64` lanes). Because DRAM latency exceeds register FMA latency by two orders of magnitude, raising operational intensity from `0.25` to `16.0` FLOPs/byte through register tiling and FP16 packing yields an order-of-magnitude speedup on identical silicon.

</div>
