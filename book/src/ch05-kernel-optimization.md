# 5. High-Performance Kernels: Tiling, Register Blocking, and FP16 Packing

<img class="plate" src="art/ch05-plate.svg" alt="Section 05: Kernel Tuning, 32x32 shared workgroup tiles, 4x4 register micro-tile, and packed FP16 throughput">

Why does the exact same matrix multiplication (`1024 x 1024`) take `1,998 ms` on an Orange Pi 3B Mali-G52 in one kernel and `189 ms` in another, or drop from `84 ms` down to `4.4 ms` on an Intel Iris Plus MacBook? Nothing about the silicon changed. No overclocking occurred, no extra cores were enabled, and the mathematical result remained identical to six decimal places.

The entire tenfold to twentyfold speedup comes from one computer architecture principle: **where operands live in the memory hierarchy while arithmetic happens.**

Every GPU forms a steep latency pyramid:

- **Thread registers:** ~`1` clock cycle latency, highest bandwidth on the chip, private to one thread.
- **Workgroup shared memory (`shared` / `threadgroup`):** ~`10` to `30` cycles, shared by all `64` threads in one workgroup.
- **Main DRAM (LPDDR4 / shared system RAM):** ~`100` to `300` cycles, orders of magnitude slower and narrower than ALU throughput.

In `src/ops/matmul_shaders.rs`, `ironwooda` implements four progressive General Matrix Multiplication (`GEMM`) kernels so students can trace every optimization step directly from the memory pyramid and verify each gain with pencil-and-paper arithmetic.

## 5.1 Mathematical Setup and Tier 1: Direct Global Streaming

Given an `M x K` matrix \\(A\\) and a `K x N` matrix \\(B\\), every cell of the `M x N` product \\(C = A \times B\\) is the inner product of row `row` of \\(A\\) and column `col` of \\(B\\):

$$C_{\text{row},\text{col}} = \sum_{k=0}^{K-1} A_{\text{row}, k} \cdot B_{k, \text{col}}$$

For square `N x N` matrices, there are \\(N^2\\) output cells, and each cell performs \\(N\\) multiplications and \\(N\\) additions (`2N` FLOPs), totaling **`2 N^3` floating-point operations**. For `N = 1024`, that is `2,147,483,648` FLOPs (`2.15 GFLOPs`).

In **Tier 1 (`MATMUL_F32_NAIVE_*`)**, each GPU thread computes one scalar output cell `(row, col)` by looping `k` from `0` to `K - 1` directly against global DRAM:

```glsl
float acc = 0.0;
for (uint k = 0u; k < K; ++k) {
    acc += a[row * K + k] * b[k * N + col];
}
c[row * N + col] = acc;
```

Count the bytes moved per loop iteration: loading `a[row * K + k]` (`4` bytes) and `b[k * N + col]` (`4` bytes) transfers **`8` bytes** from global memory to perform **`2` FLOPs** (one multiply, one add).

$$I_{\text{Tier 1}} = \frac{2\text{ FLOPs}}{8\text{ bytes}} = 0.25\text{ FLOP/byte}$$

At `N = 1024`, all `1,048,576` threads together issue **`2.15 billion` scalar global loads (`8.59 GB` of logical traffic)** even though matrices `A` and `B` together occupy only **`8 MB`**. Every single element of `A` and `B` is requested `1,024` separate times. On the Orange Pi 3B Mali-G52, the shader core spends almost its entire life stalled on memory, finishing at `1.07 GFLOP/s` (slower than one Cortex-A55 CPU core).

## 5.2 Tier 2: Blocked Matrix Math and `8 x 8` Shared-Memory Tiling

To stop reloading the same rows and columns from DRAM, we use a foundational identity of linear algebra: **matrix multiplication decomposes into blocks.** Partitioning `A` and `B` into `T x T` sub-matrices (`T = 8` here) allows us to write any `8 x 8` output tile of `C` as the sum of small `8 x 8` matrix products across `K / 8` steps:

$$C_{\text{tile}}(I, J) = \sum_{t=0}^{K/T - 1} A_{\text{tile}}(I, t) \cdot B_{\text{tile}}(t, J)$$

In **Tier 2 (`MATMUL_F32_TILED_*`)**, an `8 x 8` workgroup (`64` threads) cooperates to compute one `8 x 8` output block of `C`:

1. Allocate two small on-chip workgroup arrays: `tile_a[8][8]` and `tile_b[8][8]` (`256` bytes each, `512` bytes total).
2. In each step `t` from `0` to `K / 8 - 1`, every thread loads *one* float of `A` and *one* float of `B` from DRAM into shared memory (coalesced along `lx`), then calls `barrier()` so all `64` loads complete before anyone reads.
3. Every thread computes its `8`-element partial dot product directly from `tile_a` and `tile_b`, then calls `barrier()` again before the next tile overwrites shared memory.

Now recalculate operational intensity for one workgroup tile step:

- **DRAM bytes loaded:** `(64 + 64) floats * 4 bytes = 512 bytes`.
- **Arithmetic performed:** `64 outputs * 8 inner steps * 2 FLOPs = 1,024 FLOPs`.

$$I_{\text{Tier 2}} = \frac{1024\text{ FLOPs}}{512\text{ bytes}} = 2.0\text{ FLOP/byte}$$

Global memory traffic dropped by **`8x`**, lifting Mali-G52 from `1.07` to `2.50 GFLOP/s` and Intel Iris Plus from `25.5` to `81.5 GFLOP/s`. Yet `2.50 GFLOP/s` is still under `10%` of Mali-G52's `25.6 GFLOP/s` FP32 ceiling. Why?

Look closely at the inner loop of Tier 2:

```glsl
for (uint k = 0u; k < 8u; ++k) {
    acc += tile_a[ly][k] * tile_b[k][lx];
}
```

Two bottlenecks remain:

1. **Shared-memory read bottleneck:** Every single FMA (`2` FLOPs) still issues **two shared-memory reads** (`tile_a[ly][k]` and `tile_b[k][lx]`). On Mali Bifrost, workgroup memory is backed by the L1/L2 cache hierarchy rather than a dedicated zero-cycle scratchpad, so two shared loads per FMA keep the load/store pipe saturated while ALUs wait.
2. **High barrier density:** Each thread executes two `barrier()` instructions for just `16` FLOPs of work (`256` barriers per thread at `N = 1024`).

## 5.3 Tier 3: `32 x 32` Workgroup Register Tiling (`4 x 4` Micro-Tile per Thread)

How do we perform far more FMAs per shared-memory load? **Give each thread a 2D `4 x 4` output patch instead of `1 x 1`, and keep all `16` running sums inside thread registers.**

This technique, known as **register blocking** or **outer-product micro-tiling**, is the single biggest leap in dense linear algebra optimization (Figure 5-1). Look at the geometry of `MATMUL_F32_REG32_*`:

- The workgroup stays **`8 x 8` (`64` threads)** so warp occupancy remains `100%`.
- Because each of the `64` threads computes **`4` rows by `4` columns (`16` floats)**, one workgroup now produces a **`32 x 32` output tile (`1,024` floats)**, launching four times fewer workgroups across the grid.
- Each thread stores its `16` output accumulators in four `vec4` (`float4` in Metal) hardware registers: `acc0`, `acc1`, `acc2`, `acc3`.

<figure>
<img src="figures/ch05_register_tiling.svg" alt="Register-tiled 32x32 workgroup GEMM mapping tile_a[32][2] and tile_b[8][8] into four vec4 register accumulators per thread"/>
</figure>

### Decoding the Cooperative `vec4` Loads

In each outer iteration `t`, the workgroup advances `K` by `8` elements, needing a `32 x 8` strip of `A` and an `8 x 32` strip of `B`. Storing `4` consecutive floats in one `vec4` cuts the index dimensions horizontally by `4`:

- `tile_a[32][2]` holds `32` rows by `2` `vec4` columns (`32 * 2 = 64` `vec4` vectors = `1,024` bytes).
- `tile_b[8][8]` holds `8` rows by `8` `vec4` columns (`8 * 8 = 64` `vec4` vectors = `1,024` bytes).

Both tiles contain **exactly `64` `vec4` vectors**, matching our `64` threads one-to-one. In `src/ops/matmul_shaders.rs`, the bit shifts express that exact mapping compactly:

- `tid = (ly << 3u) | lx` computes the flat thread index `0..63` (`ly * 8 + lx`).
- `a_load_row = tid >> 1u` (`tid / 2`, spanning `0..31`) and `a_load_k4 = tid & 1u` (`tid % 2`, `0` or `1`) assign every thread one unique `vec4` of `tile_a`.
- `tile_b[ly][lx]` assigns every thread one unique `vec4` of `tile_b`. Because `lx` varies `0..7` along an 8-lane Mali warp, one single instruction loads `8 * 16 = 128` contiguous bytes (two `64`-byte cache lines) with `100%` coalescing.

### The Outer-Product Payoff in Registers

After one `barrier()`, each thread owns rows `r0 = 4 * ly` through `r0 + 3` and `vec4` column `lx`. For each `k` in `0..7`, the thread needs `4` scalars from `A` (`a0..a3` at column `k`) and `1` `vec4` row from `B` (`b_k = tile_b[k][lx]`), using `8` scalar operands to execute **`16` fused multiply-adds (`32` FLOPs)** directly in registers:

```glsl
// Load 4 rows x 4 k-values of A into registers once (covers k = 0..3):
vec4 a0_lo = tile_a[r0 + 0u][0];
vec4 a1_lo = tile_a[r0 + 1u][0];
vec4 a2_lo = tile_a[r0 + 2u][0];
vec4 a3_lo = tile_a[r0 + 3u][0];

// Rank-1 outer product for k = 0: 1 shared vec4 load feeds 4 vec4 FMAs (32 FLOPs).
vec4 b0 = tile_b[0][lx];
acc0 += a0_lo.x * b0;
acc1 += a1_lo.x * b0;
acc2 += a2_lo.x * b0;
acc3 += a3_lo.x * b0;
```

Two architectural bonuses happen simultaneously in that loop:

1. **Warp broadcast on `A`:** All eight lanes in one warp share the exact same `ly` (hence the exact same `r0`). When lane `0` through lane `7` read `tile_a[r0][0]`, hardware reads the address once and broadcasts the value across all eight lanes.
2. **Quadrupled operational intensity:** Each `K = 8` step loads `1,024 + 1,024 = 2,048` bytes from DRAM and retires `32 * 32 * 8 * 2 = 16,384` FLOPs:

$$I_{\text{Tier 3}} = \frac{16,384\text{ FLOPs}}{2,048\text{ bytes}} = 8.0\text{ FLOP/byte}$$

That jump moves both Mali-G52 and Intel Iris Plus onto the compute-bound plateau of the Roofline: Mali-G52 leaps from `2.50` to **`8.47 GFLOP/s` (`3.39x` faster on identical `f32` data)**, and Intel Iris Plus leaps from `81.5` to **`264–345 GFLOP/s` (`3.2x` to `4.2x` faster)**.

## 5.4 Tier 4: IEEE 754 `f16` Representation and Packed `f16x2` / `half4`

Once a kernel nears the FP32 compute ceiling, one more lever remains: **precision**. Many machine learning, image processing, and signal workloads tolerate `10` bits of mantissa precision (~`3` significant decimal digits) in exchange for cutting memory size in half and doubling arithmetic issue rate.

**Table 5-1. IEEE 754 binary32 (`f32`) versus binary16 (`f16`) bit fields and numerical range.**

| Format | Total Bits | Sign / Exponent / Mantissa | Bytes per `1024 x 1024` (`A+B+C`) | Exact Integer Range | Max Finite Value |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `f32` (binary32) | `32` bits | `1` / `8` / `23` | `12.00 MB` | `+/- 16,777,216` | `3.40 x 10^38` |
| `f16` (binary16) | `16` bits | `1` / `5` / `10` | `6.00 MB` (`-50%`) | `+/- 2,048` | `65,504.0` |

### Why Rounding Carry Matters: A Worked Bit-Level Example

Converting `f32` to `f16` in software (`src/ops/f16.rs`) is an instructive exercise in computer arithmetic. A normalized `f16` stores `10` fraction bits (exponent bias `15`), whereas `f32` stores `23` fraction bits (exponent bias `127`). Dropping the bottom `13` bits blindly (truncation) introduces systematic bias; rounding to nearest-even requires careful handling of carry overflow.

Consider converting `0.4999_f32` to `f16`:

- In binary, `0.4999` sits just below `0.5 = 2^-1`: its `f32` unbiased exponent is `-2`, and its top `10` mantissa bits are all ones (`0b11_1111_1111 = 0x03FF`).
- Because bit `12` (the half-ULP rounding bit) is `1`, rounding adds `1` to `0x03FF`, producing `0x0400` (an `11`-bit overflow).
- A buggy converter that masks `rounded_frac & 0x03FF` without incrementing the exponent turns `0.4999` into `0.25` (a `50%` error). `f32_to_f16` in `src/ops/f16.rs` explicitly checks `if rounded_frac == 0x0400`, zeroes the mantissa, and increments the exponent from `-2` to `-1`, producing the exact IEEE 754 answer `0.5`.

### Mapping Packed `f16` to GLSL 3.10 ES and Metal 3

Portable GLSL 3.10 ES does not provide a native `float16_t` storage buffer type without vendor extensions. `ironwooda` solves this portably in `src/ops/f16.rs` (`pack_f16x2`) by packing two 16-bit halves into each `u32` word and binding matrices in GLSL as `uvec2` (`4` half-floats = `8` bytes per load). Inside `MATMUL_F16_REG32_GLSL`, `precision mediump float;` paired with GLSL's built-in `unpackHalf2x16` and `packHalf2x16` lets Mesa's Panfrost compiler emit native dual-rate Bifrost `FMADD.v2f16` instructions. On macOS, `MATMUL_F16_REG32_MSL` binds native `device const half4*` pointers directly to hardware `half4` FMA pipelines.

```rust
use ironwooda::{f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};

// Pack 4 floats (16 bytes) into 2 u32 words (8 bytes, cutting DRAM traffic by 50%).
let host_values = [0.25_f32, -0.5, 1.5, 3.75];
let packed_words = pack_f16x2(&host_values);

assert_eq!(packed_words.len(), 2);
assert_eq!(unpack_f16x2(&packed_words), host_values);

// Verify IEEE 754 mantissa-carry rounding near a power of two.
assert_eq!(f16_to_f32(f32_to_f16(0.4999)), 0.5);
```

Halving tile loads from `2,048` bytes to `1,024` bytes for the same `16,384` FLOPs raises operational intensity to **`16.0` FLOP/byte** (Table 5-2).

**Table 5-2. Complete progression across all four GEMM tiers for one `1024 x 1024` product (`2.15 GFLOPs`, non-exact random `f32`).**

| Kernel Tier | Outputs / Thread | Barriers / Thread | DRAM Traffic / Tile | Operational Intensity | Mali-G52 Throughput | Metal 3 Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Baseline (`Naive`) `f32` | `1` | `0` | `8 B` / `2 FLOPs` | `0.25` FLOP/B | `1.07 GFLOP/s` | `25.52 GFLOP/s` |
| 2. `8 x 8` Shared `f32` | `1` | `256` | `512 B` / `1024 FLOPs` | `2.00` FLOP/B | `2.50 GFLOP/s` | `81.48 GFLOP/s` |
| 3. `32 x 32` Reg `f32` | `16` (`4x4`) | `256` (`4x` fewer WGs) | `2048 B` / `16384 FLOPs` | `8.00` FLOP/B | `8.47 GFLOP/s` | `264.13 GFLOP/s` |
| 4. `32 x 32` Reg `f16x2` | `16` (`4x4`) | `256` (`4x` fewer WGs) | `1024 B` / `16384 FLOPs` | `16.00` FLOP/B | **`11.38 GFLOP/s`** | **`484.16 GFLOP/s`** |

<div class="callout summary">
<span class="label">Key Takeaways</span>

Moving operands up the GPU memory pyramid (from global DRAM streaming at `0.25` FLOP/B to `8 x 8` shared-memory tiles at `2.0` FLOP/B, `4 x 4` per-thread register outer products at `8.0` FLOP/B, and packed IEEE 754 `f16x2`/`half4` at `16.0` FLOP/B) delivers a `10.6x` speedup on Mali-G52 and a `19x` speedup on Intel Iris Plus without changing a single transistor on either board.

</div>
