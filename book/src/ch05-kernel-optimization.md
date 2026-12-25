# 5. High-Performance Kernels: Tiling, Register Blocking, and FP16 Packing

<img class="plate" src="art/ch05-plate.svg" alt="Section 05: Kernel Tuning, 32x32 shared workgroup tiles, 4x4 register micro-tile, and packed FP16 throughput">

On the same ARM Mali-G52 core running at `800 MHz`, multiplying two `1024 x 1024` matrices takes `1,998 ms` in a baseline kernel (`1.07 GFLOP/s`) and `189 ms` in a register-tiled packed `f16x2` kernel (`11.38 GFLOP/s`). On Intel Iris Plus G7 under Metal 3, runtime drops from `84.15 ms` (`25.52 GFLOP/s`) to `4.44 ms` (`484.16 GFLOP/s`). Nothing about the clock speed or silicon changes; the entire speedup comes from keeping numbers higher in the three-level GPU memory hierarchy while multiplying them:

- **Thread registers:** roughly `1` cycle latency, private to one thread, highest bandwidth on the chip.
- **Workgroup memory (`shared` / `threadgroup`):** roughly `10` to `30` cycles latency, shared by all `64` threads in one workgroup.
- **Main DRAM (LPDDR4 / shared system memory):** roughly `100` to `300` cycles latency, bounded by the off-chip memory bus.

`src/ops/matmul_shaders.rs` implements four General Matrix Multiplication (`GEMM`) tiers in GLSL 3.10 ES and Metal Shading Language so each step up this hierarchy can be understood intuitively and verified numerically.

## 5.1 Tier 1: Direct Global Streaming

Given matrices \\(A \in \mathbb{R}^{M \times K}\\) and \\(B \in \mathbb{R}^{K \times N}\\), each output cell of \\(C = A \times B\\) is the dot product of row `row` of \\(A\\) and column `col` of \\(B\\):

$$C_{\text{row},\text{col}} = \sum_{k=0}^{K-1} A_{\text{row}, k} \cdot B_{k, \text{col}}$$

For square `N x N` matrices, computing `N^2` dot products of length `N` performs `2 N^3` floating-point operations (`2.15 GFLOPs` at `N = 1024`).

The simplest GPU kernel (**Tier 1, `MATMUL_F32_NAIVE_*`**) assigns one thread to each output cell `(row, col)` and walks straight through global DRAM:

```glsl
float acc = 0.0;
for (uint k = 0u; k < K; ++k) {
    acc += a[row * K + k] * b[k * N + col];
}
c[row * N + col] = acc;
```

Count what happens at `N = 1024`: matrices `A` and `B` together occupy only `8 MB`, yet `1,048,576` independent threads each read `1,024` floats of `A` and `1,024` floats of `B`, issuing `2.15 billion` global loads (`8.59 GB` of logical memory traffic). Every float is requested `1,024` times. Each iteration loads `8` bytes for `2` FLOPs (`I = 2 / 8 = 0.25` FLOP/byte), starving the arithmetic units while Mali-G52 crawls at `1.07 GFLOP/s`.

## 5.2 Tier 2: Shared-Memory Workgroup Tiling (`8 x 8`)

Notice why Tier 1 wastes memory bandwidth: all `1,024` threads in the same output row read the exact same row of `A`, and all `1,024` threads in the same output column read the exact same column of `B`.

Instead of reading DRAM independently, **Tier 2 (`MATMUL_F32_TILED_*`)** organizes threads into `8 x 8` workgroups (`64` threads) that compute one `8 x 8` square of `C` together. Because matrix multiplication decomposes into sub-matrix blocks (`T = 8`):

$$C_{\text{tile}}(I, J) = \sum_{t=0}^{K/T - 1} A_{\text{tile}}(I, t) \cdot B_{\text{tile}}(t, J)$$

In each step `t`, the `64` threads copy one `8 x 8` square of `A` and one `8 x 8` square of `B` into a small on-chip workgroup scratchpad (`tile_a[8][8]` and `tile_b[8][8]`, `512` bytes total), wait at `barrier()`, accumulate `8` partial products from that scratchpad, and wait at a second `barrier()` before overwriting the scratchpad with step `t + 1`.

Loading `512` bytes from DRAM now feeds `64 * 8 * 2 = 1,024` FLOPs (`I = 2.0` FLOP/byte), cutting global memory traffic by `8x` and lifting `1024 x 1024` throughput from `1.07` to `2.50 GFLOP/s` on Mali-G52 and from `25.52` to `81.48 GFLOP/s` on Metal 3.

Why is Tier 2 still far below peak GPU throughput? Look at its inner loop: every single multiply-add (`2` FLOPs) still executes **two shared-memory reads** (`tile_a[ly][k]` and `tile_b[k][lx]`), yielding only `1.0` FLOP per shared read. On Mali Bifrost, workgroup memory sits in the L1/L2 cache hierarchy rather than a dedicated zero-cycle scratchpad, so load latency still bottlenecks the ALUs, while two `barrier()` calls execute for every `16` FLOPs per thread.

## 5.3 Tier 3: Register Blocking (`4 x 4` Outer Product per Thread)

To break free from shared-memory read latency, give each thread a **`4 x 4` patch of `16` outputs kept in private registers** rather than one single output (Figure 5-1).

Here is the geometric intuition. Suppose a thread advances one step along `k`. It loads `4` scalars from `A` (`a0..a3`, one for each of its `4` rows) and `4` scalars from `B` (`b0..b3`, one for each of its `4` columns). That is only `8` scalar operands loaded from shared memory. Multiplying every pair (`a_i * b_j` for all `i, j in 0..3`), known as a **rank-1 outer product**, executes `16` fused multiply-adds (`32` FLOPs) entirely inside private registers. Arithmetic work per loaded operand jumps fourfold, from `1.0` FLOP per operand in Tier 2 to `4.0` FLOPs per operand in Tier 3, while all `16` running sums live in four `vec4` (`float4`) registers (`acc0`, `acc1`, `acc2`, `acc3`).

<figure>
<img src="figures/ch05_register_tiling.svg" alt="Register-tiled 32x32 workgroup GEMM mapping tile_a[32][2] and tile_b[8][8] into four vec4 register accumulators per thread"/>
</figure>

### Register Budget, Cooperative `vec4` Loads, and Warp Broadcast

Before choosing a `4 x 4` micro-tile, we verify that it fits inside the hardware register file without crushing occupancy (Chapter 2). Holding `4` `vec4` accumulators (`16` scalar registers), `4` `vec4` rows of `A` (`16` registers), `1` `vec4` row of `B` (`4` registers), and loop counters requires roughly `40` 32-bit registers per thread, staying safely below Mali Bifrost's `64`-register-per-thread boundary with zero spills to local memory.

Keeping the workgroup size at `8 x 8` (`64` threads) means one workgroup now computes a **`32 x 32` output tile (`1,024` floats)**, cutting total workgroup count by `4x`. On each `K = 8` step, the workgroup needs a `32 x 8` strip of `A` (`tile_a[32][2]` in `vec4` units, `64` vectors = `1,024` bytes) and an `8 x 32` strip of `B` (`tile_b[8][8]` in `vec4` units, `64` vectors = `1,024` bytes). Because `64` threads match `64` `vec4` vectors one-to-one, every thread performs one `16`-byte `vec4` load per matrix:

1. **Coalesced load of `tile_b[8][8]`:** Thread `(lx, ly)` loads `tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx]`. Across an `8`-lane Mali warp (`lx = 0..7`), one instruction fetches `8 * 16 = 128` contiguous bytes (two `64`-byte cache lines) with `100%` coalescing efficiency.
2. **Coalesced load of `tile_a[32][2]`:** Linear index `tid = ly * 8 + lx` (`(ly << 3u) | lx`, spanning `0..63`) maps each thread to row `a_load_row = tid / 2` (`tid >> 1u`, `0..31`) and `vec4` column `a_load_k4 = tid % 2` (`tid & 1u`, `0` or `1`).
3. **Register outer product with warp broadcast:** After `barrier()`, each thread owns rows `r0 = 4 * ly` (`ly << 2u`) through `r0 + 3` and `vec4` column `lx`. Loading four `vec4` rows of `A` into registers (`a0_lo..a3_lo` for `k = 0..3`, then `a0_hi..a3_hi` for `k = 4..7`) allows one shared `vec4` load `b_k = tile_b[k][lx]` to drive `4` `vec4` FMAs (`32` FLOPs):

```glsl
vec4 a0_lo = tile_a[r0 + 0u][0];
vec4 a1_lo = tile_a[r0 + 1u][0];
vec4 a2_lo = tile_a[r0 + 2u][0];
vec4 a3_lo = tile_a[r0 + 3u][0];

vec4 b0 = tile_b[0][lx];
acc0 += a0_lo.x * b0;
acc1 += a1_lo.x * b0;
acc2 += a2_lo.x * b0;
acc3 += a3_lo.x * b0;
```

Because all eight lanes in one warp share identical `ly` (and therefore identical `r0`), hardware reads `tile_a[r0 + r][...]` once and broadcasts it across the warp while each lane multiplies by its own `tile_b[k][lx]`. Across `K = 8`, the workgroup loads `2,048` bytes from DRAM and performs `32 * 32 * 8 * 2 = 16,384` FLOPs (`I = 8.0` FLOP/byte). On Mali-G52, `1024 x 1024` throughput rises from `2.50` to `8.47 GFLOP/s` (`3.39x` faster on identical `f32` inputs); on Intel Iris Plus Metal 3, throughput rises from `81.48` to `264.13 GFLOP/s` (`3.24x` faster).

## 5.4 Tier 4: Half-Precision (`f16`) Packing and Dual-Rate Execution

Once a kernel approaches the FP32 arithmetic ceiling, reducing numeric width from 32 bits to 16 bits delivers two simultaneous gains: matrices occupy half as many bytes in DRAM, and both ARM Mali-G52 and Apple/Intel Metal 3 execute twice as many `FP16` operations per clock cycle as `FP32` operations (Table 5-1).

**Table 5-1. IEEE 754 binary32 (`f32`) versus binary16 (`f16`) storage and arithmetic envelope.**

| Format | Total Bits | Sign / Exp / Mantissa | Bytes per `1024 x 1024` (`A+B+C`) | Exact Integer Range | Max Finite Value |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `f32` (binary32) | `32` bits | `1` / `8` / `23` | `12.00 MB` | `+/- 16,777,216` | `3.40 x 10^38` |
| `f16` (binary16) | `16` bits | `1` / `5` / `10` | `6.00 MB` (`-50%`) | `+/- 2,048` | `65,504.0` |

### IEEE 754 Binary16 Rounding Carry

Converting normalized `f32` (`23` fraction bits, exponent bias `127`) to `f16` (`10` fraction bits, exponent bias `15`) under IEEE 754 round-to-nearest-even requires propagating mantissa overflow into the exponent field. Consider `0.4999_f32`:

1. Its unbiased binary exponent is `-2`, and its top `10` mantissa bits are all ones (`0b11_1111_1111 = 0x03FF`).
2. Because bit `12` (the half-ULP rounding bit) is `1`, rounding increments `0x03FF` to `0x0400`, overflowing the `10`-bit mantissa field.
3. Masking `0x0400 & 0x03FF` without incrementing the exponent would turn `0.4999` into `0.25` (a `50%` error). `f32_to_f16` in `src/ops/f16.rs` explicitly detects `rounded_frac == 0x0400`, zeroes the mantissa, and increments the exponent from `-2` to `-1`, producing the exact IEEE 754 answer `0.5`.

### Mapping Packed `f16` to GLSL 3.10 ES and Metal 3

Portable GLSL 3.10 ES lacks standalone `float16_t` storage buffers without vendor extensions. `pack_f16x2` (`src/ops/f16.rs`) therefore packs two `f16` values into each `u32` word and binds matrices in GLSL as `uvec2` (`4 x f16 = 8` bytes per load). Inside `MATMUL_F16_REG32_GLSL`, `precision mediump float;` paired with `unpackHalf2x16` and `packHalf2x16` lowers to Bifrost FP16 vector registers and dual-rate `FMADD.v2f16` clauses. On macOS Metal 3, `MATMUL_F16_REG32_MSL` binds `device const half4*` buffers directly to native `half4` FMA pipelines.

```rust
use ironwooda::{f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};

// Pack 4 f32 values (16 bytes) into 2 u32 words (8 bytes, 50% traffic reduction).
let host_values = [0.25_f32, -0.5, 1.5, 3.75];
let packed_words = pack_f16x2(&host_values);

assert_eq!(packed_words.len(), 2);
assert_eq!(unpack_f16x2(&packed_words), host_values);
assert_eq!(f16_to_f32(f32_to_f16(0.4999)), 0.5);
```

Halving tile loads from `2,048` to `1,024` bytes for `16,384` FLOPs raises operational intensity to `16.0` FLOP/byte (Table 5-2).

**Table 5-2. Traffic, barrier count, and throughput across all four tiers for one `1024 x 1024` GEMM (`2.15 GFLOPs`, non-exact random `f32`).**

| Kernel Tier | Outputs / Thread | Barriers / Thread | DRAM Traffic / Tile | Operational Intensity | Mali-G52 Throughput | Metal 3 Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Baseline (`Naive`) `f32` | `1` | `0` | `8 B` / `2 FLOPs` | `0.25` FLOP/B | `1.07 GFLOP/s` | `25.52 GFLOP/s` |
| 2. `8 x 8` Shared `f32` | `1` | `256` | `512 B` / `1024 FLOPs` | `2.00` FLOP/B | `2.50 GFLOP/s` | `81.48 GFLOP/s` |
| 3. `32 x 32` Reg `f32` | `16` (`4x4`) | `256` (`4x` fewer WGs) | `2048 B` / `16384 FLOPs` | `8.00` FLOP/B | `8.47 GFLOP/s` | `264.13 GFLOP/s` |
| 4. `32 x 32` Reg `f16x2` | `16` (`4x4`) | `256` (`4x` fewer WGs) | `1024 B` / `16384 FLOPs` | `16.00` FLOP/B | **`11.38 GFLOP/s`** | **`484.16 GFLOP/s`** |

<div class="callout summary">
<span class="label">Summary</span>

Register blocking (`4 x 4` outer-product micro-tiles inside `32 x 32` workgroups) multiplies operational intensity by `4x` while remaining inside Bifrost's `64`-register-per-thread budget. Combining register blocking with packed IEEE 754 `f16x2` / `half4` storage halves DRAM traffic again and engages native FP16 execution units on both ARM Mali-G52 and Apple Metal 3.

</div>
