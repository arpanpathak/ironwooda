# 5. High-Performance Kernels: Tiling, Register Blocking, and FP16 Packing

<img class="plate" src="art/ch05-plate.svg" alt="Chapter 05: Kernel Tuning, 32x32 shared workgroup tiles, 4x4 register micro-tile, and packed FP16 throughput">

As derived in Chapter 2, GPU silicon delivers high floating-point throughput only when memory traffic is amortized across many arithmetic operations per byte fetched from DRAM. On a single-core ARM Mali-G52 2EE, an unoptimized matrix multiplication kernel runs slower than a single Cortex-A55 CPU core (`1.05 GFLOP/s` vs. `1.10 GFLOP/s` at `1024 x 1024`), whereas a register-tiled packed half-precision kernel on the exact same silicon reaches `11.44 GFLOP/s`, more than ten times faster.

This chapter walks step by step up the four-rung matrix multiplication optimization ladder implemented in `src/ops/matmul_shaders.rs`, quantifying memory traffic, shared-memory synchronization cost, vectorization, and IEEE 754 binary16 packing at every stage.

## 5.1 Rung 1 and Rung 2: Global Reads versus `8 x 8` Shared Tiling

Computing \\(C = A \times B\\) for \\(N \times N\\) matrices evaluates \\(N^2\\) dot products of length \\(N\\), requiring \\(2 N^3\\) floating-point operations.

In **Rung 1 (Naive `f32`)**, each thread computes one scalar output `c[row * N + col]` by streaming across row `row` of `A` and column `col` of `B` directly from global memory. Every multiply-add performs `2` FLOPs while requesting `8` bytes (`0.25` FLOPs/byte). At `1024 x 1024`, the kernel issues `2.15 billion` scalar global loads (`8.59 GB` of logical reads for `8 MB` of input data), saturating the LPDDR4 memory controller and starving the shader ALUs.

In **Rung 2 (`8 x 8` Shared-Memory Tiling)**, each `8 x 8` workgroup loads an `8 x 8` sub-block of `A` and an `8 x 8` sub-block of `B` into fast on-chip shared memory (`tile_a[8][8]`, `tile_b[8][8]`), synchronizes via `barrier()`, accumulates `8` partial products per thread from shared memory, and repeats across \\(N / 8\\) steps. Global memory traffic drops by `8x` (`2.0` FLOPs/byte), raising `1024 x 1024` Mali-G52 throughput from `1.05` to `2.51 GFLOP/s`.

However, `8 x 8` scalar tiling still falls far short of hardware peak for two structural reasons:

1. **High barrier frequency:** Two `barrier()` instructions execute for every `16` FLOPs per thread (`128` barriers per thread at `N = 1024`).
2. **Low register reuse:** Each inner-loop FMA still requires two shared-memory reads (`tile_a[ly][k]` and `tile_b[k][lx]`) per `2` FLOPs, making the loop shared-memory latency bound rather than FMA bound.

## 5.2 Rung 3: `32 x 32` Workgroup Register Tiling (`4 x 4` per Thread)

To move decisively past the Roofline ridge point, each thread must compute a **2D register micro-tile** rather than a single scalar output (Figure 5-1). In Ironwooda's `MATMUL_F32_REG32_*` kernel, an `8 x 8` workgroup (`64` threads) computes a **`32 x 32` output tile** (`1,024` floats total), assigning every thread a **`4 x 4` micro-tile (`16` outputs)** held in four `vec4` registers (`acc0`, `acc1`, `acc2`, `acc3`).

<figure>
<img src="figures/ch05_register_tiling.svg" alt="Register-tiled 32x32 workgroup GEMM mapping tile_a[32][2] and tile_b[8][8] into four vec4 register accumulators per thread"/>
</figure>

### Vectorized Cooperative Loading and Warp Broadcast

At each `K = 8` tile step along the inner dimension:

1. **Coalesced `vec4` load of `tile_b[8][8]`:** The `8 x 32` strip of `B` contains `8 x 8 = 64` `vec4` vectors. Because the workgroup has `64` threads (`lx = 0..7`, `ly = 0..7`), every thread executes **exactly one** `16`-byte `vec4` load: `tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx]`. Across an `8`-lane Mali warp (`lx = 0..7`), that single instruction fetches `128` contiguous bytes (two full `64`-byte cache lines) with `100%` coalescing efficiency.
2. **Coalesced `vec4` load of `tile_a[32][2]`:** The `32 x 8` strip of `A` likewise contains `32 x 2 = 64` `vec4` vectors. Using linear thread index `tid = (ly << 3) | lx`, every thread performs **exactly one** `vec4` load into `tile_a[tid >> 1][tid & 1]`.
3. **Register Outer-Product Accumulation:** After a single `barrier()`, each thread reads four `vec4` rows of `A` into registers (`a0_lo..a3_lo`, then `a0_hi..a3_hi`) and streams `b_k = tile_b[k][lx]` for `k = 0..7`. Because all eight lanes in the same warp share identical `ly`, hardware broadcasts `tile_a[4*ly + r][...]` across the warp while each lane multiplies by its own contiguous `vec4` column of `B`:

```glsl
vec4 b0 = tile_b[0][lx];
acc0 += a0_lo.x * b0;
acc1 += a1_lo.x * b0;
acc2 += a2_lo.x * b0;
acc3 += a3_lo.x * b0;
```

Every `K = 8` step performs `8 x 4 x 4 = 128` FMAs (`256` FLOPs) per thread for just `2` global `vec4` loads (`32` bytes), yielding an operational intensity of **`8.0` FLOPs/byte** and cutting global loads, shared reads, and `barrier()` synchronizations by **`4x`** compared to `8 x 8` scalar tiling. On the Orange Pi 3B Mali-G52, this single transformation lifts `1024 x 1024` throughput from `2.51` to `7.94 GFLOP/s` (`3.16x` faster on identical FP32 data). On Intel Iris Plus Metal 3, throughput leaps from `46.03` to `176.37 GFLOP/s` (`3.83x` faster).

## 5.3 Rung 4: Packed IEEE 754 `f16x2` and Native `half4` Execution

Both ARM Mali-G52 (Bifrost v7) and Apple/Intel Metal 3 hardware provide native **16-bit floating-point (`FP16`)** arithmetic datapaths capable of retiring twice as many FP16 operations per cycle as FP32 operations while cutting memory footprint in half.

**Table 5-1. IEEE 754 binary32 (`f32`) versus binary16 (`f16`) storage and arithmetic envelope.**

| Format | Total Bits | Sign / Exp / Mantissa | Bytes per `1024 x 1024` (`A+B+C`) | Exact Integer Range | Max Finite Value |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `f32` (binary32) | `32` bits | `1` / `8` / `23` | `12.00 MB` | `+/- 16,777,216` | `3.40 x 10^38` |
| `f16` (binary16) | `16` bits | `1` / `5` / `10` | `6.00 MB` (`-50%`) | `+/- 2,048` | `65,504.0` |

Because standard GLSL 3.10 ES does not expose a standalone `float16_t` storage buffer type without extensions, Ironwooda packs two `f16` elements into every `u32` word (`src/ops/f16.rs`: `pack_f16x2`) and binds matrices as `uvec2` (`4 x f16` = `8` bytes per load). Inside `MATMUL_F16_REG32_GLSL`, `precision mediump float;` combined with hardware-accelerated `unpackHalf2x16` and `packHalf2x16` lowers directly to native Bifrost FP16 vector registers and dual-rate `FMADD.v2f16` clauses. On macOS Metal 3, `MATMUL_F16_REG32_MSL` binds native `device const half4*` buffers directly into hardware `half4` FMA pipelines.

```rust
use ironwooda::{f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};

// Packs 4 floats (16 bytes) into 2 u32 words (8 bytes, 50% DRAM traffic reduction).
let host_values = [0.25_f32, -0.5, 1.5, 3.75];
let packed_words = pack_f16x2(&host_values);
assert_eq!(packed_words.len(), 2);
assert_eq!(unpack_f16x2(&packed_words), host_values);
assert_eq!(f16_to_f32(f32_to_f16(-0.125)), -0.125);
```

**Table 5-2. Complete traffic and barrier comparison for one `1024 x 1024` GEMM (`2.15 GFLOPs`).**

| Kernel Rung | Outputs / Thread | Barriers / Thread | DRAM Traffic / Tile | Operational Intensity | Mali-G52 Throughput | Metal 3 Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Naive `f32` | `1` | `0` | `8 B` / `2 FLOPs` | `0.25` FLOP/B | `1.05 GFLOP/s` | `26.84 GFLOP/s` |
| 2. `8 x 8` Shared `f32` | `1` | `256` | `512 B` / `1024 FLOPs` | `2.00` FLOP/B | `2.51 GFLOP/s` | `46.03 GFLOP/s` |
| 3. `32 x 32` Reg `f32` | `16` (`4x4`) | `256` (4x fewer WGs) | `2048 B` / `16384 FLOPs` | `8.00` FLOP/B | `7.94 GFLOP/s` | `176.37 GFLOP/s` |
| 4. `32 x 32` Reg `f16x2` | `16` (`4x4`) | `256` (4x fewer WGs) | `1024 B` / `16384 FLOPs` | `16.00` FLOP/B | **`11.44 GFLOP/s`** | **`591.44 GFLOP/s`** |

<div class="callout summary">
<span class="label">Chapter summary</span>

Register blocking (`4 x 4` outputs per thread inside `32 x 32` workgroups) multiplies arithmetic intensity by `4x` while cutting global loads and shared-memory synchronization overhead proportionally. Combining register blocking with packed IEEE 754 `f16x2` / `half4` storage halves DRAM bandwidth again and engages native FP16 execution units on both ARM Mali-G52 and Apple Metal 3.

</div>
