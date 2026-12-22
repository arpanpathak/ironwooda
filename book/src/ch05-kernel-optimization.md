# 5. High-Performance Kernels: Tiling, Register Blocking, and FP16 Packing

<img class="plate" src="art/ch05-plate.svg" alt="Section 05: Kernel Tuning, 32x32 shared workgroup tiles, 4x4 register micro-tile, and packed FP16 throughput">

Floating-point throughput on GPU silicon scales only when DRAM transfers are amortized across high arithmetic intensity (Section 2.4). On a single-core ARM Mali-G52 2EE at `1024 x 1024`, a naive matrix multiplication kernel runs slower than one Cortex-A55 CPU core (`1.07 GFLOP/s` vs. `1.09 GFLOP/s`), whereas a `32 x 32` register-tiled packed half-precision kernel on the same silicon reaches `11.38 GFLOP/s`.

Four matrix multiplication kernel tiers are implemented in `src/ops/matmul_shaders.rs`: naive global streaming, `8 x 8` shared-memory tiling, `32 x 32` register-tiled `vec4` (`f32`), and `32 x 32` register-tiled packed `f16x2` / `half4`.

## 5.1 Tier 1 and Tier 2: Global Streaming versus `8 x 8` Shared Tiling

Computing \\(C = A \times B\\) for \\(N \times N\\) matrices evaluates \\(N^2\\) dot products of length \\(N\\), totaling \\(2 N^3\\) floating-point operations.

In **Tier 1 (Naive `f32`)**, each thread computes one scalar element `c[row * N + col]` by streaming across row `row` of `A` and column `col` of `B` from global memory. Each multiply-add performs `2` FLOPs per `8` bytes loaded (`0.25` FLOPs/byte). At `1024 x 1024`, the kernel issues `2.15 billion` scalar global loads (`8.59 GB` of logical traffic for `8 MB` of input matrices), saturating LPDDR4 bandwidth while shader ALUs stall.

In **Tier 2 (`8 x 8` Shared-Memory Tiling)**, each `8 x 8` workgroup loads an `8 x 8` sub-block of `A` and an `8 x 8` sub-block of `B` into workgroup memory (`tile_a[8][8]`, `tile_b[8][8]`), synchronizes via `barrier()`, accumulates `8` partial products per thread from workgroup memory, and iterates across \\(N / 8\\) steps. Global memory traffic drops by `8x` (`2.0` FLOPs/byte), raising `1024 x 1024` Mali-G52 throughput from `1.07` to `2.50 GFLOP/s`.

Two structural bottlenecks remain in `8 x 8` scalar tiling:

1. **Barrier frequency:** Two `barrier()` calls execute per `16` FLOPs per thread (`256` barriers per thread at `N = 1024`).
2. **Low register reuse:** Each inner-loop FMA reads two shared-memory values (`tile_a[ly][k]` and `tile_b[k][lx]`) per `2` FLOPs, leaving the inner loop bound by shared-memory latency (which resides in L1/L2 cache on Mali Bifrost) rather than FMA throughput.

## 5.2 Tier 3: `32 x 32` Workgroup Register Tiling (`4 x 4` per Thread)

To raise arithmetic intensity past the Roofline ridge point, each thread computes a **2D register micro-tile** rather than one scalar output (Figure 5-1). In `MATMUL_F32_REG32_*`, an `8 x 8` workgroup (`64` threads) produces a **`32 x 32` output tile** (`1,024` floats), assigning each thread a **`4 x 4` micro-tile (`16` outputs)** stored in four `vec4` registers (`acc0`, `acc1`, `acc2`, `acc3`).

<figure>
<img src="figures/ch05_register_tiling.svg" alt="Register-tiled 32x32 workgroup GEMM mapping tile_a[32][2] and tile_b[8][8] into four vec4 register accumulators per thread"/>
</figure>

### Vectorized Cooperative Loading and Warp Broadcast

During each `K = 8` step along the inner dimension:

1. **Coalesced `vec4` load of `tile_b[8][8]`:** The `8 x 32` strip of `B` contains `8 x 8 = 64` `vec4` vectors. With `64` threads per workgroup (`lx = 0..7`, `ly = 0..7`), each thread executes one `16`-byte `vec4` load (`tile_b[ly][lx] = b[b_row * n_vec + wg_col_vec + lx]`). Across an `8`-lane Mali warp (`lx = 0..7`), that instruction fetches `128` contiguous bytes (two `64`-byte cache lines) with `100%` coalescing efficiency.
2. **Coalesced `vec4` load of `tile_a[32][2]`:** The `32 x 8` strip of `A` contains `32 x 2 = 64` `vec4` vectors. Using linear index `tid = (ly << 3) | lx`, each thread executes one `vec4` load into `tile_a[tid >> 1][tid & 1]`.
3. **Register Outer-Product Accumulation:** Following one `barrier()`, each thread loads four `vec4` rows of `A` into registers (`a0_lo..a3_lo`, then `a0_hi..a3_hi`) and streams `b_k = tile_b[k][lx]` for `k = 0..7`. Because all eight lanes in one warp share identical `ly`, hardware broadcasts `tile_a[4*ly + r][...]` across the warp while each lane multiplies by its own contiguous `vec4` column of `B`:

```glsl
vec4 b0 = tile_b[0][lx];
acc0 += a0_lo.x * b0;
acc1 += a1_lo.x * b0;
acc2 += a2_lo.x * b0;
acc3 += a3_lo.x * b0;
```

Each `K = 8` step executes `8 x 4 x 4 = 128` FMAs (`256` FLOPs) per thread for `2` global `vec4` loads (`32` bytes), yielding an operational intensity of **`8.0` FLOPs/byte** and cutting global loads, shared reads, and workgroup count by **`4x`** relative to `8 x 8` scalar tiling. On the Orange Pi 3B Mali-G52, `1024 x 1024` throughput rises from `2.50` to `8.47 GFLOP/s` (`3.39x` faster on identical `f32` inputs). On Intel Iris Plus Metal 3, throughput rises from `81.48` to `264.13 GFLOP/s` (`3.24x` faster).

## 5.3 Tier 4: Packed IEEE 754 `f16x2` and Native `half4` Execution

Both ARM Mali-G52 (Bifrost v7) and Apple/Intel Metal 3 include native **16-bit floating-point (`FP16`)** arithmetic datapaths capable of retiring twice as many FP16 operations per cycle as FP32 operations while halving matrix memory footprint (Table 5-1).

**Table 5-1. IEEE 754 binary32 (`f32`) versus binary16 (`f16`) storage and arithmetic envelope.**

| Format | Total Bits | Sign / Exp / Mantissa | Bytes per `1024 x 1024` (`A+B+C`) | Exact Integer Range | Max Finite Value |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `f32` (binary32) | `32` bits | `1` / `8` / `23` | `12.00 MB` | `+/- 16,777,216` | `3.40 x 10^38` |
| `f16` (binary16) | `16` bits | `1` / `5` / `10` | `6.00 MB` (`-50%`) | `+/- 2,048` | `65,504.0` |

Because portable GLSL 3.10 ES lacks standalone `float16_t` storage buffers without extensions, `src/ops/f16.rs` (`pack_f16x2`) packs two `f16` values into each `u32` word with IEEE 754 round-to-nearest-even mantissa carry (`rounded_frac == 0x0400` increments the exponent), and binds matrices as `uvec2` (`4 x f16` = `8` bytes per load). Inside `MATMUL_F16_REG32_GLSL`, `precision mediump float;` combined with hardware `unpackHalf2x16` and `packHalf2x16` lowers to Bifrost FP16 vector registers and dual-rate `FMADD.v2f16` clauses. On macOS Metal 3, `MATMUL_F16_REG32_MSL` binds native `device const half4*` buffers directly to `half4` FMA pipelines.

```rust
use ironwooda::{f16_to_f32, f32_to_f16, pack_f16x2, unpack_f16x2};

// Pack 4 floats (16 bytes) into 2 u32 words (8 bytes, 50% DRAM traffic reduction).
let host_values = [0.25_f32, -0.5, 1.5, 3.75];
let packed_words = pack_f16x2(&host_values);
assert_eq!(packed_words.len(), 2);
assert_eq!(unpack_f16x2(&packed_words), host_values);
assert_eq!(f16_to_f32(f32_to_f16(0.4999)), 0.5);
```

**Table 5-2. Traffic, barrier count, and throughput across all four tiers for one `1024 x 1024` GEMM (`2.15 GFLOPs`, non-exact random `f32`).**

| Kernel Tier | Outputs / Thread | Barriers / Thread | DRAM Traffic / Tile | Operational Intensity | Mali-G52 Throughput | Metal 3 Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Naive `f32` | `1` | `0` | `8 B` / `2 FLOPs` | `0.25` FLOP/B | `1.07 GFLOP/s` | `25.52 GFLOP/s` |
| 2. `8 x 8` Shared `f32` | `1` | `256` | `512 B` / `1024 FLOPs` | `2.00` FLOP/B | `2.50 GFLOP/s` | `81.48 GFLOP/s` |
| 3. `32 x 32` Reg `f32` | `16` (`4x4`) | `256` (4x fewer WGs) | `2048 B` / `16384 FLOPs` | `8.00` FLOP/B | `8.47 GFLOP/s` | `264.13 GFLOP/s` |
| 4. `32 x 32` Reg `f16x2` | `16` (`4x4`) | `256` (4x fewer WGs) | `1024 B` / `16384 FLOPs` | `16.00` FLOP/B | **`11.38 GFLOP/s`** | **`484.16 GFLOP/s`** |

<div class="callout summary">
<span class="label">Summary</span>

Register blocking (`4 x 4` outputs per thread inside `32 x 32` workgroups) multiplies operational intensity by `4x` while cutting global loads and workgroup count proportionally. Combining register blocking with packed IEEE 754 `f16x2` / `half4` storage halves DRAM traffic again and engages native FP16 execution units on both ARM Mali-G52 and Apple Metal 3.

</div>
