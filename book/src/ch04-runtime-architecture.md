# 4. Runtime Architecture and Low-Level Design (LLD)

<img class="plate" src="art/ch04-plate.svg" alt="Chapter 04: Runtime Architecture, Low-Level Design, algebraic expression IR, and memory lifecycle">

Hardware-specific compute runtimes fail in two opposite ways. When driver handles, raw shader strings, and binding integers leak directly into application code, even a four-line vector transform expands into fifty lines of fragile boilerplate. Conversely, when a framework locks itself to one vendor API or board, developers cannot prototype or test algorithms on a laptop before deploying to embedded ARM hardware.

The sections below define both the high-level crate boundaries (`src/sci/`, `src/dsl/`, `src/ops/`, `src/core/`, `src/runtime/`, `src/backend/`, `src/drm/`) and the **Low-Level Design (LLD)** for the algebraic expression AST, exhaustive multi-target lowering, shared ownership (`Rc<GpuInner>`), lazy kernel caching, and deterministic `Drop` teardown.

## 4.1 High-Level Crate Architecture

Each subdirectory under `src/` is scoped to one domain boundary (Figure 4-1). Raw FFI handles are separated from scientific user types, and all `unsafe` blocks are restricted to `src/backend/` and `src/drm/`.

<figure>
<img src="figures/ch04_architecture.svg" alt="Modular architecture of Ironwooda separating scientific Rust types from Linux DRM/GLES, macOS Metal 3, multi-core CPU, and bare-metal Panfrost DRM backends"/>
</figure>

**Table 4-1. Directory and responsibility map of the `ironwooda` crate.**

| Directory / File | Public Types and Constants | Architectural Responsibility |
| :--- | :--- | :--- |
| `src/sci/` | `Array`, `Matrix`, `MatrixF16`, `Precision`, `array!`, `matrix!`, `default_gpu`, `device_info` | High-level vectors, `f32`/`f16x2` matrices, named-parameter macros, operators, and formatting |
| `src/dsl/` | `Expr`, `UnaryOp`, `BinOp`, `CmpOp`, `Cond`, `KernelBody`, `ShaderLang`, `KernelSpec`, `kernel!` | Algebraic expression AST, custom thread-indexed `kernel!` specs, and shader lowering to GLSL 3.10 ES, Metal 3, and CPU |
| `src/ops/` | `Pipe`, `F16_MAX_FINITE`, `pack_f16x2`, `unpack_f16x2`, GEMM shaders | Single-pass fused chains over `Expr`, IEEE 754 binary16 packing, and tiled GEMM kernels |
| `src/core/` | `Dim3`, `Grid`, `Uniform`, `UniformArgs` | 3D launch geometry and native scalar tuple collection |
| `src/runtime/` | `Gpu`, `Buf<T>`, `Mat<T>`, `Kernel`, `MatmulAlgo`, `REG32_TILE_*`, `WATCHDOG_STRIPE_*` | Hardware-agnostic compute facade, lazy kernel cache, and watchdog striping |
| `src/backend/` | `BackendKind`, `DeviceInfo`, `CPU_PARALLEL_*` | Headless Linux GBM/EGL/GLES 3.1, macOS Metal 3 FFI, and multi-core host CPU |
| `src/drm/` | `MaliDrmDevice`, `MaliBuffer`, `MaliInfo`, `MaliJobHeader` | Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 descriptors |
| `src/error.rs` | `GpuError` | Unified error propagation (`?`) and Mali hardware fault decoding |

## 4.2 Ergonomic Scientific Types

Scientific code is most readable when variable names and expressions match standard mathematical notation. Three primary value types are bound automatically to the thread-local GPU handle:

1. **1D Vectors (`Array` and `array!`):** Supports native arithmetic operators (`+`, `-`, `*`, `/`) with both arrays and `f32` scalars, chainable math methods (`.sin`, `.cos`, `.mul`, `.add`, `.relu`, `.softmax`, `.norm`), and named range construction (`array!(start = 0.0, end = PI, steps = 6)`).
2. **2D Matrices (`Matrix`, `MatrixF16`, and `matrix!`):** Supports named-parameter construction (`matrix!(rows = 64, cols = 64, fill = 0.25)` and literal 2D rows `matrix![[1.0, 2.0], [3.0, 4.0]]`), selects `32 x 32` register-tiled kernels when aligned (`m % 32 == 0, k % 8 == 0, n % 32 == 0`), falls back to bounds-checked `8 x 8` shared-memory tiling for arbitrary shapes, and keeps packed half-precision storage resident on the GPU via `.to_f16()`.
3. **Host Interoperability (`to_vec`, `rows_vec`, `max_diff`):** Pulls device arrays or matrix rows back into standard Rust loops whenever callers inspect or verify results.

```rust
use ironwooda::{Array, Matrix, matrix};

fn forward_layer(x_data: &[f32], bias_data: &[f32], n: usize) -> Matrix {
    let x = Array::from_slice(x_data);
    let bias = Array::from_slice(bias_data);

    let activated = (&x + &bias)    // Add bias elementwise
        .mul(0.5)                   // Scale by 0.5
        .add(0.25)                  // Shift by 0.25
        .relu()                     // Zero negative entries
        .clamp(0.0, 15.0);          // Cap at 15.0

    let a = matrix!(rows = n, cols = n, data = &activated.to_vec());
    let b = matrix!(eye = n);

    a.matmul(&b)
}
```

## 4.3 Low-Level Design: Algebraic Expression AST and Multi-Target Lowering

Embedding raw C or GLSL strings inside Rust modules leads to silent runtime failures: a misspelled keyword compiles under `cargo build` and fails only on target GPU hardware. Across `Array`, `Matrix`, `Pipe`, and `Gpu` built-ins, raw shader strings are replaced by closed **algebraic sum types** (Figure 4-2).

<figure>
<img src="figures/ch04_lld_ast_codegen.svg" alt="Low-level design diagram of the Expr and KernelBody algebraic sum types lowering to GLSL 3.10 ES, Metal 3, and CPU evaluation"/>
</figure>

**Table 4-2. Algebraic sum types in `src/dsl/` and the invariants they enforce at compile time.**

| Sum Type | Variants | Compile-Time Guarantee |
| :--- | :--- | :--- |
| `Expr` | `Var(&'static str)`, `Lit(f32)`, `Unary`, `Binary`, `Clamp`, `Select` | Every operator overload (`+`, `-`, `*`, `/`) builds a valid, type-checked AST node |
| `UnaryOp` | `Neg`, `Abs`, `Sqrt`, `Exp`, `Sin`, `Cos`, `Tanh`, `Relu`, `Sigmoid`, `Square` | Exhaustive `match` forces GPU shader emission and CPU `eval` to stay synchronized |
| `BinOp` | `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max` | Eliminates stringly-typed operator dispatch across `Pipe` and `Gpu::run_binary_op` |
| `CmpOp` | `Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne` | Drives branchless conditional selection (`Expr::select`) safely on GPU warps |
| `KernelBody` | `Map1D`, `Zip1D`, `Tabulate1D`, `Tabulate2D`, `Custom` | Guarantees bounds checks (`if (idx < n)`) for structured ops and supports custom thread-indexed `kernel!` bodies |
| `ShaderLang` | `GlslEs31`, `Metal3` | Isolates every GLSL vs. MSL syntax difference inside `src/dsl/codegen.rs` |
| `Precision` | `F32`, `F16` | Replaces opaque boolean flags when selecting `4 B/elem` vs. `2 B/elem` storage |

### Single-Pass Pipeline Fusion (`Pipe`)

In `src/ops/pipe.rs`, `Pipe<'buf>` stores a single `expr: Expr` field initialized to `Expr::var("x")`. Each chained call (`.mul(2.0)`, `.add(1.0)`, `.relu()`, `.clamp(0.0, 15.0)`, `.map_expr(...)`) wraps `self.expr` in a new algebraic AST node without touching the GPU. Calling `.run()` lowers the full tree once through `KernelBody::Map1D`:

1. On **Linux DRM/GLES**, `emit_shader(spec, ShaderLang::GlslEs31)` generates one `#version 310 es` compute shader reading `src_buf[i]` once into a register and writing `dst_buf[i]` once.
2. On **macOS Metal 3**, `emit_shader(spec, ShaderLang::Metal3)` generates the equivalent `kernel void iron_main` with `[[buffer(N)]]` bindings and packed `IronUniforms`.
3. On **multi-core CPU**, `Pipe::run()` skips shader compilation completely and evaluates `self.expr.eval(&[("x", val)])` across host threads via `std::thread::scope`.

## 4.4 Low-Level Design: Ownership, Kernel Caching, and RAII Teardown

GPU driver contexts impose a strict teardown invariant: every GPU buffer (`GL_SHADER_STORAGE_BUFFER` or `MTLBuffer`) and compiled program (`GLuint` or `MTLComputePipelineState`) **must** be released before the owning EGL context or Metal device is destroyed. Violating this order causes driver segfaults on process exit.

The memory ownership graph in Figure 4-3 details the shared handles inside `src/runtime/` and `src/sci/`.

<figure>
<img src="figures/ch04_lld_memory_lifecycle.svg" alt="Low-level design diagram of thread-local ACTIVE_GPU, Rc GpuInner shared ownership, Buf Mat MatrixF16 layouts, and deterministic Drop teardown"/>
</figure>

### Ownership and Lifetime Contracts

1. **Zero Lifetime Parameters via `Rc<GpuInner>`:** `Gpu` wraps `Rc<GpuInner>`, and every `Buf<T>`, `Mat<T>`, `Matrix`, `MatrixF16`, and `Kernel` holds a cheap cloned `Gpu` handle. Callers can return GPU matrices from functions or store them in structs without fighting Rust lifetime annotations (`'gpu`).
2. **Thread-Local Lazy Initialization (`ACTIVE_GPU`):** `src/sci/mod.rs` stores `OnceCell<Gpu>` in thread-local storage. The first `Array` or `Matrix` construction probes Linux DRM/GLES or macOS Metal 3 once and caches the `Gpu` handle for all subsequent calls.
3. **Interior-Mutable Lazy Kernel Cache (`RefCell<BuiltinKernelCache>`):** `GpuInner` holds nine optional `RawKernel` slots (`add`, `sub`, `mul`, `div`, `saxpy`, `matmul_naive`, `matmul_tiled`, `matmul_reg32`, `matmul_f16_reg32`). Each shader compiles only when first requested, keeping cold startup latency minimal and subsequent dispatches free of compilation overhead.
4. **Deterministic Teardown Order:** Because every live `Buf<T>` and `Kernel` retains a strong `Rc` count on `GpuInner`, the reference count of `GpuInner` cannot reach zero while any GPU buffer or user kernel remains alive. When the last resource drops, `Buf::drop` frees its GPU buffer first; only afterward does `GpuInner::drop` release cached built-in kernels and tear down the underlying EGL/GBM or Metal context.

### Explicit Alignment and Watchdog Constants

To prevent magic numbers from scattering across dispatch code, `src/runtime/device.rs` defines all hardware alignment and watchdog invariants as named, documented constants:

| Constant | Value | Role in Low-Level Dispatch |
| :--- | :--- | :--- |
| `DEFAULT_WORKGROUP_1D` | `64` | Common multiple of 8-wide (Bifrost), 16-wide (Valhall), 32-wide (Metal), and 64-wide (RDNA) warps |
| `MATMUL_WORKGROUP_EDGE` | `8` | `8 x 8` (`64`-thread) 2D workgroup geometry for shared and register-tiled GEMM |
| `REG32_TILE_M` / `K` / `N` | `32` / `8` / `32` | Alignment multiples checked by `validate_matmul_shapes` and `resolve_matmul_tier` |
| `WATCHDOG_STRIPE_THRESHOLD_ROWS` | `1024` | Row threshold enabling `ROW_OFFSET` striping on Linux `BackendKind::LinuxGles` |
| `WATCHDOG_STRIPE_NAIVE_ROWS` | `128` | Row stripe height keeping slow `Naive` passes under the 500 ms `panfrost` timeout |
| `WATCHDOG_STRIPE_TILED_ROWS` | `256` | Row stripe height keeping large tiled passes responsive under the 500 ms timeout |

<div class="callout summary">
<span class="label">Chapter summary</span>

Ironwooda isolates all `unsafe` driver bindings inside `src/backend/` and `src/drm/`, replaces raw shader strings with closed algebraic sum types (`Expr`, `KernelBody`, `ShaderLang`, `Precision`), and uses `Rc<GpuInner>` to guarantee lifetime-free user ergonomics alongside strict RAII teardown ordering across Linux DRM/GLES, macOS Metal 3, and multi-core CPUs.

</div>
