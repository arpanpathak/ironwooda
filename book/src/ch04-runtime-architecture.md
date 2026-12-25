# 4. Runtime Architecture and Low-Level Design (LLD)

<img class="plate" src="art/ch04-plate.svg" alt="Section 04: Runtime Architecture, Low-Level Design, algebraic expression IR, and memory lifecycle">

Writing a GPU program directly against OpenGL ES or Metal APIs quickly turns a five-line mathematical formula into three hundred lines of platform-specific setup: loading dynamic symbols, creating headless EGL or Metal contexts, allocating buffers, binding slot indices, compiling text shaders, checking info logs, and tearing every object down in the exact order the driver expects. Worse, every line of that boilerplate ties the algorithm to one operating system and one shading language.

Good systems engineering hides driver ceremony without hiding hardware reality. In `ironwooda`, we divide the crate into six crisp modules so that high-level scientific and graphics code never sees raw C pointers, while all `unsafe` Foreign Function Interface (`FFI`) calls stay isolated inside `src/backend/` and `src/drm/`.

## 4.1 Layered Crate Architecture

Figure 4-1 maps the complete dependency graph of `ironwooda`, and Table 4-1 summarizes the public responsibility of every directory under `src/`.

<figure>
<img src="figures/ch04_architecture.svg" alt="Modular architecture of Ironwooda separating scientific Rust types from Linux DRM/GLES, macOS Metal 3, multi-core CPU, and bare-metal Panfrost DRM backends"/>
</figure>

**Table 4-1. Directory and responsibility map of the `ironwooda` crate.**

| Directory / File | Public Types and Constants | Architectural Responsibility |
| :--- | :--- | :--- |
| `src/sci/` | `Array`, `Matrix`, `MatrixF16`, `Precision`, `array!`, `matrix!`, `default_gpu`, `device_info` | High-level vectors, `f32`/`f16x2` matrices, named-parameter macros, operators, and formatting |
| `src/dsl/` | `Expr`, `UnaryOp`, `BinOp`, `CmpOp`, `Cond`, `KernelBody`, `ShaderLang`, `KernelSpec`, `kernel!` | Algebraic expression AST, custom thread-indexed `kernel!` specs, and codegen to GLSL 3.10 ES, Metal 3, and CPU |
| `src/ops/` | `Pipe`, `F16_MAX_FINITE`, `pack_f16x2`, `unpack_f16x2`, GEMM shaders | Single-pass fused chains over `Expr`, IEEE 754 binary16 packing, and 4-tier matrix shaders |
| `src/core/` | `Dim3`, `Grid`, `Uniform`, `UniformArgs` | 3D launch geometry and typed scalar uniform arguments |
| `src/runtime/` | `Gpu`, `Buf<T>`, `Mat<T>`, `Kernel`, `MatmulAlgo`, `REG32_TILE_*`, `WATCHDOG_STRIPE_*` | Hardware-agnostic compute facade, lazy kernel cache, and watchdog row striping |
| `src/backend/` | `BackendKind`, `DeviceInfo`, `CPU_PARALLEL_*` | Dynamic `dlopen(3)` Linux GBM/EGL/GLES 3.1, macOS Metal 3 Objective-C FFI, and multi-core host CPU |
| `src/drm/` | `MaliDrmDevice`, `MaliBuffer`, `MaliInfo`, `MaliJobHeader` | Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 descriptors |
| `src/error.rs` | `GpuError` | Structured `?` error propagation and Mali hardware fault decoding |

Notice one deliberate constraint visible in `Cargo.toml`: `ironwooda` has **zero external Cargo dependencies**. Both GPU backends load system driver libraries at runtime via `dlopen(3)` (`libgbm.so.1`, `libEGL.so.1`, `libGLESv2.so.2` on Linux; `Metal.framework`, `Foundation.framework`, and `libobjc.A.dylib` on macOS). A student can clone the repository on a fresh Linux board or MacBook and run `cargo run --release --example matmul` without installing C++ toolchains, SDK headers, or CMake build scripts.

## 4.2 Scientific Value Types and Expressive Examples

The top layer (`src/sci/`) binds automatically to a thread-local GPU handle on first use, falling back cleanly to multi-core host CPU threads if no hardware GPU is present:

- **`Array` and `array!`:** 1D GPU-resident `f32` vectors supporting standard Rust operators (`+`, `-`, `*`, `/`), chainable math methods (`.sin`, `.cos`, `.exp`, `.relu`, `.softmax`, `.norm`), and named constructors such as `array!(start = 0.0, end = PI, steps = 6)`.
- **`Matrix`, `MatrixF16`, and `matrix!`:** 2D row-major matrices supporting literal syntax (`matrix![[1.0, 2.0], [3.0, 4.0]]`), named constructors (`matrix!(rows = 64, cols = 64, fill = 0.25)`), automatic dispatch to `32 x 32` register-tiled kernels when aligned (`m % 32 == 0, k % 8 == 0, n % 32 == 0`), bounds-checked `8 x 8` shared-memory fallback for arbitrary shapes, and packed half-precision storage via `.to_f16()`.

### Example: Lambertian Diffuse Lighting Across a Surface Normal Field

In 3D computer graphics, **Lambertian shading** determines how bright a surface patch appears under a directional light source. Given unit surface normal vectors \\(\vec{n}\\) (stored as the rows of an `N x 3` matrix) and a unit light direction \\(\vec{l}\\) (a `3 x 1` column vector), brightness equals the clamped dot product \\(\max(0, \vec{n} \cdot \vec{l})\\).

Using `ironwooda`, we compute diffuse illumination across thousands of surface normals in three lines of linear algebra and activation math:

```rust
use ironwooda::{Array, matrix};

fn shade_surface_normals() {
    // Four unit surface normals facing +Z, +X, 45 deg between +X/+Z, and away (-Z).
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let normals = matrix![
        [0.0,       0.0,  1.0],
        [1.0,       0.0,  0.0],
        [inv_sqrt2, 0.0,  inv_sqrt2],
        [0.0,       0.0, -1.0],
    ];

    // Unit directional light arriving from slightly above and right (+X, +Z).
    let light_dir = matrix![
        [inv_sqrt2],
        [0.0],
        [inv_sqrt2],
    ];

    // Step 1: Parallel dot product for every surface patch (N x 3) * (3 x 1) -> (N x 1).
    let n_dot_l = normals.matmul(&light_dir);

    // Step 2: Clamp back-facing surfaces (negative dot products) to 0.0 with ReLU,
    //         and add 0.15 ambient light capped at 1.0.
    let intensity = Array::from_slice(&n_dot_l.to_vec())
        .relu()
        .add(0.15)
        .clamp(0.0, 1.0);

    println!("Surface brightness = {intensity}");
}
```

That small listing highlights a unifying lesson of parallel computing: the dot product and rectified clamp (`relu`) used to illuminate a 3D mesh in computer graphics are the exact same linear algebra and activation primitives that form a neural network layer.

## 4.3 Low-Level Design: Programs as Data (`Expr` AST and Multi-Target Lowering)

A classic idea in compiler design is to represent mathematical formulas as **data** rather than raw text. If a library embeds raw GLSL strings inside Rust functions, typos are discovered only at runtime on Linux, and every formula must be duplicated in Metal Shading Language for macOS and again in Rust for CPU fallback.

In `src/dsl/`, `ironwooda` replaces raw shader strings for elementwise operations with closed Rust algebraic sum types (`enum`s): `Expr`, `UnaryOp`, `BinOp`, `CmpOp`, `Cond`, `KernelBody`, and `ShaderLang` (Figure 4-2 and Table 4-2).

<figure>
<img src="figures/ch04_lld_ast_codegen.svg" alt="Low-level design diagram of the Expr and KernelBody algebraic sum types lowering to GLSL 3.10 ES, Metal 3, and CPU evaluation"/>
</figure>

**Table 4-2. Algebraic sum types in `src/dsl/` and their compile-time guarantees.**

| Sum Type | Variants | Compile-Time Guarantee |
| :--- | :--- | :--- |
| `Expr` | `Var(&'static str)`, `Lit(f32)`, `Unary`, `Binary`, `Clamp`, `Select` | Rust operator overloads (`+`, `-`, `*`, `/`) build type-checked expression trees |
| `UnaryOp` | `Neg`, `Abs`, `Sqrt`, `Exp`, `Sin`, `Cos`, `Tanh`, `Relu`, `Sigmoid`, `Square` | Exhaustive `match` keeps GLSL emission, MSL emission, and CPU `eval` locked in sync |
| `BinOp` | `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max` | Eliminates untyped string switches across `Pipe` and binary vector kernels |
| `CmpOp` | `Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne` | Lowers `Expr::select` into branchless ternary selection with zero warp divergence |
| `KernelBody` | `Map1D`, `Zip1D`, `Tabulate1D`, `Tabulate2D`, `Custom` | Generates automatic bounds checks (`if (idx < n)`) for structured ops alongside `kernel!` |
| `ShaderLang` | `GlslEs31`, `Metal3` | Isolates every GLSL vs. MSL syntax detail inside `src/dsl/codegen.rs` |
| `Precision` | `F32`, `F16` | Distinguishes `4 B/elem` and `2 B/elem` storage explicitly without boolean flags |

### Tracing One Expression Tree Across Three Targets

Consider the Rust expression `(x * 2.0 + 1.0).relu()`, constructed with `let x = Expr::var("x");`. In memory, Rust builds a compact tree of four nodes:

```text
Unary(Relu)
  └─ Binary(Add)
       ├─ Binary(Mul, Var("x"), Lit(2.0))
       └─ Lit(1.0)
```

From that single tree, three execution paths emerge automatically:

1. **Linux GLSL 3.10 ES (`ShaderLang::GlslEs31`):** `emit_glsl` emits `max(((x * 2.0) + 1.0), 0.0)` inside a `#version 310 es` compute shader reading `layout(std430, binding = 0)` storage buffers.
2. **macOS Metal 3 (`ShaderLang::Metal3`):** `emit_msl` emits the identical formula inside `kernel void iron_main` using `device const float*` pointers and a packed `IronUniforms` struct.
3. **Host Multi-Core CPU (`Expr::eval`):** `src/backend/cpu.rs` skips shader compilation altogether and walks the tree directly in Rust across `std::thread::scope` workers.

Because the CPU target evaluates the exact same AST that generated the GPU shader, every unit test gains an automatic numerical reference oracle.

### Why Kernel Fusion (`Pipe`) Matters on Memory-Bound Hardware

Recall the Roofline analysis from Section 2.5: elementwise math has very low operational intensity. Suppose a programmer transforms a 1-million-element `Buf<f32>` (`4 MB`) through four sequential steps: multiply by `2.0`, add `1.0`, apply `relu`, and clamp to `[0.0, 15.0]`.

- **Unfused (4 separate dispatches):** Each step reads `4 MB` from DRAM and writes `4 MB` back to DRAM. Total traffic across four passes is **`32 MB`**, plus four kernel launch synchronizations.
- **Fused (`Buf::pipe()`):** Inside `src/ops/pipe.rs`, each chained method wraps `self.expr` in a new `Expr` node without launching anything on the GPU. Calling `.run()` lowers the full tree into **one** compute kernel that loads each float from DRAM once into a register, runs all four operations at register speed, and writes the final value back to DRAM once. Total traffic drops from `32 MB` to **`8 MB`** (a `4x` bandwidth reduction):

```rust
use ironwooda::{GpuError, gpu};

fn fused_activation_pipeline(values: &[f32]) -> Result<Vec<f32>, GpuError> {
    let device = gpu()?;
    let input = device.buf(values)?;

    // All four stages fold into one Expr tree and execute in a single GPU pass.
    let output = input
        .pipe()
        .mul(2.0)
        .add(1.0)
        .relu()
        .clamp(0.0, 15.0)
        .run()?;

    output.read()
}
```

Note an important distinction in version `0.2.0`: `Buf::pipe()` fuses all chained steps into one GPU dispatch, whereas chaining methods directly on the high-level `Array` type currently calls `Pipe::run()` after each method. Moving `Array` onto a lazy graph and caching compiled `Pipe` shaders by structural hash are scheduled in Stages 0 and 3 of the project roadmap (`ambition/05-roadmap.md`).

### Escape Hatch: Custom Thread-Indexed Kernels (`kernel!`)

Algebraic expression trees cover elementwise maps and 2D tabulations cleanly, yet algorithms with explicit loops, indirect indexing, or neighbor stencils require direct thread coordinates. For those workloads, the `kernel!` macro generates both GLSL and Metal headers around a thread-indexed body (`|tid|` for 1D grids, `|col, row|` for 2D grids), as demonstrated in `examples/kernel.rs`.

## 4.4 Low-Level Design: Ownership, Caching, and Deterministic Teardown

GPU drivers impose a strict memory-safety rule that trips up many C and Rust wrappers: **every device buffer (`GL_SHADER_STORAGE_BUFFER` or `MTLBuffer`) and every compiled program (`GLuint` or `MTLComputePipelineState`) must be destroyed before the owning EGL context or Metal device closes.** If a global GPU context drops while a `Matrix` still sits on the stack, the `Drop` implementation of that `Matrix` calls into a dead driver handle and crashes the process with a segmentation fault.

The ownership graph in Figure 4-3 prevents that bug at the type-system level without forcing lifetime parameters (`Matrix<'gpu>`) onto user code.

<figure>
<img src="figures/ch04_lld_memory_lifecycle.svg" alt="Low-level design diagram of thread-local ACTIVE_GPU, Rc GpuInner shared ownership, Buf Mat MatrixF16 layouts, and deterministic Drop teardown"/>
</figure>

Four design mechanisms work together inside `src/runtime/device.rs` and `src/sci/mod.rs`:

1. **Shared Ownership via `Rc<GpuInner>`:** `Gpu` is a lightweight cloneable wrapper around `Rc<GpuInner>`. Every `Buf<T>`, `Mat<T>`, `Matrix`, `MatrixF16`, and `Kernel` stores a cloned `Gpu` handle. Callers can return matrices from functions freely with zero lifetime annotations.
2. **Thread-Local Lazy Initialization (`ACTIVE_GPU`):** `src/sci/mod.rs` keeps a `thread_local! { static ACTIVE_GPU: OnceCell<Gpu> }`. The first call to `array!`, `matrix!`, or `device_info()` probes Linux DRM/GLES or macOS Metal 3 once and reuses that handle for the lifetime of the thread.
3. **Lazy Built-In Kernel Cache (`RefCell<BuiltinKernelCache>`):** Compiling shaders takes milliseconds. `GpuInner` holds nine optional `RawKernel` slots (`add`, `sub`, `mul`, `div`, `saxpy`, and the four matrix tiers) and compiles each kernel only on its first actual invocation.
4. **Guaranteed Drop Ordering:** Because every live `Buf<T>` and `Kernel` holds a strong `Rc` pointer to `GpuInner`, Rust's reference counter makes it structurally impossible for `GpuInner::drop` to execute while any buffer or kernel remains alive. Buffers release first, then `GpuInner::drop` deletes cached built-in programs, and only then does the backend close the EGL/GBM or Metal context.

### Named Dispatch Constants

Rather than scattering magic numbers like `8`, `32`, `64`, or `256` across modules, `src/runtime/device.rs` centralizes every hardware geometry and watchdog constant (Table 4-3).

**Table 4-3. Alignment and watchdog dispatch constants in `src/runtime/device.rs`.**

| Constant | Value | Role in Low-Level Dispatch |
| :--- | :--- | :--- |
| `DEFAULT_WORKGROUP_1D` | `64` | Common multiple of 8-wide (Bifrost), 16-wide (Valhall), 32-wide (Metal), and 64-wide (RDNA) warps |
| `MATMUL_WORKGROUP_EDGE` | `8` | `8 x 8` (`64`-thread) 2D workgroup geometry for shared-tiled and register-tiled GEMM |
| `REG32_TILE_M` / `K` / `N` | `32` / `8` / `32` | Alignment multiples checked by `validate_matmul_shapes` and `resolve_matmul_tier` |
| `WATCHDOG_STRIPE_THRESHOLD_ROWS` | `1024` | Row threshold enabling `ROW_OFFSET` striping on Linux `BackendKind::LinuxGles` |
| `WATCHDOG_STRIPE_NAIVE_ROWS` | `128` | Row stripe height keeping baseline passes below the 500 ms `panfrost` timeout |
| `WATCHDOG_STRIPE_TILED_ROWS` | `256` | Row stripe height keeping tiled passes below the 500 ms timeout |

<div class="callout summary">
<span class="label">Key Takeaways</span>

Representing elementwise math as a closed algebraic AST (`Expr`) allows one Rust formula to lower cleanly to GLSL 3.10 ES, Apple Metal 3, and a host CPU verification oracle. Folding chains in `Pipe` eliminates intermediate DRAM round-trips, isolating `unsafe` FFI inside `src/backend/` and `src/drm/` keeps application code safe, and `Rc<GpuInner>` guarantees deterministic driver teardown order across platforms.

</div>
