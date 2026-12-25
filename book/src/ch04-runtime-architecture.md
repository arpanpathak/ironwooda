# 4. Runtime Architecture and Low-Level Design (LLD)

<img class="plate" src="art/ch04-plate.svg" alt="Section 04: Runtime Architecture, Low-Level Design, algebraic expression IR, and memory lifecycle">

Writing GPU code directly against OpenGL ES or Metal buries simple numerical math under hundreds of lines of setup: loading dynamic library symbols, initializing headless contexts, binding buffer slots, compiling text shaders, and freeing objects in the exact sequence the driver expects. Even worse, embedding raw shader strings locks every formula to one operating system and one vendor language.

In `ironwooda`, separating high-level scientific types (`src/sci/`) from an algebraic expression intermediate representation (`src/dsl/`), tiled matrix shaders (`src/ops/`), reference-counted device ownership (`src/runtime/`), and isolated FFI backends (`src/backend/`, `src/drm/`) allows identical Rust code to execute across Linux DRM/Mali, macOS Metal 3, and multi-core host CPUs.

## 4.1 High-Level Crate Architecture

Every directory under `src/` owns one clear responsibility (Figure 4-1). All `unsafe` C and Objective-C FFI bindings stay confined to `src/backend/` and `src/drm/`, while `Cargo.toml` declares zero external dependencies. Rather than linking against vendor SDK headers during compilation, both GPU backends load system libraries at runtime through `dlopen(3)` (`libgbm.so.1`, `libEGL.so.1`, and `libGLESv2.so.2` on Linux; `Metal.framework`, `Foundation.framework`, and `libobjc.A.dylib` on macOS).

<figure>
<img src="figures/ch04_architecture.svg" alt="Modular architecture of Ironwooda separating scientific Rust types from Linux DRM/GLES, macOS Metal 3, multi-core CPU, and bare-metal Panfrost DRM backends"/>
</figure>

**Table 4-1. Directory and responsibility map of the `ironwooda` crate.**

| Directory / File | Public Types and Constants | Architectural Responsibility |
| :--- | :--- | :--- |
| `src/sci/` | `Array`, `Matrix`, `MatrixF16`, `Precision`, `array!`, `matrix!`, `default_gpu`, `device_info` | High-level vectors, `f32`/`f16x2` matrices, named-parameter macros, operators, and formatting |
| `src/dsl/` | `Expr`, `UnaryOp`, `BinOp`, `CmpOp`, `Cond`, `KernelBody`, `ShaderLang`, `KernelSpec`, `kernel!` | Algebraic expression AST, custom thread-indexed `kernel!` specs, and codegen to GLSL 3.10 ES, Metal 3, and CPU |
| `src/ops/` | `Pipe`, `F16_MAX_FINITE`, `pack_f16x2`, `unpack_f16x2`, GEMM shaders | Single-pass fused chains over `Expr`, IEEE 754 binary16 packing, and 4-tier GEMM kernels |
| `src/core/` | `Dim3`, `Grid`, `Uniform`, `UniformArgs` | 3D launch geometry and typed scalar uniform collection |
| `src/runtime/` | `Gpu`, `Buf<T>`, `Mat<T>`, `Kernel`, `MatmulAlgo`, `REG32_TILE_*`, `WATCHDOG_STRIPE_*` | Hardware-agnostic compute facade, lazy kernel cache, and watchdog row striping |
| `src/backend/` | `BackendKind`, `DeviceInfo`, `CPU_PARALLEL_*` | Dynamic `dlopen(3)` Linux GBM/EGL/GLES 3.1, macOS Metal 3 Objective-C FFI, and multi-core host CPU |
| `src/drm/` | `MaliDrmDevice`, `MaliBuffer`, `MaliInfo`, `MaliJobHeader` | Direct Linux `panfrost` DRM `ioctl(2)` submission and Bifrost v7 descriptors |
| `src/error.rs` | `GpuError` | Unified `?` error propagation and Mali hardware fault decoding |

## 4.2 Scientific Value Types and Cross-Domain Example

The top layer (`src/sci/`) binds automatically to a thread-local GPU handle on first use, falling back to multi-core host CPU threads when no GPU is accessible. `Array` (`array!`) provides 1D `f32` vectors with Rust operators (`+`, `-`, `*`, `/`) and chainable math methods (`.sin`, `.cos`, `.exp`, `.relu`, `.softmax`, `.norm`). `Matrix` and `MatrixF16` (`matrix!`) provide 2D row-major matrices with automatic `32 x 32` register-tiled dispatch when aligned (`m % 32 == 0, k % 8 == 0, n % 32 == 0`), bounds-checked `8 x 8` shared-memory fallback for arbitrary shapes, and packed half-precision storage via `.to_f16()`.

### Example 4-1. Lambertian Diffuse Shading Across Surface Normals

In 3D computer graphics, Lambertian diffuse intensity for a surface with unit normal vector \\(\vec{n}\\) illuminated by a directional light along unit vector \\(\vec{l}\\) is \\(I = \text{clamp}(\max(0, \vec{n} \cdot \vec{l}) + I_{\text{ambient}}, 0, 1)\\). Packing `N` surface normals into an `N x 3` matrix computes illumination across all vertices with one matrix-vector product followed by rectified clamping:

```rust
use ironwooda::{Array, matrix};

fn compute_lambertian_intensity() {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    let normals = matrix![
        [0.0,       0.0,  1.0],
        [1.0,       0.0,  0.0],
        [inv_sqrt2, 0.0,  inv_sqrt2],
        [0.0,       0.0, -1.0],
    ];

    let light_dir = matrix![
        [inv_sqrt2],
        [0.0],
        [inv_sqrt2],
    ];

    let n_dot_l = normals.matmul(&light_dir);
    let intensity = Array::from_slice(&n_dot_l.to_vec())
        .relu()
        .add(0.15)
        .clamp(0.0, 1.0);

    println!("Diffuse intensity = {intensity}");
}
```

The identical dot-product and rectified linear (`relu`) operations serve both 3D surface shading and dense neural-network layers.

## 4.3 Low-Level Design: Algebraic Expression AST and Multi-Target Lowering

Suppose a library supports `10` math operations across `3` execution targets (Linux GLSL, macOS Metal, and host CPU). Writing each combination by hand demands `30` separate functions, and a syntax error inside one GLSL string goes unnoticed until it runs on a Linux board.

Compiler design avoids that `N * M` explosion by splitting the problem into `N + M`: represent mathematical formulas as a small typed **Abstract Syntax Tree (`AST`)** in Rust, then write one translator per target back end. Inside `src/dsl/`, closed Rust sum types (`Expr`, `UnaryOp`, `BinOp`, `CmpOp`, `Cond`, `KernelBody`, `ShaderLang`) represent elementwise formulas as data (Figure 4-2 and Table 4-2), while `kernel!` and `KernelBody::Custom` handle explicit thread-indexed loops.

<figure>
<img src="figures/ch04_lld_ast_codegen.svg" alt="Low-level design diagram of the Expr and KernelBody algebraic sum types lowering to GLSL 3.10 ES, Metal 3, and CPU evaluation"/>
</figure>

**Table 4-2. Algebraic sum types in `src/dsl/` and their compile-time invariants.**

| Sum Type | Variants | Compile-Time Invariant |
| :--- | :--- | :--- |
| `Expr` | `Var(&'static str)`, `Lit(f32)`, `Unary`, `Binary`, `Clamp`, `Select` | Operator overloads (`+`, `-`, `*`, `/`) construct type-checked AST nodes |
| `UnaryOp` | `Neg`, `Abs`, `Sqrt`, `Exp`, `Sin`, `Cos`, `Tanh`, `Relu`, `Sigmoid`, `Square` | Exhaustive `match` keeps GLSL emission, MSL emission, and CPU `eval` synchronized |
| `BinOp` | `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max` | Eliminates string-based operator dispatch across `Pipe` and `Gpu::run_binary_op` |
| `CmpOp` | `Lt`, `Le`, `Gt`, `Ge`, `Eq`, `Ne` | Lowers `Expr::select` to branchless conditional selection without warp divergence |
| `KernelBody` | `Map1D`, `Zip1D`, `Tabulate1D`, `Tabulate2D`, `Custom` | Automatic bounds checks (`if (idx < n)`) for structured ops plus custom `kernel!` bodies |
| `ShaderLang` | `GlslEs31`, `Metal3` | Isolates all GLSL vs. MSL syntax differences inside `src/dsl/codegen.rs` |
| `Precision` | `F32`, `F16` | Explicit `4 B/elem` vs. `2 B/elem` storage selection without boolean flags |

### Lowering One Expression Tree to Three Targets

For `let x = Expr::var("x");` and `(x * 2.0 + 1.0).relu()`, Rust builds a four-node tree:

```text
Unary(Relu)
  └─ Binary(Add)
       ├─ Binary(Mul, Var("x"), Lit(2.0))
       └─ Lit(1.0)
```

One tree lowers deterministically to three targets:

1. **Linux DRM/GLES (`ShaderLang::GlslEs31`):** `emit_glsl` generates `#version 310 es` compute source evaluating `max(((x * 2.0) + 1.0), 0.0)` over `layout(std430, binding = N)` buffers.
2. **macOS Metal 3 (`ShaderLang::Metal3`):** `emit_msl` generates `kernel void iron_main` with `[[buffer(N)]]` bindings and packed `IronUniforms`.
3. **Multi-Core Host CPU (`Expr::eval`):** `src/backend/cpu.rs` skips shader compilation and evaluates the tree directly across `std::thread::scope` workers, giving every GPU operator a built-in host reference for numerical verification.

### Single-Pass Pipeline Fusion (`Pipe`)

Because elementwise kernels sit on the memory-bandwidth slope of the Roofline (Section 2.5), DRAM traffic determines runtime. Imagine running four steps in a row (multiply, add, `relu`, `clamp`) over a `4 MB` buffer (`1,000,000` `f32` elements). Launching four separate GPU kernels forces the hardware to read `4 MB` and write `4 MB` four times (`32 MB` of DRAM traffic and four host synchronizations).

In `src/ops/pipe.rs`, `Buf::pipe()` avoids those round-trips by folding every chained method into one `Expr` tree without launching anything on the GPU. Calling `Pipe::run()` compiles one compute kernel that loads each float once into a register, evaluates all four operations at register speed, and writes the final `4 MB` back once (`8 MB` total, a `4x` bandwidth reduction):

```rust
use ironwooda::{GpuError, gpu};

fn fused_activation(values: &[f32]) -> Result<Vec<f32>, GpuError> {
    let device = gpu()?;
    let input = device.buf(values)?;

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

In version `0.2.0`, `Buf::pipe()` fuses chained operations into one dispatch, whereas chained methods on `Array` call `Pipe::run()` eagerly at each step. Generalizing lazy fusion across `Array` and caching `Pipe` shaders by structural hash are tracked in `ambition/05-roadmap.md`.

## 4.4 Low-Level Design: Resource Ownership, Caching, and RAII Teardown

Both OpenGL ES and Metal impose a strict shutdown rule: every device buffer (`GL_SHADER_STORAGE_BUFFER` or `MTLBuffer`) and every compiled program (`GLuint` or `MTLComputePipelineState`) shall be freed *before* the owning EGL context or Metal device closes. If a program drops the GPU context at exit while a `Matrix` still lives in a local variable, that matrix's destructor calls into a freed driver handle and crashes with a segmentation fault.

In Rust, `Rc<GpuInner>` makes that ordering bug impossible without forcing `'gpu` lifetime parameters onto user code (Figure 4-3). Every `Buf<T>`, `Mat<T>`, `Matrix`, `MatrixF16`, and `Kernel` stores a cloned `Gpu` handle containing a strong `Rc` pointer to `GpuInner`. As long as even one buffer remains alive, the reference count stays above zero and `GpuInner::drop` cannot run. Only after the final buffer drops and calls `glDeleteBuffers` or `[MTLBuffer release]` does the reference count hit zero, triggering `GpuInner::drop` to free cached built-in kernels and close the backend context.

Meanwhile, `src/sci/mod.rs` keeps a thread-local `OnceCell<Gpu>` (`ACTIVE_GPU`) so the first `Array` or `Matrix` call initializes the active GPU once per thread, and `RefCell<BuiltinKernelCache>` inside `GpuInner` compiles each of the nine built-in arithmetic and matrix kernels lazily on first use.

<figure>
<img src="figures/ch04_lld_memory_lifecycle.svg" alt="Low-level design diagram of thread-local ACTIVE_GPU, Rc GpuInner shared ownership, Buf Mat MatrixF16 layouts, and deterministic Drop teardown"/>
</figure>

Hardware alignment multiples and watchdog stripe limits are centralized as named constants in `src/runtime/device.rs` (Table 4-3).

**Table 4-3. Alignment and watchdog dispatch constants in `src/runtime/device.rs`.**

| Constant | Value | Role in Low-Level Dispatch |
| :--- | :--- | :--- |
| `DEFAULT_WORKGROUP_1D` | `64` | Common multiple of 8-wide (Bifrost), 16-wide (Valhall), 32-wide (Metal), and 64-wide (RDNA) warps |
| `MATMUL_WORKGROUP_EDGE` | `8` | `8 x 8` (`64`-thread) 2D workgroup geometry for shared and register-tiled GEMM |
| `REG32_TILE_M` / `K` / `N` | `32` / `8` / `32` | Alignment multiples checked by `validate_matmul_shapes` and `resolve_matmul_tier` |
| `WATCHDOG_STRIPE_THRESHOLD_ROWS` | `1024` | Row threshold enabling `ROW_OFFSET` striping on Linux `BackendKind::LinuxGles` |
| `WATCHDOG_STRIPE_NAIVE_ROWS` | `128` | Row stripe height keeping baseline passes below the 500 ms `panfrost` timeout |
| `WATCHDOG_STRIPE_TILED_ROWS` | `256` | Row stripe height keeping large tiled passes below the 500 ms timeout |

<div class="callout summary">
<span class="label">Summary</span>

All `unsafe` driver bindings stay isolated inside `src/backend/` and `src/drm/`. Closed algebraic sum types (`Expr`, `KernelBody`, `ShaderLang`, `Precision`) decouple front-end math from GLSL 3.10 ES, Metal 3, and host CPU lowering, `Pipe` eliminates intermediate DRAM round-trips, and `Rc<GpuInner>` enforces deterministic RAII teardown order across platforms.

</div>
