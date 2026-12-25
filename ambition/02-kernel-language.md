# 02. Kernel Representation

*December 2026*

When an algorithm requires explicit thread coordinates, loops, shared-memory tiles, or custom indexing, `Expr` is intentionally too small. In `ironwooda 0.2.0`, that gap is filled by the `kernel!` macro in `src/dsl/mod.rs`. The macro collects typed buffer and uniform signatures cleanly, then calls `stringify!` on the kernel body and hands the raw text to `emit_body` in `src/dsl/codegen.rs`, which pastes the exact same string into both the GLSL and Metal outputs.

That shortcut worked well enough to ship a working prototype, yet it carries steep ergonomic and correctness costs. Because the body is pasted verbatim into two different shading languages, authors have to write in the narrow syntactic intersection of GLSL 3.10 ES and Metal Shading Language. A loop like `for (uint idx = 0u; idx < k; idx++)` compiles only by coincidence because `uint` and `0u` happen to be valid in both targets. Worse, no Rust parser checks the body at compile time: syntax mistakes surface only at runtime inside driver compile logs pointing at generated shader line numbers. Tools like `rustfmt` and `rust-analyzer` treat the block as an opaque token stream, Rust constants such as `MATMUL_WORKGROUP_EDGE` expand into undefined shader identifiers, and helper functions or composable kernel building blocks are impossible.

## Evaluating the Three Design Paths

Engineers often ask for "native Rust on the GPU", yet that phrase covers three very different architectures with distinct maintenance costs.

### 1. A Restricted Rust Subset Parsed by a Procedural Macro

In this design, a procedural macro parses the kernel body with `syn` into a typed statement AST (loops, mutable local variables, `if`/`else`, buffer indexing, shared tiles, barriers, and pure helper functions). A developer writes ordinary Rust syntax such as `for idx in 0..k` and `let mut sum = 0.0_f32;`, and the lowering pass emits idiomatic GLSL, MSL, Vulkan SPIR-V, or CUDA C.

Standard Rust parsing, formatting, and editor highlighting come along with the syntax, while the operational semantics remain owned by `ironwooda` (`a[i]` lowers to a device buffer load, `0..k` lowers to a counted hardware loop rather than a Rust `Iterator`, and `f32` maps to a hardware register lane). The tradeoff is clear: the project owns and maintains a small compiler front end, in exchange for complete control over every backend target and zero nightly compiler dependencies.

### 2. Full `rustc` Codegen (`rust-gpu` and NVIDIA `cuda-oxide`)

Projects such as `rust-gpu` and NVIDIA's `cuda-oxide` (to which the author of `ironwooda` contributed) compile genuine Rust MIR directly through `rustc` into SPIR-V or PTX. They deliver full Rust semantics and standard crate tooling, yet at a steep infrastructural price: pinned nightly toolchains, custom `rustc` codegen backends, and binary outputs tied to Vulkan or CUDA. Targeting GLES 3.1 and Metal from SPIR-V would require pulling in `spirv-cross` (a large C++ toolchain dependency that breaks `ironwooda`'s zero-dependency identity), and compiled GPU binaries still provide no automatic host CPU fallback.

### 3. Plain Rust Builder Combinators

A third option avoids procedural macros altogether by building statement trees with chained Rust methods, similar to how `Expr::var("x")` works today. Although dependency-free and type-safe, writing nested loops, shared-memory tiles, and register-blocked matrix kernels through builder calls quickly becomes unreadable compared to direct block syntax.

## What Crosses the Host-Device Boundary

No matter which front end is chosen, GPU hardware imposes hard semantic limits. Heap allocation (`Vec`, `String`), capturing closures, general recursion, dynamic trait objects, unwinding panics, and arbitrary host library calls have no place on a lockstep shader core. What crosses cleanly across every vendor is a disciplined computational core: typed scalars and small vectors (`f32`, `f16`, `u32`, `i32`, `vec4`), pure helper functions inlined or emitted into the target language (following CubeCL's kernel composition style), counted loops, mutable locals, structured conditionals, workgroup shared arrays, barriers, and atomic updates.

## Restoring the CPU Reference Oracle

One subtle weakness in `0.2.0` carries more weight than syntax ergonomics alone: `Backend::Cpu` currently rejects `Gpu::compile`. As a result, elementwise `Expr` kernels enjoy automatic CPU fallback and element-by-element numerical verification, whereas custom `kernel!` programs have no host reference at all.

Once `kernel!` lowers a `syn`-parsed Rust subset into a structured statement AST instead of raw text, the CPU backend can execute that AST directly across host threads using `std::thread::scope`. Every custom kernel (whether a register-tiled matrix multiply, a raymarching distance field, or a parallel reduction) regains the single property that makes `ironwooda` trustworthy: one program runs on both GPU and CPU, and their outputs are checked against each other.

## Decision

We will replace `stringify!` in `kernel!` with a small `syn`-parsed Rust subset lowered to a typed statement AST. That AST will emit GLSL 3.10 ES and Metal Shading Language (and later Vulkan/CUDA), while interpreting directly on the host CPU backend for fallback and verification. `Expr` remains unchanged as the lightweight algebraic layer for elementwise math and expression fusion. The same statement AST will then serve as the kernel-body representation inside the higher-level tensor graph IR planned for Stage 3.
