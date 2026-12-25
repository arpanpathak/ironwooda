# 02. Kernel Representation

*December 2026*

Algorithms that require explicit thread coordinates, counted loops, shared-memory tiles, or non-linear indexing fall outside the algebraic scope of `Expr`. In `ironwooda 0.2.0`, those workloads use the `kernel!` macro in `src/dsl/mod.rs`. The macro collects typed buffer and uniform signatures, turns the body token stream into text with `stringify!`, and passes that raw string to `emit_body` in `src/dsl/codegen.rs`, which inserts the identical text into both GLSL 3.10 ES and Metal Shading Language output.

That shortcut enabled early experimentation, yet it breaks down quickly beyond small examples. Because the identical body text is pasted verbatim into two distinct languages, kernel authors must stay inside the narrow syntactic intersection of GLSL 3.10 ES and MSL. A loop such as `for (uint idx = 0u; idx < k; idx++)` compiles only because `uint` and the `0u` suffix happen to be valid in both targets. No Rust front-end parser checks the body during compilation, so syntax mistakes surface only at runtime inside vendor shader logs pointing at generated line numbers. Formatters and editors such as `rustfmt` and `rust-analyzer` see an opaque token stream, Rust constants such as `MATMUL_WORKGROUP_EDGE` expand into undefined shader identifiers, and reusable device helper functions cannot be written. Most importantly, `Backend::Cpu` rejects `Gpu::compile`, leaving custom kernels with neither a CPU fallback nor an automated host reference.

## Evaluating the Design Space

Writing GPU kernels in Rust generally leads to one of three architectures, each with clear maintenance tradeoffs.

### A Restricted Rust Subset Parsed by a Procedural Macro

Under this approach, a procedural macro parses the kernel body with `syn` into a typed statement AST covering `let` bindings, counted `for idx in start..end` loops, `if`/`else` branches, `break`/`continue`/`return`, buffer indexing, workgroup shared arrays, execution barriers, and pure helper functions. The lowering pass then emits idiomatic GLSL 3.10 ES, MSL, SPIR-V, or CUDA C from that AST.

Standard Rust syntax checking, formatting, and editor highlighting apply naturally, while `ironwooda` retains full control over operational semantics (`a[i]` lowers to a device buffer load, `0..k` lowers to a counted hardware loop rather than a Rust `Iterator`, and `f32` maps to a register lane). The project maintains a compact front-end translator, and in return preserves stable-Rust builds, zero C++ dependencies, and uniform lowering across every backend.

### Full `rustc` Code Generation (`rust-gpu` and NVIDIA `cuda-oxide`)

Systems such as `rust-gpu` and NVIDIA's `cuda-oxide` (to which the author of `ironwooda` contributed) compile genuine Rust MIR through `rustc` into SPIR-V or PTX. They provide complete Rust semantics and crate tooling, at the cost of pinned nightly toolchains, custom `rustc` codegen backends, and binary outputs tied to Vulkan or CUDA. Targeting GLES 3.1 and Metal from SPIR-V would require pulling in `spirv-cross`, a large C++ dependency that contradicts `ironwooda`'s zero-dependency build, and compiled GPU binaries still require a separate execution story for host CPU fallback.

### Plain Rust Builder Combinators

Constructing statement trees through chained Rust methods avoids procedural macros and keeps the crate free of external dependencies, much like `Expr::var("x")` today. While sound for short expressions, writing nested loops, shared-memory tiles, and register-blocked accumulators through builder combinators quickly becomes verbose and difficult to inspect compared to structured block syntax.

## Kernel Execution Constraints

Regardless of front-end syntax, GPU hardware imposes firm semantic boundaries. Heap allocation (`Vec`, `String`), capturing closures, general recursion, dynamic trait dispatch, unwinding panics, and arbitrary host library calls cannot run inside a lockstep warp. The portable computational subset consists of typed scalars and short vectors (`f32`, `f16`, `u32`, `i32`, `vec4`), pure composable helper functions (following CubeCL's kernel composition model), counted loops, mutable local variables, structured conditionals, workgroup shared arrays, execution barriers, and atomic updates.

## Restoring CPU Verification for Custom Kernels

Ergonomics alone would not justify maintaining a parser; numerical verification does. In `0.2.0`, `Expr::eval` executes every elementwise kernel on the host CPU so GPU outputs are checked against a single source of truth. Lowering the `syn`-parsed Rust subset to a structured statement AST allows `src/backend/cpu.rs` to interpret that exact AST across host threads via `std::thread::scope`. Custom matrix kernels, reductions, and 2D procedural shaders then regain both automatic CPU fallback and element-by-element numerical verification.

## Decision

We will replace `stringify!` in `kernel!` with a `syn`-parsed Rust subset lowered to a typed statement AST. That AST shall emit GLSL 3.10 ES and Metal Shading Language (and later SPIR-V and CUDA C) while interpreting directly on the host CPU backend. `Expr` remains unchanged for lightweight elementwise math and expression fusion, while the statement AST becomes the shared kernel-body representation inside the Stage 3 tensor graph IR.
