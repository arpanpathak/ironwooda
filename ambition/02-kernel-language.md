# 02 · Kernel representation

December 2026

The `kernel!` macro (`src/dsl/mod.rs`) stringifies its body, and `emit_body` (`src/dsl/codegen.rs`) pastes the resulting text into both the GLSL and the MSL output. The body a developer writes is therefore neither language but a third thing: the hand-guessed intersection of the two, a dialect that exists nowhere and is validated by nothing until a driver compiler rejects it. `for (uint idx = 0u; idx < k; idx++)` compiles only because `uint` and the `0u` suffix happen to be legal in both targets, and the intersection is narrow and entirely unspoken.

The consequences follow from the mechanism. Syntax errors surface as driver compile logs pointing at shader line numbers; rustfmt and rust-analyzer see an opaque token stream; Rust constants cannot appear, since `stringify!` emits the identifier text and `MATMUL_WORKGROUP_EDGE` becomes an undefined shader symbol; helper functions and kernel composition are impossible.

## Options

The phrase "native Rust" carries two meanings, and the distinction decides the design.

**Grammar without semantics.** A procedural macro parses the body with `syn` and lowers a restricted subset to GLSL and MSL: the developer writes `for idx in 0..k` and `let mut sum = 0.0_f32`, and the macro turns the range into a counting loop and the `let` into a shader float. The Rust parser, formatter, and editor support come free, while the semantics remain the macro's own (`a[...]` is a buffer load, `0..k` is not an `Iterator`, `f32` is a GPU lane). The price is a translator the project owns and maintains.

**Grammar with semantics.** rust-gpu and NVIDIA's cuda-oxide compile genuine Rust through rustc into SPIR-V or PTX, delivering real tooling and real semantics at the cost of nightly toolchains, custom codegen backends, and output that assumes Vulkan or CUDA. Reaching the current GLES and Metal targets would demand spirv-cross, a C++ binary dependency that breaks the zero-dependency identity, plus a separate CPU-fallback story, because compiled kernels do not run on host threads. The project author contributed to cuda-oxide; the territory is known, and knowing it is why this project chose the small path.

**Builder combinators.** A third route avoids macros entirely by constructing kernel statement trees in ordinary Rust, as `Expr::var("x")` does today. The approach is correct and dependency-free, but string-named variables make it unusable beyond a handful of kernels.

## What cannot cross

No variant carries heap allocation, `Vec` and `String`, capturing closures, recursion, trait dispatch, panics, or calls into ordinary Rust libraries to the GPU. What crosses in every variant: pure functions written in the subset and lowered to GLSL or MSL functions (CubeCL-style kernel composition), arithmetic, loops, mutable lets, `if`, match-as-switch, `break`, `continue`, and `return`.

## The CPU reference

The CPU backend rejects `Gpu::compile` outright, so custom kernels have no host reference implementation today: `Expr::eval` serves as the reference for the elementwise tier, and the kernel tier has none. If the macro builds a statement AST, the CPU backend can interpret that AST across host threads, restoring the property that gives the project its verification credibility: the same program runs on GPU and CPU, and the two results must agree. Ergonomics argue for Rust syntax; correctness argues louder.

## Decision

Replace `stringify!` with a `syn`-parsed Rust subset that lowers to a statement AST emitted to GLSL, emitted to MSL, and interpreted on the CPU. Keep `Expr` unchanged, because for elementwise math it is already native Rust in the sense that matters. Study CubeCL for kernel composition and borrow the ideas rather than the dependency. Revisit rust-gpu or cuda-oxide only if a Vulkan or CUDA backend and a nightly toolchain ever arrive.

The statement AST carries a second use: loops, shared-memory tiles, and reductions are where attention and layer-normalization kernels will live, and the AST built for this macro is the basis of the graph IR identified in Document 01.
