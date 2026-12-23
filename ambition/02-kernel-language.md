# 02 · Kernel representation

December 2026

## 1 Current mechanism

The kernel! macro (src/dsl/mod.rs) stringifies its body. emit_body (src/dsl/codegen.rs) pastes the text into the GLSL and the MSL output. The body is neither language. It is the common subset of GLSL and MSL, found by hand. for (uint idx = 0u; idx &lt; k; idx++) compiles because uint and 0u exist in both languages.

The subset has no parser, no tooling, and no definition.

- Syntax errors appear as driver compile logs with shader line numbers.
- rustfmt and rust-analyzer see an opaque token stream.
- Rust constants cannot appear. stringify! emits the identifier text. MATMUL_WORKGROUP_EDGE becomes an undefined shader symbol.
- Helper functions and kernel composition are impossible.

## 2 Options

The term native Rust has two meanings.

**Grammar without semantics.** A procedural macro parses the body with syn. It lowers a restricted subset to GLSL and MSL. The developer writes for idx in 0..k and let mut sum = 0.0_f32. The macro turns the range into a counting loop. It turns the let into a shader float. The Rust parser, formatter, and editor support are free. The semantics stay the macro's own: a[...] is a buffer load; 0..k is not an Iterator; f32 is a GPU lane. The cost is a translator owned and maintained by the project.

**Grammar with semantics.** rust-gpu and NVIDIA cuda-oxide compile Rust through rustc to SPIR-V or PTX. Tooling and semantics are genuine. The costs are: nightly toolchains; custom codegen backends; output that assumes Vulkan or CUDA. The GLES and Metal targets would need spirv-cross. spirv-cross is a C++ binary dependency. It violates the zero-dependency rule. Compiled kernels do not run on host threads, so the CPU fallback needs a separate path. The project author contributed to cuda-oxide. The option is known and was rejected for these costs.

**Builder combinators.** No macro. The developer builds kernel statement trees in ordinary Rust, as with Expr::var("x"). The method is correct and dependency-free. String-named variables make the interface unusable beyond a few kernels.

## 3 What cannot cross

These constructs have no GPU translation: heap allocation; Vec and String; closures that capture; recursion; trait dispatch; panics; calls into ordinary Rust libraries.

These constructs cross: pure functions in the subset (lowered to GLSL or MSL functions, as in CubeCL); arithmetic; loops; mutable lets; if; match as switch; break; continue; return.

## 4 The CPU reference

The CPU backend rejects Gpu::compile. Custom kernels have no host reference implementation. Expr::eval is the reference for the elementwise tier. The kernel tier has none. If the macro builds a statement AST, the CPU backend can interpret that AST across host threads. The same program then runs on GPU and CPU. The two results must agree. Ergonomics support Rust syntax. Correctness supports it more.

## 5 Decision

Replace stringify! with a syn-parsed Rust subset. Lower the subset to a statement AST. Emit the AST to GLSL. Emit the AST to MSL. Interpret the AST on the CPU. Keep Expr unchanged. For elementwise math, Expr is already native Rust. Study CubeCL for kernel composition. Borrow the ideas. Do not borrow the dependency. Revisit rust-gpu or cuda-oxide only if a Vulkan or CUDA backend and a nightly toolchain arrive.

The statement AST has a second use. Loops, shared-memory tiles, and reductions belong to the attention and layer-normalization kernels. The AST from this macro is the basis of the graph IR in Document 01, Section 2.
