# 02 · Kernel Language

December 2026

The `kernel!` macro in `src/dsl/mod.rs` stringifies its body verbatim,
and `emit_body` in `src/dsl/codegen.rs` pastes that text into both the
GLSL and the MSL outputs. The body a developer writes is therefore
neither language. It is a third thing: the hand-guessed intersection of
the two, a dialect that exists nowhere and is validated by nothing until
a driver compiler rejects it. A construct such as
`for (uint idx = 0u; idx < k; idx++)` compiles only because `uint` and
the `0u` suffix happen to be legal in both targets. The intersection is
narrow, and it is entirely unspoken.

The consequences cascade. No parser touches the body, so syntax errors
surface as driver compile logs pointing at shader line numbers. rustfmt
and rust-analyzer see an opaque token stream. Rust constants cannot
appear: `stringify!` emits the identifier text, so
`MATMUL_WORKGROUP_EDGE` arrives in the shader as an undefined symbol.
Helper functions and kernel composition are impossible. The macro has
quietly invented a language with none of a language's tooling.

Two meanings hide inside the phrase "native Rust," and the distinction
decides everything.

## Two meanings of "native Rust"

**Grammar without semantics.** A procedural macro parses the body with
`syn`, real Rust tokens, and lowers a restricted subset to GLSL and MSL.
The developer writes `for idx in 0..k` and `let mut sum = 0.0_f32`; the
macro turns the range into a counting loop and the `let` into a shader
float. Rust's parser, formatter, and editor support arrive free. The
semantics remain the macro's own: `a[...]` is a buffer load, not a Rust
index; `0..k` is not an `Iterator`; `f32` is a GPU lane. Rust grammar
over GPU semantics: a substantial bargain, at the cost of a translator
the project must own and maintain.

**Grammar with semantics.** rust-gpu and NVIDIA's cuda-oxide compile real
Rust through rustc into SPIR-V or PTX. Tooling and semantics both arrive
genuine, and the bargain reverses: nightly toolchains, custom codegen
backends, an output format that assumes Vulkan or CUDA. Reaching the
current GLES and Metal targets would demand spirv-cross, a C++ binary
dependency that violates the zero-dependency identity, plus a separate
story for the CPU fallback, since compiled kernels do not run on host
threads. The author has contributed to cuda-oxide; the territory is
known, and knowing it is precisely why this project chose the small path.

A third route dispenses with macros entirely: builder combinators that
construct kernel statement trees in ordinary Rust, mirroring how
`Expr::var("x")` works today. Correct and dependency-free, but
string-named variables make the ergonomics hostile beyond a handful of
kernels.

## What cannot cross, in any variant

Heap allocation, `Vec` and `String`, closures that capture, recursion,
trait dispatch, panics, and calls into ordinary Rust libraries have no
GPU translation. What crosses: pure functions written in the subset,
lowered to GLSL or MSL functions, CubeCL-style kernel composition,
arithmetic, loops, mutable lets, `if`, match-as-switch, `break`,
`continue`, `return`. The honest description of every kernel language is
"Rust minus heap, minus ownership, plus GPU floats." The choice of
grammar does not change the minus signs; it changes who pays for
parsing.

## The decisive argument: the oracle

Today the CPU backend rejects `Gpu::compile` outright, so custom kernels
have no host reference implementation. The elementwise tier enjoys
`Expr::eval` as its oracle; the kernel tier enjoys nothing. If the macro
builds a statement AST, as `Expr` builds an expression AST, the CPU
backend can interpret that AST across host threads. The property that
gives the project its verification credibility returns: the same program
runs on GPU and CPU, and the two results must agree. Ergonomics argue
for Rust syntax; correctness argues louder.

## Decision

Replace `stringify!` with a `syn`-parsed Rust subset lowering to a
statement AST: emitted to GLSL, emitted to MSL, interpreted on the CPU.
Keep `Expr` untouched, because for elementwise math it already is native
Rust in the only sense that matters. Study CubeCL's kernel model for
composition; borrow ideas, not dependencies. Revisit rust-gpu and
cuda-oxide only if a Vulkan or CUDA backend and a nightly toolchain ever
arrive.

The statement AST carries a second life. Loops, shared-memory tiles, and
reductions are where attention and layer-norm kernels will live, and the
AST built for the macro is the seed of the graph IR an inference engine
needs. The second gap of Document 01 resolves here.
