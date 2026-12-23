# 01 · Runtime architecture

December 2026

ironwooda 0.2.0 comprises roughly 8 000 lines organized into six modules: `sci` (Array, Matrix, MatrixF16), `dsl` (Expr, KernelBody, KernelSpec), `runtime` (Gpu, Buf, Kernel), `backend` (Linux GLES, Metal, CPU), `drm` (direct Panfrost submission), and `core` (launch geometry). The design is sound at its current scope and structurally unprepared for the workloads it names as goals.

## Sound parts

**Expression IR.** `Expr` (`src/dsl/expr.rs`) is a closed algebraic sum type with three lowering targets: GLSL ES 3.1, Metal Shading Language, and direct host evaluation. The host target serves twice, as the CPU fallback and as the test reference, and every GPU result is checked against the same tree evaluated on the host; that property, which most parallel runtimes add afterward if at all, is what makes the published error bounds credible (relative L2 of 2.3e-7 for f32 and 4.7e-3 for packed f16x2, at 1024 × 1024).

**Fused pipelines.** `Pipe` (`src/ops/pipe.rs`) accumulates an expression tree and issues one dispatch per chain, keeping intermediate results in GPU memory; building the graph once and lowering once is precisely the mechanism XLA and MLIR use to win their performance.

**Custom kernels.** The `kernel!` macro covers what `Expr` cannot express: loops, shared memory, register tiling. It binds typed buffer and uniform parameters around a raw kernel body rather than pretending the IR extends further than it does.

**Backends.** Both GPU backends load their driver libraries with `dlopen` at runtime (libgbm, libEGL, libGLESv2 on Linux; Metal, Foundation, and the Objective-C runtime on macOS), yielding headless execution with no X11 and no build-time dependencies. The `drm` module goes further: it submits jobs directly through the Panfrost ioctl interface and splits large dispatches into row stripes that respect the 500 ms hardware watchdog.

**Verification.** Benchmarks report measured clocks, voltages, temperatures, and utilization against theoretical peak (32 % of FP32 peak, or 8.2 GF/s, on the Mali-G52), and `Rc<GpuInner>` supplies the deterministic teardown order that resolves the OpenGL object-lifetime problem.

## Gaps

**Execution is synchronous and single-threaded.** `Gpu` is `Rc<GpuInner>` with a `RefCell` kernel cache, so the device is neither `Send` nor `Sync` and every operation dispatches and then synchronizes. The five-step quickstart chain costs five dispatches and five syncs, each `Pipe` stage compiles a fresh program, and `softmax` performs two host round-trips (`max`, `sum`) between three GPU dispatches because no reduction runs on the device. An inference engine lives or dies by asynchronous queues, buffer reuse, and zero host synchronization in the hot loop, none of which exist today; the seam does, however, since `Backend::dispatch` already carries a `sync_after` flag and the `enqueue`/`sync` pair is present.

**The IR stops where the FLOPs begin.** `Expr` covers scalar elementwise arithmetic while matrix multiplication lives as eight hand-written strings in `src/ops/matmul_shaders.rs`, four kernels in GLSL and the same four in MSL. Each future operator (convolution, layer normalization, attention, rotary embeddings) doubles the inventory, leaving thirty to fifty operators untenable and correctness unverifiable wherever the host reference cannot reach. The root constraint is GLES 3.1 itself: no fp16 storage (hence the f16x2-packed-in-u32 workaround whose host round-trips the benchmarks exclude), no subgroup operations, no int8 dot products. An inference engine needs those instructions.

**Rendering needs a resource model that does not exist.** Textures, samplers, render passes, vertex and fragment stages, MSAA, depth, and window-system integration are absent from a compute-only headless backend. The `Expr` DSL transfers, but the backend surface area does not; EGL pbuffer surfaces remain the only interim consistent with the project's philosophy.

## Debts

`Expr::Var(&'static str)` and the hardcoded binding names in `KernelSpec::map_1d` and `zip_1d` prevent runtime graph construction, which an inference engine requires when it builds graphs from model files at runtime. `Pipe::run` compiles a fresh GLSL program on every call because only built-in kernels are cached while ad-hoc chains are not, and repeated inference steps pay a constant recompile cost. Both repairs are cheap now and expensive later.

## Decisions

Three decisions precede any new feature: an asynchronous execution model, one intermediate representation for heavy kernels, and a position on Vulkan before or after the inference engine. Document 05 orders the work.
