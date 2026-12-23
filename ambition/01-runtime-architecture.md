# 01 · Runtime architecture

December 2026

ironwooda 0.2.0 has about 8 000 lines in six modules.

| Module | Content |
| --- | --- |
| `sci` | Array, Matrix, MatrixF16 |
| `dsl` | Expr, KernelBody, KernelSpec |
| `runtime` | Gpu, Buf, Kernel |
| `backend` | Linux GLES, Metal, CPU |
| `drm` | direct Panfrost submission |
| `core` | launch geometry |

The design is sound at its current size. It fails at inference-engine size in three places.

## 1 Sound parts

**Expression IR.** Expr (src/dsl/expr.rs) is a closed algebraic sum type. It has three targets: GLSL ES 3.1, Metal Shading Language, and host evaluation. The host target has two uses: the CPU fallback and the CPU reference. Each GPU result is checked against the same tree evaluated on the CPU. The published error bounds depend on this check. The relative L2 error is 2.3e-7 for f32 and 4.7e-3 for packed f16x2, at 1024 × 1024.

**Fused pipelines.** Pipe (src/ops/pipe.rs) collects an expression tree. It issues one dispatch per chain. Intermediate results stay in GPU memory. XLA and MLIR use the same mechanism: build the graph, then lower it once.

**Custom kernels.** The kernel! macro covers the constructs that Expr cannot express: loops, shared memory, register tiling. The macro binds typed buffer and uniform parameters. It carries a raw kernel body.

**Backends.** Both GPU backends load their driver libraries with dlopen at runtime. Linux loads libgbm, libEGL, and libGLESv2. macOS loads Metal, Foundation, and the Objective-C runtime. No X11. No build-time dependencies. The drm module submits jobs directly through the Panfrost ioctl interface. It splits large dispatches into row stripes. The stripes respect the 500 ms hardware watchdog.

**Verification.** Benchmarks report measured clocks, voltages, temperatures, and utilization. The Mali-G52 reaches 32 % of FP32 peak, or 8.2 GF/s. Rc&lt;GpuInner&gt; gives a deterministic teardown order. It avoids the OpenGL object-lifetime problem.

## 2 Gaps

**Execution is synchronous and single-threaded.** Gpu is Rc&lt;GpuInner&gt; with a RefCell kernel cache. The device is not Send and not Sync. Each operation dispatches, then synchronizes. The five-step quickstart chain issues five dispatches and five syncs. One dispatch serves the binary operator. Four dispatches serve the Pipe stages. Each Pipe stage compiles a fresh program. softmax makes two host round-trips (max, sum) between three GPU dispatches. No reduction runs on the device. An inference engine needs asynchronous queues, buffer reuse, and no host synchronization in the hot loop. The seam exists: Backend::dispatch takes a sync_after flag. enqueue and sync are present. The queue abstraction and the Send + Sync handles are missing.

**The IR covers elementwise arithmetic only.** Expr covers scalar elementwise arithmetic. Matrix multiplication lives as eight hand-written strings in src/ops/matmul_shaders.rs: four kernels in GLSL, the same four in MSL. Each new operator adds two strings. The needed operators are convolution, layer normalization, attention, and rotary embeddings. Thirty to fifty operators make the inventory untenable. Correctness fails where the CPU reference cannot check the result. The root constraint is GLES 3.1: no fp16 storage, no subgroup operations, no int8 dot products. The f16x2-packed-in-u32 workaround forces host round-trips. The benchmarks exclude these round-trips. An inference engine needs the missing instructions.

**Rendering needs a resource model that does not exist.** Textures, samplers, render passes, vertex and fragment stages, MSAA, depth, and window-system integration are absent. The Expr DSL transfers: shader math stays shader math. EGL pbuffer surfaces give a headless interim.

## 3 Debts

Expr::Var(&amp;'static str) prevents runtime graph construction. The hardcoded binding names in KernelSpec::map_1d and zip_1d have the same effect. An inference engine builds graphs from model files at runtime. Pipe::run compiles a new GLSL program on each call. Built-in kernels are cached. Ad-hoc chains are not. Repeated inference steps pay a constant recompile cost. Both repairs are cheap now and expensive later.

## 4 Required decisions

Three decisions precede new features: an asynchronous execution model, one IR for heavy kernels, and a position on Vulkan before or after the inference engine. Document 05 orders the work.
