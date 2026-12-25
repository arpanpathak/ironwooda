# 01. Runtime Architecture

*December 2026*

At version `0.2.0`, `ironwooda` comprises roughly 7,300 lines of zero-dependency Rust 2024 organized across six modules: high-level scientific types in `src/sci/` (`Array`, `Matrix`, `MatrixF16`), an algebraic intermediate representation in `src/dsl/` (`Expr`, `KernelBody`, `KernelSpec`), fused elementwise pipelines and matrix shaders in `src/ops/`, device ownership and caching in `src/runtime/`, dynamic FFI backends in `src/backend/` (Linux DRM/GLES, macOS Metal 3, and multi-core CPU), and direct Linux `panfrost` DRM job submission in `src/drm/`.

For dense matrix multiplication and single-pass vector pipelines, that foundation is clean and trustworthy. Moving from small benchmarks to real inference engines, scientific solvers, procedural graphics, or audio signal processing, however, exposes concrete structural limits that must be addressed before piling new features on top.

## Foundations Worth Preserving

**A single algebraic IR with a host reference.** Inside `src/dsl/expr.rs`, `Expr` is a closed Rust enum representing scalar math trees. One tree lowers to three targets: GLSL ES 3.1 for Linux, Metal Shading Language for macOS, and direct Rust evaluation on the host CPU. That third target does double duty. It gives machines without a GPU a multi-core fallback, and it acts as a built-in oracle for numerical correctness. Every GPU result can be checked element-by-element against the exact same expression tree running on the CPU, which is why the published error bounds (`rel_l2 = 2.30e-7` for `f32` and `4.69e-3` for `f16x2` at `1024 x 1024`) carry real weight.

**Expression fusion in `Pipe`.** In `src/ops/pipe.rs`, `Pipe` accumulates chained elementwise operations into a single `Expr` tree and emits one compute kernel when `Pipe::run` is called. Intermediate values stay in GPU registers rather than making round-trips through DRAM. That is the same core mechanism used by XLA and MLIR, realized here in less than two hundred lines of plain Rust.

**Zero-dependency runtime driver loading.** Both GPU backends avoid build-time SDK links by loading system libraries dynamically through `dlopen(3)`: `libgbm`, `libEGL`, and `libGLESv2` on Linux, and `Metal.framework`, `Foundation.framework`, and `libobjc.A.dylib` on macOS. Headless Linux execution works without X11 or Wayland. On ARM Mali Bifrost hardware, `src/drm/panfrost.rs` goes all the way down to kernel `ioctl(2)` calls, and `src/runtime/device.rs` partitions large matrix multiplications into row stripes so each GPU job finishes safely beneath the 500 ms `panfrost` hardware watchdog.

**Deterministic resource lifetimes.** OpenGL ES and Metal both crash if a driver context is destroyed while buffers or compiled pipelines remain alive. Wrapping shared device state in `Rc<GpuInner>` ensures every `Buf<T>` and `Kernel` keeps the context alive until the last handle drops, giving callers clean value types without lifetime annotations.

## Structural Gaps

**Synchronous, single-threaded execution.** Because `Gpu` holds `Rc<GpuInner>` with a `RefCell<BuiltinKernelCache>`, device handles are neither `Send` nor `Sync`. Worse, every operation dispatches and immediately blocks until the GPU finishes. In the quickstart example, a five-step chain on `Array` (`(&x + &y).mul(2.0).add(1.0).relu().clamp(0.0, 15.0)`) actually dispatches five separate kernels and performs five full host-device synchronizations, because each method on `Array` invokes `Pipe::run` eagerly. Meanwhile, `Array::softmax` pulls the entire vector back to the CPU twice to compute the maximum and sum because no parallel reduction runs on the GPU. Any serious inference loop or real-time creative workload requires asynchronous command queues, buffer reuse through an arena, and zero host synchronization inside the inner loop. The refactoring seam is already visible: `Backend::dispatch` accepts a `sync_after` flag, and `Gpu::enqueue` / `Gpu::sync` already exist at the public boundary.

**The IR stops where heavy compute begins.** `Expr` handles scalar elementwise formulas cleanly, yet all four tiers of matrix multiplication live as eight hand-written shader strings in `src/ops/matmul_shaders.rs` (four in GLSL, four in MSL). Writing every future operator (convolution, layer normalization, softmax, rotary embeddings, attention, spatial hashing) twice by hand does not scale, and hand-written shaders lose the shared CPU reference that protects correctness. Underneath the IR lies a second limit: OpenGL ES 3.1 itself lacks native 16-bit floating-point storage buffers (forcing the `uvec2` `f16x2` packing workaround), lacks subgroup warp-shuffle instructions required for fast reductions and attention, and lacks 8-bit integer dot products.

**No graphics resource model yet.** Headless compute buffers cover linear algebra, neural networks, audio synthesis, raymarching, and computational geometry, all of which operate on flat typed arrays. Traditional rasterized rendering, however, demands textures, samplers, render passes, depth buffers, vertex/fragment stages, and swapchain integration. Adding that surface area prematurely would multiply backend complexity before the core compute model has matured.

## Immediate Engineering Debts

Two small design debts in `0.2.0` are inexpensive to fix today and painful to carry forward:

1. **Static variable names in `Expr`.** `Expr::Var(&'static str)` and fixed binding names in `KernelSpec::map_1d` and `KernelSpec::zip_1d` work for compile-time examples, yet prevent constructing expression graphs dynamically from model files or user inputs at runtime. Switching to `Cow<'static, str>` or owned `String` removes that restriction without penalizing static call sites.
2. **Uncached ad-hoc shaders.** `BuiltinKernelCache` caches only the nine built-in arithmetic and matmul shaders. Every call to `Pipe::run` compiles a brand-new shader program from scratch. Keying a general program cache on the structural hash of `KernelSpec` eliminates repeated compilation overhead in loops.

## Architectural Decisions Ahead

Before adding new operators or backends, three foundational decisions must be settled in order: moving to an asynchronous, thread-safe execution model; introducing a structured statement-level IR for heavy kernels; and deciding when to add Vulkan Compute and CUDA alongside GLES 3.1 and Metal 3. The staged plan in Document 05 lays out that sequence.
