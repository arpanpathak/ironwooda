# 05. Roadmap

*December 2026*

Capabilities in a GPU compute runtime build sequentially on earlier layers: asynchronous execution precedes graph scheduling, a structured kernel AST precedes operator fusion, and verified core operators precede model serving and domain libraries. Each stage below closes with one concrete deliverable that depends only on completed earlier stages.

## Stage 0. Retire Immediate Runtime Debts

Before expanding the runtime API, four localized bottlenecks in `0.2.0` should be removed. Replacing `Expr::Var(&'static str)` with `Cow<'static, str>` allows runtime graph builders to construct expressions dynamically from model files while keeping static call sites allocation-free. Adding a structural-hash program cache inside `GpuInner` keyed on `KernelSpec` stops repeated `Pipe::run` invocations from recompiling shaders on every call. Implementing workgroup tree reductions on the GPU eliminates the host memory round-trips currently paid by `sum`, `max`, `dot`, and `softmax`. Finally, adding device-side `f16` pack and unpack compute kernels (matching the IEEE 754 round-to-nearest-even behavior verified in `src/ops/f16.rs`) removes host conversion loops from the half-precision path.

**Deliverable:** Updated benchmark tables reporting end-to-end `f16` latency (including device-side conversion) alongside pre-packed GEMM latency, with `Array::softmax` running on the GPU with zero host readbacks.

## Stage 1. Thread-Safe Asynchronous Execution Model

Stage 1 replaces `Rc<GpuInner>` and synchronous dispatch-and-wait calls with a thread-safe (`Send + Sync`) device handle, an asynchronous command queue, a size-classed GPU buffer arena, and double-buffered host uploads. Because `Backend::dispatch` already carries a `sync_after: bool` parameter, the refactoring stays localized inside `src/runtime/` and `src/backend/`, removing per-operation allocations and host waits from hot loops.

**Deliverable:** A pipelined batched matrix multiplication benchmark in which host upload of batch `N + 1` overlaps GPU computation of batch `N`, with zero buffer allocations and zero host synchronizations inside the inner loop.

## Stage 2. Structured Rust `kernel!` AST and CPU Interpreter

Stage 2 replaces `stringify!` inside `kernel!` with the `syn`-parsed Rust subset defined in Document 02. The resulting statement AST lowers to GLSL 3.10 ES and Metal Shading Language while also executing directly in a host CPU interpreter inside `src/backend/cpu.rs` over `std::thread::scope`.

**Deliverable:** Custom thread-indexed kernels (including matrix multiplication, parallel reductions, and 2D procedural shaders) executed and numerically verified against the exact same AST running on the host CPU.

## Stage 3. Tensor Graph IR and Operator Fusion

Stage 3 introduces a directed acyclic graph (DAG) representation over device buffers supporting three optimization passes prior to dispatch: merging adjacent elementwise chains automatically (generalizing `Pipe` across `Array`), fusing matrix multiplication epilogues (bias addition and activations) into one kernel, and running buffer-liveness analysis to recycle intermediate storage from the Stage 1 arena. Operational intensity (FLOPs per byte transferred from DRAM) governs every fusion pass.

**Deliverable:** A fused transformer block measured side-by-side against its unfused counterpart, showing reduced DRAM traffic and lower wall-clock latency on both Mali-G52 and Metal 3.

## Stage 4. Verified Core Operator Library

Standing on Stage 0 reductions, Stage 2 structured kernels, and Stage 3 fusion, Stage 4 builds the core numerical operators needed by inference engines, high-performance scientific computing, and signal processing: generalized GEMM, RMSNorm and LayerNorm, fused softmax, rotary position embeddings (RoPE), scaled dot-product attention, 1D/2D convolution, and FFT primitives. Every operator ships with a host CPU reference and automated `max_err` and relative L2 error tests on non-exact random floats.

**Deliverable:** A numerically verified fused scaled dot-product attention kernel with published throughput and error bounds across the testbed fleet.

## Stage 5. Model Serving and Compute-First Applications

Stage 5 adds the host-side infrastructure needed for complete workloads: weight loaders (`GGUF`, `safetensors`), tokenization, sampling, and a serving loop, alongside compute-first application examples covering 2D/3D procedural graphics and signed-distance-field rendering to flat RGBA buffers, real-time audio synthesis and FIR convolution exporting `.wav` output, and computational geometry kernels (BVH traversal, Voronoi fields, spatial hashing). All of those workloads run directly on linear compute buffers without requiring a rasterization pipeline.

**Deliverable:** A quantized language model serving prompts on the fleet, accompanied by runnable linear algebra, procedural graphics, geometry, and audio DSP examples executing unchanged across Mali, Metal, and CPU.

## Parallel Backend Track. Vulkan Compute and CUDA

Once Stage 1 establishes the asynchronous command-queue seam, two zero-dependency dynamically loaded backends slot behind `Backend`. `Backend::Vulkan` (`dlopen("libvulkan.so.1")`) emits minimal SPIR-V compute modules from the Stage 2 AST, unlocking native FP16 storage, subgroup warp shuffles, and 8-bit integer dot products across ARM Mali Valhall (Orange Pi 5 and 6), Qualcomm Adreno, AMD RDNA, Intel Xe, and Raspberry Pi VideoCore VII. `Backend::Cuda` (`dlopen("libcuda.so")` and `libnvrtc.so`) emits CUDA C beside GLSL and MSL in `src/dsl/codegen.rs`, unlocking tensor-core execution and FP8/FP4 quantization on Jetson Orin NX and 128 GB Blackwell Jetson Thor.

**Deliverable:** The same fused transformer block executing from one Rust source file on ARM Mali, Apple Metal, and NVIDIA Blackwell.

## Rasterized Graphics, Deferred

A full rasterization engine (textures, samplers, mipmaps, render passes, depth and stencil state, MSAA, vertex and fragment pipelines, and cross-platform window swapchains) expands backend surface area by roughly five to ten times compared to compute. Rasterization is therefore deferred until the compute execution model and tensor graph IR are proven at scale. Until then, flat RGBA compute buffers (`Buf<u32>`) and headless EGL pbuffers cover visual computing cleanly within the compute-first design.
