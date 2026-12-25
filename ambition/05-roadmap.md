# 05. Roadmap

*December 2026*

Capabilities in a GPU runtime build on one another in strict dependency order: an asynchronous execution model comes before graph scheduling, a structured kernel IR comes before operator fusion, and verified core operators come before full model serving or creative applications. Each stage below ends in one concrete, measurable deliverable that depends exclusively on completed earlier work.

## Stage 0. Retire Immediate Runtime Debts

Before expanding the API surface, remove the four known bottlenecks in `0.2.0`:

- Replace `Expr::Var(&'static str)` with owned or copy-on-write identifiers (`Cow<'static, str>`) so expression graphs can be assembled at runtime from model files or user inputs.
- Add a structural-hash kernel cache keyed on `KernelSpec` so repeated `Pipe::run` calls reuse compiled GPU programs rather than recompiling shaders on every invocation.
- Implement device-side parallel reductions (workgroup tree reduction with partial sums) so `sum`, `max`, `dot`, and `softmax` stop pulling entire buffers back to the host CPU.
- Implement device-side `f16` pack and unpack kernels so half-precision conversions happen on the GPU rather than in host loops.

**Deliverable:** Updated benchmark tables where `f16` timings include end-to-end conversion cost and `Array::softmax` runs with zero host buffer transfers.

## Stage 1. Asynchronous, Thread-Safe Execution Model

Replace `Rc<GpuInner>` and synchronous dispatch-and-wait calls with a thread-safe (`Send + Sync`) device handle, an asynchronous command queue, a reusable buffer arena, and double-buffered host uploads. The internal `Backend::dispatch` interface already exposes a `sync_after` boolean, so the core plumbing stays localized inside `src/runtime/` and `src/backend/`.

**Deliverable:** A pipelined batched matrix multiplication benchmark where uploading batch `N + 1` overlaps in wall-clock time with GPU execution of batch `N`, with zero buffer allocations and zero host waits inside the inner loop.

## Stage 2. Structured Rust `kernel!` AST and CPU Interpreter

Replace the `stringify!`-based `kernel!` macro with the `syn`-parsed Rust subset described in Document 02. Lower the resulting statement AST to GLSL 3.10 ES and Metal Shading Language, and add a direct host interpreter in `src/backend/cpu.rs` running across `std::thread::scope`.

**Deliverable:** Custom thread-indexed kernels (including matrix multiplication, reductions, and 2D procedural shaders) verified automatically against the exact same AST running on the host CPU.

## Stage 3. Tensor Graph IR and Operator Fusion

Build a directed acyclic graph (DAG) representation over device buffers that performs algebraic and memory-layout passes before dispatch: merging adjacent elementwise chains automatically (generalizing `Pipe`), fusing matrix multiplication epilogues (bias addition and activation functions) into one kernel, and planning buffer lifetimes so dead intermediate allocations are reused from the Stage 1 arena. Operational intensity (FLOPs per byte transferred from DRAM) governs every fusion decision.

**Deliverable:** A fused transformer block measured side-by-side against its unfused counterpart, showing reduced DRAM traffic and wall-clock latency on both Mali and Metal.

## Stage 4. Verified Core Operator Library

Standing on Stage 0 reductions, Stage 2 structured kernels, and Stage 3 fusion, build the core mathematical operators required by neural networks, scientific solvers, and signal processing: generalized GEMM, RMSNorm and LayerNorm, fused softmax, rotary position embeddings (RoPE), scaled dot-product attention, 1D/2D convolution, and FFT primitives. Every operator ships with a CPU reference and published `max_err` / relative L2 bounds.

**Deliverable:** A numerically verified fused attention kernel with published throughput and error bounds across the hardware fleet.

## Stage 5. End-to-End Model Serving and Creative Compute Showcase

Add the host-side ecosystem needed to run real applications on top of the compute core: model weight loaders (`GGUF`, `safetensors`), tokenization, sampling, and a clean serving loop, alongside compute-first creative examples (procedural raymarching and signed-distance-field art written to flat RGBA buffers, real-time audio synthesis and convolution reverb, and computational geometry such as BVH traversal and spatial hashing). None of those creative workloads require a rasterization engine; they all run directly on the compute runtime built in Stages 0 through 4.

**Deliverable:** A real quantized language model answering prompts on the fleet, paired with runnable graphics, geometry, and audio examples executing unchanged across Mali, Metal, and CPU.

## Parallel Backend Track. CUDA and Zero-Dependency Vulkan Compute

Once Stage 1 establishes the asynchronous queue interface, two additional backends slot cleanly behind `Backend`:

- **`Backend::Cuda` (`dlopen` of `libcuda.so` and `libnvrtc.so`):** Unlocks tensor cores and FP8/FP4 quantization on Jetson Orin and 128 GB Blackwell Thor.
- **`Backend::Vulkan` (`dlopen` of `libvulkan.so.1`):** Unlocks native FP16 storage, subgroup warp shuffles, and integer dot products across Mali Valhall (Orange Pi 5 and 6), Qualcomm Adreno, AMD RDNA, and Intel Xe while maintaining zero Cargo dependencies.

**Deliverable:** The same fused transformer block executing from one Rust source file on ARM Mali, Apple Metal, and NVIDIA Blackwell.

## Traditional Raster Rendering, Explicitly Deferred

A full rasterized rendering engine (textures, samplers, mipmaps, render passes, depth/stencil state, MSAA, vertex/fragment pipelines, and cross-platform window swapchains) represents five to ten times the backend surface area of a compute runtime. We intentionally defer rasterization until the compute execution model and graph IR are proven at scale. In the meantime, compute-rendered framebuffers (`Buf<u32>` RGBA output) and headless EGL pbuffers cover visual computing cleanly without compromising the core architecture.
