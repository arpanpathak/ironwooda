# 04. Hardware Fleet

*December 2026*

When building a portable GPU runtime, hardware should be chosen by one criterion: driver and architecture diversity per dollar. Each distinct GPU family and kernel driver exercises a different compiler, memory model, warp width, and synchronization path. A single benchmark table printed by `cargo run --release --example matmul` across six vendor drivers proves portability far more convincingly than any architectural diagram.

## Active Testbed Machines

Four machines already anchor `ironwooda`'s testing and scaling range:

| Machine | GPU Architecture | Driver Path | Compute Envelope |
| :--- | :--- | :--- | :--- |
| Orange Pi 3B | ARM Mali-G52 2EE (Bifrost v7, 1 core) | Linux DRM / Mesa Panfrost + direct `ioctl(2)` | `25.6 GFLOP/s` FP32 (`51.2` FP16) |
| MacBookPro16,2 | Intel Iris Plus G7 (Gen11, 64 EUs) | macOS Metal 3 (`dlopen` ObjC FFI) | ~`1.0 TFLOP/s` FP32 (~`2.0` FP16) |
| Jetson Orin NX Super (16 GB) | NVIDIA Ampere (1024 CUDA cores, 32 tensor cores) | NVIDIA EGL/GLES; CUDA | ~`100 TOPS` INT8 |
| Jetson Thor (128 GB) | NVIDIA Blackwell | NVIDIA EGL/GLES; CUDA (FP8/FP4 tensor cores) | ~`2000 TOPS` FP4 |

Taken together, these four machines span five orders of magnitude in compute throughput while running one Rust crate with zero Cargo dependencies.

## Bringing Up NVIDIA Boards: GLES First, Then CUDA

Both Jetson boards ship a full headless NVIDIA EGL and OpenGL ES 3.x stack, which means the existing `src/backend/linux_gles.rs` backend should reach them with modest adjustments. NVIDIA's GBM implementation differs slightly from Mesa's, so initialization will likely need an `EGL_PLATFORM_DEVICE_EXT` or surfaceless fallback alongside `EGL_PLATFORM_GBM_KHR`, and the render-node scan should accept `nvidia-drm` device paths.

Running GLES on Jetson Thor proves portability across another vendor driver, yet GLES reaches only standard shader cores and leaves Blackwell's tensor cores untouched, reporting a tiny single-digit fraction of what the chip can do.

A dedicated `Backend::Cuda` closes that gap cleanly and fits the crate's existing design:

1. **Zero-dependency FFI consistency:** Dynamically loading `libcuda.so` and `libnvrtc.so` via `dlopen(3)` mirrors the exact runtime-loading discipline already used for Linux GLES and macOS Metal.
2. **Shared code generation:** A CUDA C emitter sits beside the GLSL and MSL emitters inside `src/dsl/codegen.rs`, differing primarily in qualifiers (`__global__`, `threadIdx.x`, `blockIdx.x`, `__shared__`).
3. **Full hardware reach for real inference:** With 128 GB of unified memory, Thor holds a 70-billion-parameter model at `int4` or a 30B model at `f16` comfortably, providing the exact big-memory testbed required for Stage 5 without trying to replace cuBLAS.

## The Case for a Zero-Dependency Vulkan Compute Backend

To genuinely serve "every doorstep", `ironwooda` also needs a path beyond OpenGL ES 3.1 on non-Apple hardware. Modern mobile and integrated GPUs (ARM Mali Valhall on Orange Pi 5 and 6, Qualcomm Adreno on Snapdragon laptops and Android devices, AMD RDNA, Intel Xe, and Raspberry Pi VideoCore VII) all expose native FP16 storage buffers, subgroup warp shuffles, and 8-bit dot products through **Vulkan Compute**, whereas GLES 3.1 hides them.

Loading `libvulkan.so.1` dynamically through `dlopen(3)` and emitting minimal SPIR-V from the Stage 2 statement AST keeps `ironwooda`'s zero-dependency philosophy intact while giving every non-Apple GPU first-class compute instructions. GLES 3.1 remains valuable for older Bifrost boards and minimal Mesa installations, while Vulkan becomes the high-ceiling portable Linux and Windows compute path.

## Memory Budget Reference for Model Workloads

At inference time, model weights consume roughly `2 GB` per billion parameters in `f16` and `0.5 GB` per billion parameters at `int4` quantization (plus KV-cache overhead). A `16 GB` board handles 7B–8B models at `int4`, `32 GB` reaches 14B–30B models, and Thor's `128 GB` spans 70B models comfortably. Because the large-memory tier is already covered by Thor, future hardware acquisitions should optimize purely for missing vendor drivers rather than extra RAM.

## Missing Driver Rows to Complete the Matrix

| Target Hardware | Missing Driver / Architecture Row | Approximate Cost |
| :--- | :--- | :--- |
| Orange Pi 5 Max (16 GB, RK3588, Mali-G610) | ARM Mali Valhall (`Panthor` / Vulkan) | USD 120 to 150 |
| Intel N100 or N150 mini PC | Linux Mesa `iris` (Intel Xe/Gen12) | USD 120 |
| AMD Ryzen AI Max+ 395 mini PC (64–128 GB unified) | Linux Mesa `radeonsi` / RADV (AMD RDNA 3.5) | USD 1,500 to 2,000 |
| Qualcomm Snapdragon laptop or board (optional) | Adreno `freedreno` / Turnip Vulkan | Varies |
| Apple Silicon Mac Mini (optional) | Metal 3 on Apple Silicon unified memory | USD 600+ |

Newer ARM SoCs such as the CIX CD8180 (Orange Pi 6 Plus, Mali-G720) remain interesting for testing newer Valhall generations and NPU interoperability, though Thor already covers heavy inference workloads.

## The Proof Point

One command (`cargo run --release --example matmul`) printing verified numerics across Mali Bifrost, Mali Valhall, Intel Iris/Xe, AMD RDNA, Apple Metal, and NVIDIA Blackwell from a single zero-dependency Rust crate is a tangible, reproducible proof of portable parallel computing.

## References

- NVIDIA, *Introducing NVIDIA Jetson Thor*: <https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/>
- GMKtec EVO-X2 (AMD Ryzen AI Max+ 395): <https://www.gmktec.com/products/amd-ryzen%E2%84%A2-ai-max-395-evo-x2-ai-mini-pc>
- Notebookcheck, *GMKtec Strix Halo Desktop Review*: <https://www.notebookcheck.net/GMKtec-releases-cheaper-AMD-Strix-Halo-desktop-with-128-GB-RAM-and-96-GB-VRAM.1345433.0.html>
