# 04. Hardware Fleet

*December 2026*

Hardware selection for a portable compute runtime follows one primary criterion: driver and microarchitecture diversity per dollar. Each distinct GPU family and kernel driver exercises a separate shader compiler, warp width, memory hierarchy, and synchronization path. Printing verified numerical bounds from `cargo run --release --example matmul` across six independent vendor drivers provides direct empirical evidence of portability.

## Active Testbed Systems

Four physical machines currently anchor `ironwooda`'s testing range, spanning five orders of magnitude in compute throughput under one zero-dependency Rust crate:

| System | GPU Microarchitecture | Driver Path | Peak Compute Class |
| :--- | :--- | :--- | :--- |
| Orange Pi 3B | ARM Mali-G52 2EE (Bifrost v7, 1 core) | Linux DRM / Mesa Panfrost + direct `ioctl(2)` | `25.6 GFLOP/s` FP32 (`51.2` FP16) |
| MacBookPro16,2 | Intel Iris Plus G7 (Gen11, 64 EUs) | macOS Metal 3 (`dlopen` ObjC FFI) | Approx. `1.0 TFLOP/s` FP32 (`2.0` FP16) |
| Jetson Orin NX Super (16 GB) | NVIDIA Ampere (1024 cores, 32 tensor cores) | NVIDIA EGL/GLES; CUDA | Approx. `100 TOPS` INT8 |
| Jetson Thor (128 GB) | NVIDIA Blackwell | NVIDIA EGL/GLES; CUDA (FP8/FP4 tensor cores) | Approx. `2000 TOPS` FP4 |

## NVIDIA Jetson Integration: GLES First, Then CUDA

Both Jetson boards ship headless NVIDIA EGL and OpenGL ES 3.x libraries, so `src/backend/linux_gles.rs` should reach them with modest adaptation. Because NVIDIA's GBM behavior differs from Mesa's, initialization should support an `EGL_PLATFORM_DEVICE_EXT` or surfaceless EGL fallback alongside `EGL_PLATFORM_GBM_KHR`, and render-node discovery should accept `nvidia-drm` device nodes.

Running OpenGL ES on Jetson Thor proves portability across another vendor driver, yet GLES reaches only general shader cores and leaves Blackwell's tensor cores idle, utilizing only a small single-digit fraction of the chip. Adding `Backend::Cuda` closes that gap without breaking the crate's design discipline. Dynamically loading `libcuda.so` and `libnvrtc.so` through `dlopen(3)` mirrors the exact zero-dependency FFI pattern already used for Linux GLES and macOS Metal, while a CUDA C emitter sits naturally beside the GLSL and MSL emitters in `src/dsl/codegen.rs`, differing primarily in qualifiers (`__global__`, `threadIdx.x`, `blockIdx.x`, `__shared__`). With `128 GB` of unified memory, Thor accommodates a 70B-parameter model at `int4` quantization or a 30B model at `f16` while exercising FP8 and FP4 tensor-core execution for Stage 5.

## Zero-Dependency Vulkan Compute Backend

OpenGL ES 3.1 remains valuable for older ARM Mali Bifrost boards and minimal Mesa installations, yet it hides hardware capabilities that modern GPUs ship as standard: native `f16` storage buffers, subgroup warp-shuffle instructions, and 8-bit integer dot products. Modern non-Apple GPUs (ARM Mali Valhall on Orange Pi 5 and 6, Qualcomm Adreno on Snapdragon devices, AMD RDNA, Intel Xe, and Raspberry Pi VideoCore VII) all expose those instructions through **Vulkan Compute**.

Loading `libvulkan.so.1` dynamically via `dlopen(3)` and emitting minimal SPIR-V compute modules from the Stage 2 statement AST preserves zero external Cargo dependencies while unlocking full hardware capability across every modern Linux and Windows GPU vendor.

## Memory Capacity Planning and Missing Driver Rows

At inference time, model weights consume roughly `2 GB` per billion parameters in `f16` and `0.5 GB` per billion parameters at `int4` quantization, before KV-cache allocation. A `16 GB` board accommodates 7B to 8B `int4` models, `32 GB` accommodates 14B to 30B models, and Thor's `128 GB` spans 70B models comfortably. Because large-memory capacity is already covered by Thor, future hardware additions should target missing vendor drivers rather than additional RAM:

| Target System | Driver / Architecture Row | Approximate Cost |
| :--- | :--- | :--- |
| Orange Pi 5 Max (16 GB, RK3588, Mali-G610) | ARM Mali Valhall (`Panthor` / Vulkan) | USD 120 to 150 |
| Intel N100 or N150 mini PC | Linux Mesa `iris` / `ANV` (Intel Gen12/Xe) | USD 120 |
| AMD Ryzen AI Max+ 395 mini PC (64 to 128 GB unified) | Linux Mesa `radeonsi` / `RADV` (AMD RDNA 3.5) | USD 1,500 to 2,000 |
| Qualcomm Snapdragon system (optional) | Adreno `freedreno` / Turnip Vulkan | Varies |
| Apple Silicon Mac Mini (optional) | macOS Metal 3 on Apple Silicon unified memory | USD 600+ |

Newer ARM platforms such as the CIX CD8180 (Orange Pi 6 Plus, Mali-G720) remain worth watching for newer Valhall cores and NPU interfaces, though Thor already covers large-model workloads. Running `cargo run --release --example matmul` across Mali Bifrost, Mali Valhall, Intel Iris/Xe, AMD RDNA, Apple Metal, and NVIDIA Blackwell with verified numerical error bounds from one zero-dependency Rust crate will establish a reproducible cross-vendor baseline.

## References

- NVIDIA, *Introducing NVIDIA Jetson Thor*: <https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/>
- GMKtec EVO-X2 (AMD Ryzen AI Max+ 395): <https://www.gmktec.com/products/amd-ryzen%E2%84%A2-ai-max-395-evo-x2-ai-mini-pc>
- Notebookcheck, *GMKtec Strix Halo Desktop Review*: <https://www.notebookcheck.net/GMKtec-releases-cheaper-AMD-Strix-Halo-desktop-with-128-GB-RAM-and-96-GB-VRAM.1345433.0.html>
