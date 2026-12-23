# 04 · Hardware fleet

December 2026

## 1 Purchase rule

Buy driver diversity, not gigabytes. Each board is one benchmark row. A table that spans six vendor drivers, printed by one cargo run, is the strongest portability evidence.

## 2 Boards in use

| Device | GPU | Driver path | Compute class |
| --- | --- | --- | --- |
| Orange Pi 3B | Mali-G52, Bifrost | Panfrost GL, native | 25.6 GF/s FP32 |
| MacBookPro16,2 | Intel Iris Plus G7 | Metal 3 | about 500 GF/s FP16 |
| Jetson Orin NX Super, 16 GB | Ampere, 1024 cores, 32 tensor cores | NVIDIA EGL/GLES; CUDA available | about 100 TOPS INT8 |
| Jetson Thor, 128 GB | Blackwell | NVIDIA; CUDA with FP8/FP4 tensor cores | about 2000 TOPS FP4 |

Five orders of magnitude, one codebase, zero build dependencies. Missing rows: AMD radeonsi, Valhall Mali, Intel iris, Broadcom v3d. Section 6 lists the purchases that add them.

## 3 NVIDIA boards

The GLES backend should run on both boards within an afternoon. NVIDIA Jetson drivers ship a complete EGL/GLES 3.x stack that runs headless. The dlopen path finds it. Two adjustments may be needed. NVIDIA GBM differs from Mesa GBM, so EGL_PLATFORM_GBM_KHR may need a device-platform or surfaceless fallback. The render-node scan must accept the nvidia-drm node layout.

On Thor, OpenGL ES reaches the shader cores only. The tensor cores are invisible to GLES. A Thor row through the GLES path proves portability and nothing else. It reports a single-digit percentage of the machine.

## 4 CUDA backend

Thor makes the CUDA backend necessary. Three reasons follow.

**Architecture.** Backend::Cuda fits the existing seam. dlopen of libcuda.so and libnvrtc.so matches the zero-dependency FFI pattern. A CUDA C emitter sits next to the GLSL and MSL emitters in src/dsl/codegen.rs. It differs only in qualifiers (__global__, threadIdx.x, blockIdx.x).

**Competence.** The author wrote the NVIDIA Rust-to-PTX compiler. The distance from Expr to CUDA source is days to weeks, not months.

**Purpose.** The backend does not compete with cuBLAS. It completes the portability story: Mali, Metal, CPU, Ampere, Blackwell, one kernel, one reference. It provides the only route to the Thor tensor cores. FP8 and FP4 quantization are the current limit. 128 GB unified memory runs a 70-billion-parameter model at int4 and a 30B model at f16. Document 05 needs that capacity.

## 5 RAM arithmetic

Weights use about 2 GB per billion parameters at f16. They use 0.5 GB at int4. A 16 GB board runs an 8B int4 model. 32 GB runs 14B to 30B. Thor's 128 GB runs 70B. Do not buy a board for RAM alone.

## 6 Purchases that complete the table

| Purchase | Row | Cost |
| --- | --- | --- |
| Orange Pi 5 Max, 16 GB (RK3588, Mali-G610) | Valhall Mali | USD 120–150 |
| Intel N100/N150 mini PC | Mesa iris | USD 120 |
| GMKtec EVO-X2, Ryzen AI Max+ 395, 64–128 GB unified | Mesa radeonsi, RDNA 3.5, large x86 machine | USD 1500–2000 |
| Apple Silicon Mac Mini, optional | Metal on unified memory | USD 600+ |

Buy nothing further from NVIDIA. Thor is the top of that ladder. Skip the 32 GB and 64 GB ARM boards. The CIX CD8180 boards (Orange Pi 6 Plus) and the RK3688 generation remain of interest for the Valhall-G720 row and the NPU question. Thor covers the workloads that these boards would serve. Total cost: about USD 350 of small boards plus one AMD machine.

## 7 Demonstration

cargo run --release --example matmul. Six vendor drivers. Verified numerics. Five orders of magnitude. No other project can print that table.

## Sources

- NVIDIA, Introducing NVIDIA Jetson Thor: https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/
- GMKtec, EVO-X2 AI Mini PC: https://www.gmktec.com/products/amd-ryzen%E2%84%A2-ai-max-395-evo-x2-ai-mini-pc
- Notebookcheck, GMKtec Strix Halo desktop with 128 GB RAM: https://www.notebookcheck.net/GMKtec-releases-cheaper-AMD-Strix-Halo-desktop-with-128-GB-RAM-and-96-GB-VRAM.1345433.0.html
