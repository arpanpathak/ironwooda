# 04 · Hardware fleet

December 2026

Hardware for a portable runtime is bought by one metric: driver diversity per dollar. Each board becomes a benchmark row, and the rows are the product; a table spanning six vendor drivers, printed by one `cargo run`, argues portability more forcefully than any README.

## Boards in use

| Device | GPU | Driver path | Compute class |
| --- | --- | --- | --- |
| Orange Pi 3B | Mali-G52, Bifrost | Panfrost GL, native | 25.6 GF/s FP32 |
| MacBookPro16,2 | Intel Iris Plus G7 | Metal 3 | about 500 GF/s FP16 |
| Jetson Orin NX Super, 16 GB | Ampere, 1024 cores, 32 tensor cores | NVIDIA EGL/GLES; CUDA available | about 100 TOPS INT8 |
| Jetson Thor, 128 GB | Blackwell | NVIDIA; CUDA with FP8/FP4 tensor cores | about 2000 TOPS FP4 |

The four boards span five orders of magnitude with one codebase and zero build dependencies. Missing rows: AMD radeonsi, Valhall Mali, Intel iris, Broadcom v3d. The purchase list below completes the table.

## NVIDIA boards

The GLES backend should run on both boards within an afternoon, since NVIDIA's Jetson drivers ship a complete EGL/GLES 3.x stack that executes headlessly and the `dlopen` path will find it. Expected adjustments are minor: NVIDIA's GBM differs from Mesa's, so `EGL_PLATFORM_GBM_KHR` may need a device-platform or surfaceless fallback, and the render-node scan must accept nvidia-drm's node layout. On Thor, however, OpenGL ES reaches the shader cores only; the tensor cores, the reason Blackwell exists, are invisible to GLES, so a Thor row through the GLES path proves portability and nothing else while reporting a single-digit percentage of the machine.

## CUDA backend

Thor converts the CUDA question from hypothetical to necessary, for three reasons. Architecturally, `Backend::Cuda` slots behind the existing seam, `dlopen` of libcuda.so and libnvrtc.so matches the zero-dependency FFI pattern exactly, and a CUDA C emitter sits adjacent to the GLSL and MSL emitters in `src/dsl/codegen.rs`, differing only in qualifiers (`__global__`, `threadIdx.x`, `blockIdx.x`). On competence, the author wrote NVIDIA's own Rust-to-PTX compiler, so the distance from `Expr` to CUDA source is days to weeks, not months. On purpose, the backend never contests cuBLAS: it completes the portability story (Mali, Metal, CPU, Ampere, Blackwell, one kernel, one reference) and provides the only route to Thor's tensor cores, where FP8 and FP4 quantization mark the current limit, while 128 GB of unified memory runs a 70-billion-parameter model at int4 and a 30B model at f16, exactly the capacity Document 05 requires.

## RAM arithmetic

Weights occupy roughly two gigabytes per billion parameters at f16 and half a gigabyte at int4. A 16 GB board runs an 8B int4 model; 32 GB reaches 14B to 30B; Thor's 128 GB spans 70B comfortably. The big-memory tier is already owned, and no further board should be bought for RAM alone.

## Purchases that complete the table

| Purchase | Row | Cost |
| --- | --- | --- |
| Orange Pi 5 Max, 16 GB (RK3588, Mali-G610) | Valhall Mali | USD 120–150 |
| Intel N100/N150 mini PC | Mesa iris | USD 120 |
| GMKtec EVO-X2, Ryzen AI Max+ 395, 64–128 GB unified | Mesa radeonsi, RDNA 3.5, large x86 machine | USD 1500–2000 |
| Apple Silicon Mac Mini, optional | Metal on unified memory | USD 600+ |

Buy nothing further from NVIDIA; Thor already tops that ladder. Skip the 32 GB and 64 GB ARM boards. The CIX CD8180 boards (Orange Pi 6 Plus) and the RK3688 generation remain of interest for the Valhall-G720 row and the NPU question, but Thor covers the workloads these boards would serve. Total: about USD 350 of small boards plus one AMD machine.

## Demonstration

`cargo run --release --example matmul`, six vendor drivers, verified numerics, five orders of magnitude. No other project can print that table.

## Sources

- NVIDIA, *Introducing NVIDIA Jetson Thor*: https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/
- GMKtec, *EVO-X2 AI Mini PC*: https://www.gmktec.com/products/amd-ryzen%E2%84%A2-ai-max-395-evo-x2-ai-mini-pc
- Notebookcheck, *GMKtec Strix Halo desktop with 128 GB RAM*: https://www.notebookcheck.net/GMKtec-releases-cheaper-AMD-Strix-Halo-desktop-with-128-GB-RAM-and-96-GB-VRAM.1345433.0.html
