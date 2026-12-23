# 04 · Hardware Fleet

December 2026

Hardware for a portable runtime should be bought by one metric: driver
diversity per dollar, not gigabytes. Every board becomes a benchmark
row, and the rows are the product. A table spanning six vendor drivers,
printed by one `cargo run`, argues the portability claim more forcefully
than any README.

## The spectrum already owned

| Device | GPU | Driver path | Compute class |
| --- | --- | --- | --- |
| Orange Pi 3B | Mali-G52, Bifrost | Panfrost GL, native | 25.6 GF/s FP32 |
| MacBookPro16,2 | Intel Iris Plus G7 | Metal 3 | ~500 GF/s FP16 |
| Jetson Orin NX Super, 16 GB | Ampere, 1024 cores + 32 tensor cores | NVIDIA EGL/GLES blob; CUDA available | ~100 TOPS INT8 |
| Jetson Thor, 128 GB | Blackwell | NVIDIA blob; CUDA with FP8/FP4 tensor cores | ~2000+ TOPS FP4 |

Five orders of magnitude of compute, one codebase, zero build
dependencies. Missing from the table: AMD's radeonsi, modern Mali on
Valhall, Intel's iris, and Broadcom's v3d. The rows the shopping list
below completes.

## What the NVIDIA boards change

Two facts arrive with the Orin and the Thor.

First, the GLES backend likely runs on both boards within an afternoon.
NVIDIA's Jetson drivers ship a complete EGL/GLES 3.x stack that executes
headlessly; the `dlopen` path will find it. Expected adjustments are
minor: NVIDIA's GBM support differs from Mesa's, so
`EGL_PLATFORM_GBM_KHR` may need a device-platform or surfaceless
fallback, and the render-node scan must tolerate nvidia-drm's node
layout. The first NVIDIA benchmark row costs little.

Second, and without illusion: on Thor, OpenGL ES reaches the shader
cores only. The tensor cores, the reason Blackwell exists, are invisible
to GLES. A Thor row earned through the GLES path proves portability and
nothing else, and reports a single-digit percentage of the machine.

## The CUDA backend, now justified

Thor converts the CUDA question from hypothetical to necessary. Three
arguments.

**Architecture.** `Backend::Cuda` slots behind the existing seam;
`dlopen` of libcuda.so and libnvrtc.so matches the zero-dependency FFI
pattern exactly; a CUDA C emitter sits structurally adjacent to the GLSL
and MSL emitters in `src/dsl/codegen.rs`, differing in qualifiers
(`__global__`, `threadIdx.x`, `blockIdx.x`) rather than in shape.

**Competence.** The author has written NVIDIA's own Rust-to-PTX
compiler. The distance from `Expr` to CUDA source is days to weeks, not
months.

**Purpose.** Never to contest cuBLAS. The backend completes the
portability story, Mali through Blackwell, one kernel, one oracle, and
opens the only route to Thor's tensor cores, where FP8 and FP4
quantization constitute the frontier. A 128-gigabyte unified memory pool
runs 70-billion-parameter models at int4, 30B at f16; the inference
ambition of Document 05 needs exactly that surface.

## RAM arithmetic

Weights occupy roughly two gigabytes per billion parameters at f16, half
a gigabyte at int4. A 16 GB board serves an 8B int4 model; 32 GB reaches
14B to 30B; Thor's 128 GB spans 70B comfortably. The big-memory tier is
already owned; no further board should be bought for RAM alone.

## The shopping list that completes the table

| Purchase | Row gained | Approximate cost |
| --- | --- | --- |
| Orange Pi 5 Max, 16 GB (RK3588, Mali-G610) | Valhall Mali | $120–150 |
| Intel N100/N150 mini PC | Mesa iris | $120 |
| GMKtec EVO-X2, Ryzen AI Max+ 395, 64–128 GB unified | Mesa radeonsi, RDNA 3.5, big-RAM x86 anchor | $1,500–2,000 |
| Apple Silicon Mac Mini, optional | Metal on unified memory | $600+ |

Buy nothing further from NVIDIA; Thor already tops that ladder. Skip the
32 GB and 64 GB ARM boards. The CIX CD8180 machines, such as the Orange
Pi 6 Plus, and the RK3688 generation remain worth watching for the
Valhall-G720 row and the NPU question, but Thor covers every workload
they would serve. Total outlay: roughly $350 of mundane boards plus one
AMD anchor.

The demonstration these purchases enable: one
`cargo run --release --example matmul`, six vendor drivers, verified
numerics, five orders of magnitude. No other project can print that
table.

## Sources

- NVIDIA, *Introducing NVIDIA Jetson Thor*:
  <https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/>
- GMKtec, *EVO-X2 AI Mini PC*:
  <https://www.gmktec.com/products/amd-ryzen%E2%84%A2-ai-max-395-evo-x2-ai-mini-pc>
- Notebookcheck, *GMKtec Strix Halo desktop with 128 GB RAM*:
  <https://www.notebookcheck.net/GMKtec-releases-cheaper-AMD-Strix-Halo-desktop-with-128-GB-RAM-and-96-GB-VRAM.1345433.0.html>
