# 03 · Strategy

December 2026

## 1 Facts

The project author contributed to cuda-oxide, the NVIDIA compiler that translates Rust to PTX. The author owns a Jetson Orin NX Super (16 GB) and a Jetson Thor (128 GB, Blackwell). ironwooda runs on neither device.

## 2 Closed markets

Competition with NVIDIA on throughput is not possible. NVIDIA owns the silicon, the compiler, cuBLAS, and cuDNN. A generation of programmers trained on Programming Massively Parallel Processors (Kirk and Hwu) uses CUDA. Competition with PyTorch on NVIDIA hardware is also not possible. A user with CUDA hardware already has torch.matmul. NVIDIA now ships official Rust (cuda-oxide).

## 3 Open market

CUDA does not exist on edge hardware. Mali GPUs on RK3588-class boards, headless embedded Linux, MacBooks, and single-board computers do not run CUDA. PyTorch runs poorly on them. A zero-dependency Rust runtime with automatic device discovery and a CPU fallback has no direct competitor on these devices. The market grows with each board shipped.

The claim: one codebase, zero build dependencies, verified numerics, unchanged from a Mali-G52 board to a Blackwell Thor. Document 04 states the hardware plan.

## 4 PMPP

Programming Massively Parallel Processors succeeded by teaching the mental model: warps, tiles, memory hierarchy, occupancy. The syntax was incidental. The companion book and the benchmark tables teach the same model in portable form. The register-tiling chapter shows the same technique at 8.2 GF/s on a G52 and 243 GF/s on an Iris. The goal is the PMPP of portable parallel thought. The pedagogy must show that tenfold gains come from technique, not from the vendor.

## 5 Abstraction risk

Ergonomic runtimes fail in one way. The demo is pleasant. The real workload arrives. The abstraction hides an order of magnitude. The user moves to the vendor SDK. ironwooda has three defenses. MatmulAlgo declares when the fast path applies. kernel! declares when the IR does not apply. The CPU reference declares whether the result is correct. An abstraction that hides its limits is worse than a low-level API that states them. Easy without fast is a toy. Documents 01 and 05 state the distance.

## 6 Position

ironwooda does not compete with NVIDIA on throughput. It targets the devices that CUDA does not reach. It has zero dependencies and verified numerics. The ceiling is known from the inside: the author helped build the NVIDIA compiler.

## Sources

NVIDIA cuda-oxide: https://github.com/NVlabs/cuda-oxide
