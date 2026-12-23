# 03 · Strategy

December 2026

The project author contributed to cuda-oxide, NVIDIA's official compiler that turns idiomatic Rust into PTX, owns a Jetson Orin NX Super (16 GB) and a 128 GB Blackwell Jetson Thor, and maintains a runtime that runs on none of that hardware.

Competing with NVIDIA on throughput is closed: NVIDIA owns the silicon, the compiler, cuBLAS and cuDNN, and a generation of programmers trained by Kirk and Hwu's *Programming Massively Parallel Processors*. Competing with PyTorch on NVIDIA hardware is equally closed: a user with CUDA hardware already has `torch.matmul`, and NVIDIA now ships official Rust through cuda-oxide.

CUDA does not exist on edge hardware. Mali GPUs on RK3588-class boards, headless embedded Linux without X11, MacBooks, and single-board computers at every price point run no CUDA and run PyTorch poorly, and on those devices a zero-dependency Rust runtime with automatic device discovery and a CPU fallback faces no direct competitor. The market grows with every board shipped, and the incumbents have no incentive to enter it. The claim: one codebase, zero build dependencies, verified numerics, unchanged from a Mali-G52 board to a Blackwell Thor. Document 04 states the hardware plan.

PMPP succeeded not by documenting CUDA's API but by teaching the mental model: warps, tiles, the memory hierarchy, occupancy. The syntax was incidental. The companion book and the benchmark tables teach the same model in portable form, with the register-tiling chapter showing identical technique earning 8.2 GF/s on a G52 and 243 GF/s on an Iris. The goal is the PMPP of portable parallel thought: pedagogy that demonstrates tenfold gains come from technique, not from the vendor.

Ergonomic runtimes fail in one recognizable way: the demo is pleasant, the real workload arrives, the abstraction silently forfeits an order of magnitude, and the user flees to the vendor SDK. ironwooda already carries three defenses against that failure. `MatmulAlgo` declares when the fast path applies, `kernel!` declares when the IR does not, and the CPU reference declares whether the result is correct. An abstraction that hides its limits is worse than a low-level API that states them, and easy without fast is insufficient. Documents 01 and 05 state the distance.

Position: ironwooda does not compete with NVIDIA on throughput. It owns the territory NVIDIA abandoned, on every device CUDA cannot reach, with the ceiling known precisely: the author helped build NVIDIA's compiler.

## Sources

NVIDIA cuda-oxide: https://github.com/NVlabs/cuda-oxide
