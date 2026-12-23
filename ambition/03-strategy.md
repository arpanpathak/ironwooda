# 03 · Strategy

December 2026

The situation composes itself into an irony. The author has contributed
to cuda-oxide, NVIDIA's official compiler that turns idiomatic Rust into
PTX. The author holds an Orin NX Super and a 128-gigabyte Blackwell
Thor, the strongest edge-AI hardware NVIDIA sells. The author's own
runtime runs on none of it. The joke contains the entire strategy, which
opens with two refusals.

## Two refusals

Refuse to out-compute NVIDIA. The company owns the silicon, the
compiler, cuBLAS and cuDNN, and a generation of programmers trained by
Kirk and Hwu's *Programming Massively Parallel Processors*. No third
party wins that contest, and attempting it spends the one asset a small
project cannot spare.

Refuse to out-ease PyTorch on NVIDIA hardware. A pitch of "easy GPU math
for CUDA users" loses to `torch.matmul` before it begins. Easy and fast
on NVIDIA silicon is occupied territory, doubly so now that NVIDIA ships
official Rust. The wedge lies where neither incumbent stands.

## The uncontested territory

Every edge-AI board sold is a device CUDA will never touch. Mali GPUs on
RK3588-class boards, headless embedded Linux without X11, MacBooks,
single-board computers at every price point: none run CUDA, and PyTorch
barely survives on them. On such hardware a zero-dependency Rust runtime
with automatic device discovery and a CPU fallback is not a competitor
to NVIDIA's stack; it is the only offering of its kind. The market grows
with every board shipped, and the territory stays uncontested because
the incumbents have no incentive to enter it.

Ironwooda's claim fits the territory: one codebase, zero build
dependencies, verified numerics, running unchanged from a thirty-dollar
Mali board to a Blackwell Thor. Document 04 assembles that
demonstration.

## The PMPP lesson, generalized

*Programming Massively Parallel Processors* succeeded not by documenting
CUDA's API but by teaching the mental model: warps, tiles, the memory
hierarchy, occupancy. The syntax was incidental; the thinking was the
product. Ironwooda's companion book and its benchmark tables teach the
same model in portable form. The register-tiling chapter shows identical
thinking earning 8.2 GF/s on a G52 and 243 GF/s on an Iris. The ambition
worth stating plainly: become the PMPP of portable parallel thought,
where the pedagogy demonstrates that tenfold gains come from thinking,
not from the vendor.

## The trap that kills easy runtimes

Ergonomic runtimes die one specific way. Delightful demos, then a real
workload arrives, then the abstraction silently forfeits an order of
magnitude, and the user flees to the vendor SDK with a grievance.
Ironwooda already carries the defenses. The `MatmulAlgo` tier enum
declares when the fast path applies; the `kernel!` macro declares when
the IR does not; the CPU oracle declares whether the result is right. An
abstraction that lies about its limits is worse than a low-level API
that tells the truth. Easy without powerful is a toy, and the gap list
of Documents 01 and 05 marks the distance between them.

## The position, in one sentence

Ironwooda will never out-compute NVIDIA; it will own the territory
NVIDIA abandoned. Portable, dependency-free, verified parallel
programming on every device CUDA cannot reach, with the ceiling known
precisely, from the inside, because the author helped build NVIDIA's own
compiler.

## Sources

NVIDIA, *cuda-oxide*: <https://github.com/NVlabs/cuda-oxide>
