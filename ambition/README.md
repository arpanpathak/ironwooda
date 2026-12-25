# Ambition: Engineering Memoranda

These five documents record the current architecture of `ironwooda` at version `0.2.0` and define the engineering sequence required to grow it into a general-purpose portable GPU compute runtime.

| Document | Scope |
| :--- | :--- |
| [01. Runtime Architecture](01-runtime-architecture.md) | Sound mechanisms in `0.2.0`, structural limits, immediate technical debts, and architectural decisions |
| [02. Kernel Representation](02-kernel-language.md) | Limits of the `stringify!`-based `kernel!` macro and the case for a `syn`-parsed Rust subset with a CPU interpreter |
| [03. Strategy](03-strategy.md) | Market position relative to CUDA and PyTorch, pedagogical goals, and defenses against hidden performance cliffs |
| [04. Hardware Fleet](04-hardware-fleet.md) | Testbed machines, driver diversity across vendors, and the roles of Vulkan Compute and CUDA backends |
| [05. Roadmap](05-roadmap.md) | Dependency-ordered engineering stages from Stage 0 through Stage 5, each bound to one measurable deliverable |

The objective of `ironwooda` is to make portable, numerically verified parallel computing practical on the hardware available to students, researchers, and engineers, from a single-core ARM Mali-G52 single-board computer to a 128 GB NVIDIA Blackwell workstation, using one Rust codebase with zero external build dependencies.
