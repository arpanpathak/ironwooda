# Ambition: Engineering Memoranda for Ironwooda

These five memoranda record the architectural state of `ironwooda` at version `0.2.0` and set out the engineering path from a verified linear-algebra prototype to a general-purpose portable compute runtime.

| Document | Focus |
| :--- | :--- |
| [01. Runtime Architecture](01-runtime-architecture.md) | What holds up in `0.2.0`, where the current design hits structural limits, and which engineering debts to retire first |
| [02. Kernel Representation](02-kernel-language.md) | Why the stringified `kernel!` macro breaks down at scale and how a `syn`-parsed Rust subset restores type checking and CPU verification |
| [03. Strategy](03-strategy.md) | Where `ironwooda` fits alongside CUDA and PyTorch, why pedagogy matters as much as raw speed, and how honest abstractions avoid performance cliffs |
| [04. Hardware Fleet](04-hardware-fleet.md) | Driver diversity across embedded ARM, integrated laptop GPUs, desktop x86, and NVIDIA Blackwell, plus the case for Vulkan and CUDA backends |
| [05. Roadmap](05-roadmap.md) | A dependency-ordered sequence of engineering stages, each anchored to one measurable deliverable |

The guiding goal is straightforward: place genuine, understandable parallel computing within reach of every desk and classroom, using one zero-dependency Rust codebase and one numerical verification story spanning five orders of magnitude of hardware, from a single-core Mali-G52 board to a 128 GB Blackwell workstation.
