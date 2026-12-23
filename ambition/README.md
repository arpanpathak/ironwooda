# Ambition

Engineering memoranda for ironwooda, December 2026. Five documents record
the analysis behind the project's next phase: a critique of the
architecture as it stands, a decision on the kernel language, a statement
of strategic position, a plan for the hardware laboratory, and an ordered
roadmap of incremental capability.

Numbering reflects dependency, not chronology. Document 01 supplies the
vocabulary the others use.

| Document | Question answered |
| --- | --- |
| [01 · Runtime Architecture](01-runtime-architecture.md) | What does the current design get right, and what will ambition break? |
| [02 · Kernel Language](02-kernel-language.md) | Can kernel bodies become real Rust, and which kind of "real"? |
| [03 · Strategy](03-strategy.md) | Where lies the territory NVIDIA does not contest? |
| [04 · Hardware Fleet](04-hardware-fleet.md) | Which boards complete the laboratory, and what changes with Blackwell Thor? |
| [05 · Roadmap](05-roadmap.md) | In what order does capability accrete, and what does each stage deliver? |

One thesis runs through all five: ironwooda will never out-compute
NVIDIA, and it need not. The claim is narrower and stronger. One
codebase, zero build dependencies, verified numerics, running unchanged
from a thirty-dollar Mali board to a 128-gigabyte Blackwell Thor.
