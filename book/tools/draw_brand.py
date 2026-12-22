#!/usr/bin/env python3
"""Generate crisp light Material Design feature cards and architecture boxes for README.md."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import figkit  # noqa: E402


def build_feature_cards_fig() -> figkit.Fig:
    """Build a crisp light 2x2 Material Design feature card grid for the README."""
    f = figkit.Fig(
        "feature_cards",
        "Core Capabilities: Named Macros, Algebraic Expression IR, and Portable Hardware Execution",
        228,
    )

    f.node(
        28, 12, 362, 96, "amber",
        [
            "Scientific Types & Macros (src/sci/)",
            ("array!(start=.., end=.., steps=..)", "small"),
            ("matrix!(rows=.., cols=.., fill=..)", "small"),
        ],
        icon="widgets",
        icon_size=28,
    )
    f.node(
        410, 12, 362, 96, "teal",
        [
            "Algebraic Expression IR (src/dsl/)",
            ("Pure Rust Expr & KernelBody AST", "small"),
            ("Lowers to GLSL 3.10 ES, Metal 3, and CPU", "small"),
        ],
        icon="code",
        icon_size=28,
    )
    f.node(
        28, 122, 362, 96, "blue",
        [
            "Cross-Hardware GEMM Benchmarks",
            ("Mali-G52 (16 FP32 ALUs): 11.57 GF/s (10.9x)", "small"),
            ("Iris Plus (512 FP32 ALUs): 591.44 GF/s (127x)", "small"),
        ],
        icon="bolt",
        icon_size=28,
    )
    f.node(
        410, 122, 362, 96, "green",
        [
            "Watchdog Safety and Direct DRM",
            ("Auto row striping below 500 ms panfrost limit", "small"),
            ("Direct Linux ioctl(2) descriptors + fault decoder", "small"),
        ],
        icon="shield",
        icon_size=28,
    )

    return f


def build_architecture_fig() -> figkit.Fig:
    """Build a crisp light Material Design boxed architecture diagram for the README."""
    f = figkit.Fig(
        "architecture_boxes",
        "Ironwooda Architecture: Scientific Types, Algebraic Expression IR, and Hardware Backends",
        332,
    )

    sci = f.node(
        28, 12, 744, 72, "amber",
        [
            "Scientific API & Macros   (src/sci/)",
            ("Array, Matrix, MatrixF16  |  array!(...)  matrix!(...)  |  Native +, -, *, /  .matmul()  .to_f16()", "small"),
        ],
        icon="widgets",
        icon_size=28,
    )

    dsl = f.node(
        28, 114, 234, 86, "teal",
        [
            "Algebraic IR (src/dsl/)",
            ("Expr & KernelBody AST", "small"),
            ("GLSL 3.10 ES, MSL, CPU", "small"),
        ],
        icon="code",
        icon_size=26,
    )
    ops = f.node(
        283, 114, 234, 86, "purple",
        [
            "Tiled Ops (src/ops/)",
            ("4-tier GEMM (f32 + f16x2)", "small"),
            ("Fused Pipe via Expr AST", "small"),
        ],
        icon="tune",
        icon_size=26,
    )
    rt = f.node(
        538, 114, 234, 86, "blue",
        [
            "Runtime (src/runtime/)",
            ("Rc<Gpu>, Buf<T>, Mat<T>", "small"),
            ("Kernel cache + striping", "small"),
        ],
        icon="layers",
        icon_size=26,
    )

    for box in (dsl, ops, rt):
        f.wire([(box.cx, sci.y + sci.h), (box.cx, box.y)], tone="amber")

    mali = f.node(
        28, 232, 174, 84, "amber",
        [
            "ARM Mali DRM",
            ("16 ALUs · 200-800 MHz", "small"),
            ("11.57 GF/s (10.9x)", "small"),
        ],
        icon="developer_board",
        icon_size=24,
    )
    mesa = f.node(
        218, 232, 174, 84, "teal",
        [
            "Linux Mesa",
            ("Headless DRM/EGL", "small"),
            ("Adreno, Intel, AMD", "small"),
        ],
        icon="memory",
        icon_size=24,
    )
    metal = f.node(
        408, 232, 174, 84, "blue",
        [
            "Apple Metal 3",
            ("512 ALUs · Gen11 G7", "small"),
            ("591.44 GF/s (127x)", "small"),
        ],
        icon="laptop",
        icon_size=24,
    )
    cpu = f.node(
        598, 232, 174, 84, "green",
        [
            "Multi-Core CPU",
            ("std::thread::scope", "small"),
            ("Expr::eval fallback", "small"),
        ],
        icon="dns",
        icon_size=24,
    )

    rail_y = 216
    for top_box in (dsl, ops, rt):
        f.wire([(top_box.cx, top_box.y + top_box.h), (top_box.cx, rail_y)], tone="gray", head=False)

    f.rule(mali.cx, rail_y, cpu.cx, rail_y, tone="gray", width=1.8)

    for hw_box, tone in ((mali, "amber"), (mesa, "teal"), (metal, "blue"), (cpu, "green")):
        f.wire([(hw_box.cx, rail_y), (hw_box.cx, hw_box.y)], tone=tone)

    return f


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    cards_fig = build_feature_cards_fig()
    (ASSETS / "feature-cards.svg").write_text(
        cards_fig.render(figkit.LIGHT, []), encoding="utf-8"
    )

    arch_fig = build_architecture_fig()
    notes = [
        "Identical Rust application code runs natively across Linux DRM/Mali/Mesa GPUs, macOS Metal 3 GPUs, and multi-core host CPUs."
    ]
    (ASSETS / "architecture-boxes.svg").write_text(
        arch_fig.render(figkit.LIGHT, notes), encoding="utf-8"
    )
    print("Generated README feature cards and architecture boxes in assets/")


if __name__ == "__main__":
    main()
