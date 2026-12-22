#!/usr/bin/env python3
"""Generates light and dark geometric chapter plates (art/ch01-plate.svg .. ch06-plate.svg)
and the book cover (art/cover.svg) matching the engineering-monograph aesthetic."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import figkit

ART = ROOT / "src" / "art"

THEMES = {
    "light": {
        "bg": "#F7F9FC",
        "border": "#D0DAE6",
        "grid": "#E3EAF4",
        "ink": "#161B26",
        "muted": "#526075",
        "card": "#FFFFFF",
        "blue": ("#DCE9FD", "#1A5FC4"),
        "teal": ("#D3EFEA", "#0E7168"),
        "amber": ("#FDF0D1", "#B45309"),
        "purple": ("#E5E4FC", "#4F46E5"),
        "coral": ("#FBE3DA", "#C2410C"),
        "green": ("#DCFCE7", "#15803D"),
    },
    "dark": {
        "bg": "#111622",
        "border": "#26334D",
        "grid": "#192235",
        "ink": "#F4F8FF",
        "muted": "#94A3B8",
        "card": "#182032",
        "blue": ("#172B4D", "#60A5FA"),
        "teal": ("#113136", "#2DD4BF"),
        "amber": ("#34240D", "#FBBF24"),
        "purple": ("#241D47", "#A78BFA"),
        "coral": ("#3B1B15", "#FB923C"),
        "green": ("#113222", "#4ADE80"),
    },
}


def grid_svg(w, h, step, stroke):
    lines = []
    for x in range(step, w, step):
        lines.append(f'<line x1="{x}" y1="1" x2="{x}" y2="{h - 1}" stroke="{stroke}" stroke-width="0.75"/>')
    for y in range(step, h, step):
        lines.append(f'<line x1="1" y1="{y}" x2="{w - 1}" y2="{y}" stroke="{stroke}" stroke-width="0.75"/>')
    return "\n  ".join(lines)


def icon_at(name, x, y, size, color):
    s = size / 24.0
    return f'<g transform="translate({x:.1f} {y:.1f}) scale({s:.3f})" fill="{color}">{figkit.icon_markup(name)}</g>'


def plate_shell(t, num, title, sub1, sub2, footer, accent_key, right_svg, aria):
    ac_bg, ac = t[accent_key]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" width="960" height="360" shape-rendering="geometricPrecision" text-rendering="geometricPrecision" role="img" aria-label="{aria}">
  <style>
    .sans {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
    .mono {{ font-family: "SF Mono", SFMono-Regular, ui-monospace, Menlo, Consolas, monospace; }}
  </style>
  <rect x="0.5" y="0.5" width="959" height="359" rx="14" fill="{t['bg']}" stroke="{t['border']}" stroke-width="1"/>
  {grid_svg(960, 360, 40, t['grid'])}
  <rect x="44" y="40" width="44" height="4" rx="2" fill="{ac}"/>
  <text x="44" y="88" class="mono" font-size="38" font-weight="700" fill="{ac}" letter-spacing="-0.03em">{num}</text>
  <text x="44" y="130" class="sans" font-size="24" font-weight="750" fill="{t['ink']}" letter-spacing="-0.015em">{title}</text>
  <text x="44" y="158" class="mono" font-size="11" font-weight="600" fill="{t['muted']}" letter-spacing="0.06em">{sub1}</text>
  <text x="44" y="176" class="mono" font-size="11" font-weight="600" fill="{t['muted']}" letter-spacing="0.06em">{sub2}</text>
  <line x1="44" y1="296" x2="316" y2="296" stroke="{t['border']}" stroke-width="1"/>
  <text x="44" y="320" class="mono" font-size="10.5" fill="{t['muted']}">{footer}</text>
  {right_svg}
</svg>
'''


def plate_ch01(t):
    ab, aa = t["amber"]
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    tb, ta = t["teal"]
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">POWER ISLANDS · DVFS VOLTAGE SCALING</text>
  <rect x="372" y="78" width="146" height="62" rx="10" fill="{ab}" stroke="{aa}" stroke-width="1.8"/>
  {icon_at("bolt", 386, 97, 24, aa)}
  <text x="418" y="105" class="mono" font-size="12" font-weight="700" fill="{aa}">5.00 V IN</text>
  <text x="418" y="123" class="mono" font-size="10" fill="{t['muted']}">USB-C / 3A</text>

  <line x1="518" y1="109" x2="554" y2="109" stroke="{aa}" stroke-width="2"/>
  <polygon points="558,109 550,104.5 550,113.5" fill="{aa}"/>

  <rect x="560" y="78" width="154" height="62" rx="10" fill="{t['card']}" stroke="{aa}" stroke-width="1.8"/>
  {icon_at("tune", 574, 97, 24, aa)}
  <text x="606" y="105" class="mono" font-size="12" font-weight="700" fill="{t['ink']}">RK809 PMIC</text>
  <text x="606" y="123" class="mono" font-size="10" fill="{t['muted']}">I2C0 DVFS</text>

  <line x1="714" y1="109" x2="750" y2="109" stroke="{ta}" stroke-width="2"/>
  <polygon points="754,109 746,104.5 746,113.5" fill="{ta}"/>

  <rect x="756" y="78" width="160" height="62" rx="10" fill="{pb}" stroke="{pa}" stroke-width="1.8"/>
  {icon_at("memory", 770, 97, 24, pa)}
  <text x="802" y="105" class="mono" font-size="12" font-weight="700" fill="{pa}">VDD_GPU</text>
  <text x="802" y="123" class="mono" font-size="10" fill="{t['muted']}">0.80–1.00 V</text>

  <text x="372" y="176" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">UNIFIED MEMORY ARCHITECTURE (SHARED LPDDR4)</text>
  <rect x="372" y="190" width="260" height="62" rx="10" fill="{bb}" stroke="{ba}" stroke-width="1.8"/>
  {icon_at("developer_board", 388, 209, 24, ba)}
  <text x="422" y="216" class="mono" font-size="12" font-weight="700" fill="{ba}">4x Cortex-A55</text>
  <text x="422" y="234" class="mono" font-size="10" fill="{t['muted']}">1.8 GHz ARMv8.2-A</text>

  <rect x="656" y="190" width="260" height="62" rx="10" fill="{pb}" stroke="{pa}" stroke-width="1.8"/>
  {icon_at("apps", 672, 209, 24, pa)}
  <text x="706" y="216" class="mono" font-size="12" font-weight="700" fill="{pa}">Mali-G52 2EE</text>
  <text x="706" y="234" class="mono" font-size="10" fill="{t['muted']}">200–800 MHz · 0x7402</text>

  <rect x="372" y="268" width="544" height="52" rx="10" fill="{tb}" stroke="{ta}" stroke-width="1.8"/>
  {icon_at("layers", 390, 282, 24, ta)}
  <text x="424" y="299" class="mono" font-size="12" font-weight="700" fill="{ta}">AXI4 COHERENT INTERCONNECT  +  UNIFIED LPDDR4 (1.10 V)</text>
'''
    return plate_shell(
        t, "01", "Silicon &amp; Power",
        "RK3566 SOC · RK809 PMIC",
        "DVFS RAILS · UNIFIED RAM",
        "P = C · V^2 · f  (200 to 800 MHz)",
        "amber", r, "Chapter 1 plate: Power delivery rails and unified memory architecture",
    )


def plate_ch02(t):
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    tb, ta = t["teal"]
    cb, ca = t["coral"]
    lanes = []
    for i in range(8):
        x = 372 + i * 68
        fill, stroke = (pb, pa) if i < 4 else (tb, ta)
        lanes.append(f'<rect x="{x}" y="82" width="58" height="44" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>')
        lanes.append(f'<text x="{x + 29}" y="109" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{stroke}">L{i}</text>')
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">8-WIDE LOCKSTEP WARP (SINGLE PC · VECTOR REGISTER FILE)</text>
  {''.join(lanes)}
  <text x="372" y="160" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">ROOFLINE CEILING · OPERATIONAL INTENSITY (FLOP / BYTE)</text>
  <rect x="372" y="172" width="544" height="148" rx="10" fill="{t['card']}" stroke="{t['border']}" stroke-width="1.5"/>
  <line x1="408" y1="296" x2="892" y2="296" stroke="{t['muted']}" stroke-width="1.4"/>
  <line x1="408" y1="296" x2="408" y2="190" stroke="{t['muted']}" stroke-width="1.4"/>
  <polyline points="408,292 610,206 882,206" fill="none" stroke="{ta}" stroke-width="2.8" stroke-linejoin="round"/>
  <circle cx="465" cy="268" r="6" fill="{cb}" stroke="{ca}" stroke-width="2"/>
  <text x="478" y="272" class="mono" font-size="10" font-weight="700" fill="{ca}">Naive (0.25 F/B)</text>
  <circle cx="565" cy="226" r="6" fill="{bb}" stroke="{ba}" stroke-width="2"/>
  <text x="578" y="232" class="mono" font-size="10" font-weight="700" fill="{ba}">8x8 Tiled (2.0 F/B)</text>
  <circle cx="712" cy="206" r="7" fill="{pb}" stroke="{pa}" stroke-width="2"/>
  <text x="712" y="194" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="{pa}">Reg32 (8.0 F/B)</text>
  <circle cx="834" cy="206" r="7" fill="{tb}" stroke="{ta}" stroke-width="2"/>
  <text x="834" y="194" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="{ta}">f16x2 (16 F/B)</text>
'''
    return plate_shell(
        t, "02", "Execution Model",
        "SIMT WARPS · COALESCING",
        "ROOFLINE · ARITHMETIC INTENSITY",
        "Warp widths: 8 (Mali) · 16 (Valhall) · 32 (Metal/CUDA)",
        "purple", r, "Chapter 2 plate: Lockstep warp lanes and roofline curve",
    )


def plate_ch03(t):
    bb, ba = t["blue"]
    ab, aa = t["amber"]
    tb, ta = t["teal"]
    pb, pa = t["purple"]
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">PRIVILEGE BOUNDARY · LINUX PANFROST DRM PIPELINE</text>
  <rect x="372" y="78" width="544" height="62" rx="10" fill="{bb}" stroke="{ba}" stroke-width="1.8"/>
  {icon_at("terminal", 388, 97, 24, ba)}
  <text x="424" y="105" class="mono" font-size="12" font-weight="700" fill="{ba}">EL0 User Space  ·  ioctl(/dev/dri/renderD128)</text>
  <text x="424" y="123" class="mono" font-size="10" fill="{t['muted']}">CREATE_BO · MMAP_BO · SUBMIT · WAIT_BO · GEM_CLOSE</text>

  <line x1="644" y1="140" x2="644" y2="162" stroke="{aa}" stroke-width="2"/>
  <polygon points="644,166 639.5,158 648.5,158" fill="{aa}"/>

  <rect x="372" y="168" width="544" height="62" rx="10" fill="{ab}" stroke="{aa}" stroke-width="1.8"/>
  {icon_at("shield", 388, 187, 24, aa)}
  <text x="424" y="195" class="mono" font-size="12" font-weight="700" fill="{aa}">EL1 Linux Kernel  ·  panfrost DRM + Mali MMU</text>
  <text x="424" y="213" class="mono" font-size="10" fill="{t['muted']}">GEM allocator · 500 ms watchdog · JS_HEAD_NEXT MMIO</text>

  <line x1="644" y1="230" x2="644" y2="252" stroke="{ta}" stroke-width="2"/>
  <polygon points="644,256 639.5,248 648.5,248" fill="{ta}"/>

  <rect x="372" y="258" width="544" height="62" rx="10" fill="{tb}" stroke="{ta}" stroke-width="1.8"/>
  {icon_at("notifications_active", 388, 277, 24, ta)}
  <text x="424" y="285" class="mono" font-size="12" font-weight="700" fill="{ta}">Mali Job Manager  ·  Bifrost v7 Descriptors</text>
  <text x="424" y="303" class="mono" font-size="10" fill="{t['muted']}">NULL ping (0x1) · WRITE_VALUE BO · GIC IRQ completion</text>
'''
    return plate_shell(
        t, "03", "Panfrost DRM",
        "IOCTL CONTRACTS · GEM BO",
        "BIFROST V7 · MALI MMU",
        "Zero Vulkan · 6 raw ioctl(2) system calls",
        "teal", r, "Chapter 3 plate: Linux Panfrost DRM privilege layers",
    )


def plate_ch04(t):
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    tb, ta = t["teal"]
    ab, aa = t["amber"]
    gb, ga = t["green"]
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">ERGONOMIC RUST API · MODULAR ARCHITECTURE</text>
  <rect x="372" y="78" width="544" height="68" rx="10" fill="{bb}" stroke="{ba}" stroke-width="1.8"/>
  {icon_at("code", 388, 100, 24, ba)}
  <text x="424" y="106" class="mono" font-size="12" font-weight="700" fill="{ba}">Array  ·  Matrix  ·  MatrixF16  ·  Expr  ·  Pipe</text>
  <text x="424" y="126" class="mono" font-size="10.5" fill="{t['muted']}">(&amp;x + &amp;y)?.pipe().mul(2.0).relu().run()  |  a.matmul(&amp;b)?</text>

  <text x="372" y="178" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">HARDWARE-AGNOSTIC MULTI-BACKEND DISPATCH</text>
  <rect x="372" y="192" width="128" height="126" rx="10" fill="{ab}" stroke="{aa}" stroke-width="1.8"/>
  {icon_at("developer_board", 422, 210, 28, aa)}
  <text x="436" y="264" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="{aa}">Linux</text>
  <text x="436" y="282" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">GBM/GLES</text>
  <text x="436" y="298" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">Mali/Mesa</text>

  <rect x="510" y="192" width="128" height="126" rx="10" fill="{tb}" stroke="{ta}" stroke-width="1.8"/>
  {icon_at("laptop", 560, 210, 28, ta)}
  <text x="574" y="264" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="{ta}">macOS</text>
  <text x="574" y="282" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">Metal 3</text>
  <text x="574" y="298" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">ObjC FFI</text>

  <rect x="648" y="192" width="128" height="126" rx="10" fill="{pb}" stroke="{pa}" stroke-width="1.8"/>
  {icon_at("memory", 698, 210, 28, pa)}
  <text x="712" y="264" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="{pa}">Panfrost</text>
  <text x="712" y="282" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">Raw DRM</text>
  <text x="712" y="298" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">ioctl(2)</text>

  <rect x="786" y="192" width="130" height="126" rx="10" fill="{gb}" stroke="{ga}" stroke-width="1.8"/>
  {icon_at("apps", 837, 210, 28, ga)}
  <text x="851" y="264" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="{ga}">CPU</text>
  <text x="851" y="282" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">All Cores</text>
  <text x="851" y="298" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">Scoped</text>
'''
    return plate_shell(
        t, "04", "Runtime Design",
        "PORTABLE KERNEL DSL",
        "FUSED PIPELINES · RAII",
        "One codebase: Mali · Metal · Mesa · Multi-Core CPU",
        "blue", r, "Chapter 4 plate: Portable multi-backend Rust runtime architecture",
    )


def plate_ch05(t):
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    tb, ta = t["teal"]
    ab, aa = t["amber"]
    cells = []
    for row in range(4):
        for col in range(4):
            x = 690 + col * 52
            y = 104 + row * 48
            fill, stroke = (pb, pa) if (row + col) % 2 == 0 else (tb, ta)
            cells.append(f'<rect x="{x}" y="{y}" width="44" height="40" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
            cells.append(f'<text x="{x + 22}" y="{y + 24}" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="{stroke}">c{row}{col}</text>')
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">SHARED WORKGROUP TILES</text>
  <rect x="372" y="82" width="128" height="226" rx="10" fill="{bb}" stroke="{ba}" stroke-width="1.8"/>
  <text x="436" y="114" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{ba}">tile_a</text>
  <text x="436" y="136" text-anchor="middle" class="mono" font-size="10.5" fill="{t['muted']}">32 x 8</text>
  <text x="436" y="156" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">vec4 loads</text>
  <rect x="392" y="180" width="88" height="36" rx="6" fill="{ab}" stroke="{aa}" stroke-width="1.6"/>
  <text x="436" y="202" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="{aa}">a0..a3</text>
  <text x="436" y="286" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">1 load / thr</text>

  <rect x="520" y="82" width="144" height="96" rx="10" fill="{tb}" stroke="{ta}" stroke-width="1.8"/>
  <text x="592" y="114" text-anchor="middle" class="mono" font-size="12" font-weight="700" fill="{ta}">tile_b [8][8]</text>
  <text x="592" y="136" text-anchor="middle" class="mono" font-size="10.5" fill="{t['muted']}">8 x 32 (vec4)</text>
  <text x="592" y="156" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">coalesced 128B</text>

  <rect x="520" y="198" width="144" height="110" rx="10" fill="{t['card']}" stroke="{aa}" stroke-width="1.8"/>
  {icon_at("bolt", 580, 212, 24, aa)}
  <text x="592" y="256" text-anchor="middle" class="mono" font-size="11.5" font-weight="700" fill="{aa}">256 FLOPs</text>
  <text x="592" y="274" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">per thread</text>
  <text x="592" y="292" text-anchor="middle" class="mono" font-size="10" fill="{t['muted']}">per barrier</text>

  <text x="690" y="88" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">4x4 REGISTER MICRO-TILE</text>
  {''.join(cells)}
'''
    return plate_shell(
        t, "05", "Kernel Tuning",
        "32x32 REGISTER TILING",
        "VEC4 LOADS · PACKED FP16",
        "16.0 FLOP/Byte intensity · 50% DRAM footprint",
        "coral", r, "Chapter 5 plate: 32x32 shared tiling and 4x4 register micro-tile",
    )


def plate_ch06(t):
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    tb, ta = t["teal"]
    ab, aa = t["amber"]
    gb, ga = t["green"]
    bars = [
        ("CPU 1c", 48, t["border"], t["muted"], "1.10 GF/s"),
        ("CPU 4c", 168, bb, ba, "3.86 GF/s"),
        ("8x8 Tile", 110, ab, aa, "2.51 GF/s"),
        ("Reg32 f32", 346, pb, pa, "7.94 GF/s (7.22x)"),
        ("Reg32 f16", 498, tb, ta, "11.44 GF/s (10.40x)"),
    ]
    bar_svg = []
    for idx, (lbl, w, bg, ac, val) in enumerate(bars):
        y = 84 + idx * 46
        bar_svg.append(f'<text x="372" y="{y + 22}" class="mono" font-size="11" font-weight="700" fill="{t["ink"]}">{lbl}</text>')
        bar_svg.append(f'<rect x="452" y="{y + 4}" width="{w * 0.88:.1f}" height="28" rx="6" fill="{bg}" stroke="{ac}" stroke-width="1.6"/>')
        bar_svg.append(f'<text x="{452 + w * 0.88 + 8:.1f}" y="{y + 22}" class="mono" font-size="10.5" font-weight="700" fill="{ac}">{val}</text>')
    r = f'''
  <text x="372" y="64" class="mono" font-size="10" font-weight="700" fill="{t['muted']}">MEASURED 1024x1024 GEMM · ORANGE PI 3B (MALI-G52 2EE)</text>
  {''.join(bar_svg)}
  <text x="372" y="330" class="mono" font-size="10.5" font-weight="700" fill="{ga}">macOS Metal 3 (Intel Iris Plus): 591.44 GFLOP/s (126.79x vs 1c, 55.12x vs 8c)</text>
'''
    return plate_shell(
        t, "06", "Benchmarks",
        "MALI-G52 2EE · METAL 3",
        "VERIFIED 0.00e0 ERROR",
        "Up to 10.40x (Mali-G52) and 126.79x (Metal 3)",
        "green", r, "Chapter 6 plate: Cross-hardware measured GPU speedup bars",
    )


def cover_svg(t):
    ab, aa = t["amber"]
    tb, ta = t["teal"]
    bb, ba = t["blue"]
    pb, pa = t["purple"]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" width="800" height="500" shape-rendering="geometricPrecision" text-rendering="geometricPrecision" role="img" aria-label="Ironwooda Book Cover: Portable GPU Compute from First Principles">
  <style>
    .sans {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
    .mono {{ font-family: "SF Mono", SFMono-Regular, ui-monospace, Menlo, Consolas, monospace; }}
  </style>
  <rect x="0.5" y="0.5" width="799" height="499" rx="18" fill="{t['bg']}" stroke="{t['border']}" stroke-width="1.4"/>
  {grid_svg(800, 500, 40, t['grid'])}
  <rect x="48" y="44" width="64" height="5" rx="2.5" fill="{aa}"/>
  <text x="48" y="80" class="mono" font-size="12" font-weight="700" letter-spacing="2" fill="{ta}">SYSTEMS MONOGRAPH · RUST 2024 · PORTABLE GPU COMPUTE</text>
  <text x="48" y="138" class="sans" font-size="48" font-weight="800" letter-spacing="-0.02em" fill="{t['ink']}">Ironwooda</text>
  <text x="48" y="176" class="sans" font-size="22" font-weight="600" fill="{t['muted']}">Portable GPU Compute from First Principles</text>
  <text x="48" y="210" class="mono" font-size="12" fill="{t['muted']}">Power Rails · Lockstep Warps · Panfrost DRM · Register Tiling · Metal 3</text>

  <g transform="translate(48, 250)">
    <rect x="0" y="0" width="164" height="118" rx="12" fill="{ab}" stroke="{aa}" stroke-width="1.8"/>
    {icon_at("bolt", 16, 16, 26, aa)}
    <text x="16" y="68" class="mono" font-size="13" font-weight="700" fill="{aa}">Power &amp; SoC</text>
    <text x="16" y="88" class="mono" font-size="10.5" fill="{t['muted']}">RK809 PMIC</text>
    <text x="16" y="104" class="mono" font-size="10.5" fill="{t['muted']}">200–800 MHz</text>

    <rect x="180" y="0" width="164" height="118" rx="12" fill="{pb}" stroke="{pa}" stroke-width="1.8"/>
    {icon_at("apps", 196, 16, 26, pa)}
    <text x="196" y="68" class="mono" font-size="13" font-weight="700" fill="{pa}">SIMT Warps</text>
    <text x="196" y="88" class="mono" font-size="10.5" fill="{t['muted']}">8 / 16 / 32 wide</text>
    <text x="196" y="104" class="mono" font-size="10.5" fill="{t['muted']}">Roofline Model</text>

    <rect x="360" y="0" width="164" height="118" rx="12" fill="{tb}" stroke="{ta}" stroke-width="1.8"/>
    {icon_at("terminal", 376, 16, 26, ta)}
    <text x="376" y="68" class="mono" font-size="13" font-weight="700" fill="{ta}">Bare Metal</text>
    <text x="376" y="88" class="mono" font-size="10.5" fill="{t['muted']}">Panfrost DRM</text>
    <text x="376" y="104" class="mono" font-size="10.5" fill="{t['muted']}">Metal 3 FFI</text>

    <rect x="540" y="0" width="164" height="118" rx="12" fill="{bb}" stroke="{ba}" stroke-width="1.8"/>
    {icon_at("memory", 556, 16, 26, ba)}
    <text x="556" y="68" class="mono" font-size="13" font-weight="700" fill="{ba}">Speedup</text>
    <text x="556" y="88" class="mono" font-size="10.5" fill="{t['muted']}">10.4x Mali-G52</text>
    <text x="556" y="104" class="mono" font-size="10.5" fill="{t['muted']}">126.8x Metal 3</text>
  </g>

  <line x1="48" y1="414" x2="752" y2="414" stroke="{t['border']}" stroke-width="1.2"/>
  <text x="48" y="446" class="sans" font-size="16" font-weight="650" fill="{t['ink']}">Arpan Pathak</text>
  <text x="752" y="446" text-anchor="end" class="mono" font-size="12" fill="{t['muted']}">Verified on Orange Pi 3B (RK3566) &amp; macOS Metal 3</text>
</svg>
'''


def main():
    (ART / "dark").mkdir(parents=True, exist_ok=True)
    builders = {
        "ch01-plate": plate_ch01,
        "ch02-plate": plate_ch02,
        "ch03-plate": plate_ch03,
        "ch04-plate": plate_ch04,
        "ch05-plate": plate_ch05,
        "ch06-plate": plate_ch06,
        "cover": cover_svg,
    }
    for name, fn in builders.items():
        (ART / f"{name}.svg").write_text(fn(THEMES["light"]), encoding="utf-8")
        (ART / "dark" / f"{name}.svg").write_text(fn(THEMES["dark"]), encoding="utf-8")
    print(f"Generated {len(builders)} light + dark chapter plates in {ART}")


if __name__ == "__main__":
    main()
