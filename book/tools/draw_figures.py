#!/usr/bin/env python3
"""Generates all light and dark Material-Design technical diagrams for the Ironwooda book
using figkit.py + Material Icons, plus the README benchmark speedup SVG."""

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from figkit import Fig


def draw_ch01_power_and_soc():
    f = Fig(
        "ch01_power_and_soc",
        "Figure 1-1. Orange Pi 3B power tree (RK809 PMIC), RK3566 SoC, and GPU wake sequence.",
        452,
    )

    # Column 1: USB-C -> RK809 PMIC
    usbc = f.node(28, 10, 174, 72, "amber", ["USB-C In", ("5.00 V / 3.0 A", "monob")], icon="bolt", icon_size=28)
    pmic = f.rect(28, 118, 174, 214, "c-amber", r=14)
    f.heading(40, 148, "RK809 PMIC", icon="tune", tone="amber")
    f.text(42, 170, "5 Buck + 9 LDO", "small", tone="amber")
    f.cell(40, 184, 150, 28, "amber", [("BUCK2: VDD_GPU", "mono")], kind="card", r=6)
    f.cell(40, 218, 150, 28, "amber", [("BUCK3: VCC_DDR", "mono")], kind="card", r=6)
    f.cell(40, 252, 150, 28, "amber", [("BUCK4: VCC_3V3", "mono")], kind="card", r=6)
    f.cell(40, 288, 150, 28, "gray", [("I2C0 DVFS control", "small")], kind="tonal", r=6)
    f.wire([usbc.bottom(), (115, 118)], tone="amber")

    # Column 2: RK3566 SoC container
    f.rect(232, 10, 344, 322, "c-gray", r=14)
    f.heading(246, 36, "Rockchip RK3566 SoC (22 nm)", icon="developer_board", tone="gray")

    cpu_b = f.node(248, 52, 152, 92, "blue", ["4x Cortex-A55", ("1.8 GHz", "mono"), ("0.80–1.05 V", "small")], icon="memory", layout="top", icon_size=26)
    gpu_b = f.node(412, 52, 148, 92, "purple", ["Mali-G52 2EE", ("200–800 MHz", "mono"), ("0.80–1.00 V", "small")], icon="apps", layout="top", icon_size=26)

    axi = f.node(248, 172, 312, 60, "teal", ["AXI4 Coherent Bus + Mali MMU", ("500 MHz · dual page tables", "small")], icon="swap_horiz", icon_size=28)
    ddr = f.node(248, 254, 312, 62, "green", ["Unified LPDDR4 (1.10 V)", ("Zero-copy shared RAM (8 GB)", "small")], icon="view_module", icon_size=28)

    f.wire([cpu_b.bottom(), (cpu_b.cx, axi.y)], tone="teal")
    f.wire([gpu_b.bottom(), (gpu_b.cx, axi.y)], tone="teal")
    f.wire([axi.bottom(), ddr.top()], tone="green")

    # Orthogonal power wires from PMIC into SoC
    f.wire([(202, 150), (217, 150), (217, 98), (232, 98)], tone="amber")
    f.wire([(202, 220), (232, 220)], tone="amber")
    f.wire([(202, 285), (232, 285)], tone="amber")

    # Bottom GPIO strip
    gpio = f.node(
        28, 354, 548, 84, "red",
        [
            "40-Pin Expansion Header & Debug UART (3.3 V CMOS Only)",
            ("5V: pins 2,4 | 3.3V: pins 1,17 (300 mA) | GND: 6,9,14,20,25,30", "small"),
            ("Signal pins are not 5.0 V tolerant (max 3.6 V before ESD damage)", "small"),
        ],
        icon="warning",
        icon_size=28,
    )
    f.wire([(115, 332), (115, gpio.y)], tone="amber")

    # Column 3: Electrical GPU Wake Sequence
    f.rect(592, 10, 180, 428, "c-gray", r=14)
    f.heading(606, 36, "GPU Wake Flow", icon="timer", tone="purple")

    s1 = f.node(604, 52, 156, 74, "amber", ["1. Idle", ("0.80 V · 200 MHz", "small")], icon="hourglass_top", icon_size=24)
    s2 = f.node(604, 148, 156, 74, "purple", ["2. SUBMIT", ("Ramp 800 MHz", "small")], icon="play_arrow", icon_size=24)
    s3 = f.node(604, 244, 156, 74, "teal", ["3. DMA", ("Fetch BO + Run", "small")], icon="loop", icon_size=24)
    s4 = f.node(604, 340, 156, 82, "blue", ["4. IRQ", ("Status = 0x1", "small")], icon="notifications_active", icon_size=24)

    f.wire([s1.bottom(), s2.top()], tone="wire")
    f.wire([s2.bottom(), s3.top()], tone="wire")
    f.wire([s3.bottom(), s4.top()], tone="wire")

    f.save([
        "Independent voltage islands let Linux runtime PM power-gate VDD_GPU when idle and ramp frequency up to 800 MHz within microseconds of a DRM submission.",
        "Both CPU cores and the Mali-G52 shader core traverse the same AXI4 interconnect to unified 1.10 V LPDDR4, eliminating PCIe copies.",
    ])


def draw_ch01_uma_vs_discrete():
    f = Fig(
        "ch01_uma_vs_discrete",
        "Figure 1-2. Discrete PCIe GPU memory copy path versus Unified Memory Architecture (UMA).",
        312,
    )

    # Left panel: Discrete PCIe
    f.rect(28, 10, 356, 288, "c-gray", r=14)
    f.heading(44, 38, "Discrete PCIe Workstation", icon="lan", tone="red")

    d_cpu = f.node(44, 56, 154, 62, "blue", ["Host CPU", ("x86-64 / ARM", "small")], icon="memory", icon_size=24)
    d_ram = f.node(214, 56, 154, 62, "gray", ["Host RAM", ("DDR5", "small")], icon="view_module", icon_size=24)
    f.wire([d_cpu.right(), d_ram.left()], tone="wire", tail=True)

    d_bus = f.cell(44, 146, 324, 34, "red", [("PCIe Bus (explicit Host <-> Device copy)", "small")], kind="mid", r=8)
    f.wire([(d_ram.cx, d_ram.b), (d_ram.cx, d_bus.y)], tone="red")

    d_gpu = f.node(44, 210, 154, 68, "purple", ["PCIe GPU", ("Compute SMs", "small")], icon="apps", icon_size=24)
    d_vram = f.node(214, 210, 154, 68, "amber", ["VRAM", ("GDDR6 / HBM", "small")], icon="save", icon_size=24)
    f.wire([(d_vram.cx, d_bus.b), (d_vram.cx, d_vram.y)], tone="red")
    f.wire([d_gpu.right(), d_vram.left()], tone="wire", tail=True)

    # Right panel: Unified Memory Architecture
    f.rect(416, 10, 356, 288, "c-gray", r=14)
    f.heading(432, 38, "Unified Memory (RK3566 / Metal)", icon="layers", tone="teal")

    u_cpu = f.node(432, 56, 156, 72, "blue", ["Host CPU", ("A55 / x86", "small")], icon="memory", icon_size=24)
    u_gpu = f.node(600, 56, 156, 72, "purple", ["On-Die GPU", ("Mali / Metal", "small")], icon="apps", icon_size=24)

    u_bus = f.node(432, 152, 324, 52, "teal", ["Shared Coherent Fabric", ("Zero-copy pointer sharing", "small")], icon="swap_horiz", icon_size=26)
    u_ram = f.node(432, 224, 324, 56, "green", ["Single Physical DRAM Pool", ("LPDDR4 / Metal Shared Storage", "small")], icon="view_module", icon_size=26)

    f.wire([u_cpu.bottom(), (u_cpu.cx, u_bus.y)], tone="teal")
    f.wire([u_gpu.bottom(), (u_gpu.cx, u_bus.y)], tone="teal")
    f.wire([u_bus.bottom(), u_ram.top()], tone="green")

    f.save([
        "Discrete GPUs require duplicating every array across PCIe before kernel execution and copying results back.",
        "On unified-memory systems (Orange Pi 3B RK3566 and macOS Metal), Ironwooda allocates shared buffers directly in physical DRAM.",
    ])


def draw_ch02_grid_hierarchy():
    f = Fig(
        "ch02_grid_hierarchy",
        "Figure 2-1. Parallel execution hierarchy from 2D launch Grid to hardware lockstep warps.",
        356,
    )

    # Stage 1: Grid
    f.rect(28, 10, 212, 222, "c-blue", r=14)
    f.heading(42, 36, "1. Launch Grid", icon="view_module", tone="blue")
    f.text(42, 56, "Grid::grid_2d(N, N, 8, 8)", "mono", tone="blue")
    f.cell(42, 70, 86, 46, "blue", [("Blk (0,0)", "monob"), ("8x8 tile", "small")], kind="card", r=8)
    f.cell(140, 70, 86, 46, "blue", [("Blk (1,0)", "monob"), ("8x8 tile", "small")], kind="card", r=8)
    f.cell(42, 128, 86, 46, "blue", [("Blk (0,1)", "monob"), ("8x8 tile", "small")], kind="card", r=8)
    f.cell(140, 128, 86, 46, "blue", [("Blk (k,m)", "monob"), ("parallel", "small")], kind="card", r=8)
    f.text(134, 212, "Any execution order", "small", anchor="middle")

    # Stage 2: Workgroup -> Warps
    f.rect(268, 10, 272, 222, "c-purple", r=14)
    f.heading(282, 36, "2. Workgroup (64 thr)", icon="apps", tone="purple")
    f.text(282, 58, "Warp 0 (lanes 0..7 lockstep)", "small", tone="purple")
    for lane in range(8):
        lx = 282 + lane * 31
        f.cell(lx, 68, 26, 28, "purple", [(str(lane), "monob")], kind="mid", r=5)
    f.cell(282, 108, 244, 34, "purple", [("Warp 1 through Warp 7 (8 warps)", "small")], kind="card", r=8)
    f.node(282, 154, 244, 62, "purple", ["Workgroup SRAM", ("barrier() · tile_a / tile_b", "small")], icon="layers", kind="card", icon_size=26)

    f.wire([(240, 120), (266, 120)], tone="wire")

    # Stage 3: Shader Core
    f.rect(568, 10, 204, 222, "c-teal", r=14)
    f.heading(582, 36, "3. Shader Core", icon="memory", tone="teal")
    f.node(582, 54, 176, 52, "teal", ["FMA / ADD", ("Dual-issue SIMD", "small")], icon="bolt", kind="card", icon_size=24)
    f.node(582, 114, 176, 52, "teal", ["Load / Store", ("64B burst reads", "small")], icon="swap_horiz", kind="card", icon_size=24)
    f.cell(582, 174, 176, 42, "teal", ["L1 / L2 Cache", ("Unified LPDDR4", "small")], kind="card", r=8)

    f.wire([(540, 120), (566, 120)], tone="wire")

    # Bottom cross-architecture warp table strip
    f.rect(28, 250, 744, 92, "c-gray", r=14)
    f.heading(44, 276, "Cross-Architecture Lockstep Warp Widths", icon="tune", tone="gray")
    f.cell(44, 290, 172, 40, "amber", ["Mali-G52 (Bifrost)", ("8 lanes / warp", "small")], kind="card", r=8)
    f.cell(224, 290, 172, 40, "purple", ["Immortalis (Valhall)", ("16 lanes / warp", "small")], kind="card", r=8)
    f.cell(404, 290, 172, 40, "teal", ["Metal 3 / CUDA", ("32 lanes / warp", "small")], kind="card", r=8)
    f.cell(584, 290, 172, 40, "blue", ["AMD RDNA Wave", ("32 or 64 lanes", "small")], kind="card", r=8)

    f.save([
        "A 64-thread (8x8) workgroup divides cleanly by 8, 16, 32, and 64, guaranteeing 100% lane occupancy across Mali, Metal, CUDA, and RDNA GPUs.",
        "Independent workgroups scale transparently from a 1-core embedded Mali-G52 to multi-core desktop and server accelerators.",
    ])


def draw_ch02_roofline():
    f = Fig(
        "ch02_roofline",
        "Figure 2-2. Roofline model showing why register tiling unlocks Mali-G52 compute throughput.",
        336,
    )
    f.rect(28, 12, 744, 312, "card", r=14, lift=True)

    ox, oy = 96, 278
    pw, ph = 640, 224

    ridge_x = ox + 290
    f.rect(ox, oy - ph, 290, ph, "c-amber", r=0, extra=' opacity="0.35"')
    f.rect(ridge_x, oy - ph, pw - 290, ph, "c-teal", r=0, extra=' opacity="0.30"')

    f.wire([(ox, oy), (ox, oy - ph - 8)], tone="wire", width=1.8)
    f.wire([(ox, oy), (ox + pw + 8, oy)], tone="wire", width=1.8)

    f.text(ox + pw / 2, oy + 32, "Operational Intensity (FLOPs per DRAM Byte)", "sub", anchor="middle")
    f.text(52, oy - ph / 2, "Throughput (GFLOP/s)", "sub", anchor="middle", rotate=-90)

    f.text(ox + 145, oy - ph + 22, "Memory-Bandwidth Bound", "noteb", anchor="middle", tone="amber")
    f.text(ridge_x + 18, oy - ph + 22, "ALU Compute Bound", "noteb", anchor="start", tone="teal")

    f.rule(ridge_x, oy - ph + 34, ridge_x, oy, tone="gray", width=1.2, dash="5 4")
    f.text(ridge_x, oy + 16, "Ridge", "small", anchor="middle", tone="gray")

    f.add(f'<polyline points="{ox},{oy - 12} {ridge_x + 48},{oy - 182} {ox + pw - 16},{oy - 182}" fill="none" class="w-teal" stroke-width="2.6" stroke-dasharray="7 4"/>')
    f.text(ox + pw - 18, oy - 190, "FP16 Peak Ceiling (2x rate)", "small", anchor="end", tone="teal")

    f.add(f'<polyline points="{ox},{oy - 12} {ridge_x},{oy - 138} {ox + pw - 16},{oy - 138}" fill="none" class="w-blue" stroke-width="2.8"/>')
    f.text(ox + pw - 18, oy - 145, "FP32 Peak Ceiling", "small", anchor="end", tone="blue")

    pts = [
        (ox + 62, oy - 24, "red", "1. Naive f32", "0.25 F/B · 1.05 GF/s", 14, -8),
        (ox + 178, oy - 62, "amber", "2. 8x8 Tiled f32", "2.0 F/B · 2.51 GF/s", 14, -8),
        (ox + 420, oy - 102, "purple", "3. 32x32 Reg f32", "8.0 F/B · 7.94 GF/s", 0, 24),
        (ox + 566, oy - 164, "teal", "4. 32x32 Reg f16x2", "16.0 F/B · 11.44 GF/s", 0, 48),
    ]
    for px, py, tone, lbl, meta, dx, dy in pts:
        f.add(f'<circle cx="{px}" cy="{py}" r="7" class="a-{tone}"/>')
        f.add(f'<circle cx="{px}" cy="{py}" r="3" class="paper"/>')
        anchor = "start" if dx > 0 else ("end" if dx < 0 else "middle")
        f.text(px + dx, py + dy, lbl, "monob", anchor=anchor, tone=tone)
        f.text(px + dx, py + dy + 15, meta, "small", anchor=anchor)

    for tx, tlbl in [(ox + 62, "0.25"), (ox + 178, "2.0"), (ox + 420, "8.0"), (ox + 566, "16.0")]:
        f.text(tx, oy + 16, tlbl, "mono", anchor="middle")

    f.save([
        "Moving from Naive (0.25 FLOP/Byte) to 32x32 Register-Tiled f16x2 (16.0 FLOP/Byte) raises operational intensity 64x and lifts Mali-G52 throughput from 1.05 to 11.44 GFLOP/s.",
        "The identical progression yields 591.44 GFLOP/s (126.79x vs 1-core CPU) on macOS Metal 3.",
    ])


def draw_ch03_submission_pipeline():
    f = Fig(
        "ch03_submission_pipeline",
        "Figure 3-1. Direct Linux Panfrost DRM submission pipeline from Rust EL0 to Mali silicon.",
        412,
    )

    f.rect(28, 10, 744, 106, "c-blue", r=14)
    f.heading(44, 36, "User Space (EL0): Rust Process (ironwooda::drm)", icon="terminal", tone="blue")
    u1 = f.node(44, 48, 162, 54, "blue", ["1. Alloc BO", ("CREATE+MMAP", "small")], kind="card", icon="save", icon_size=22)
    u2 = f.node(228, 48, 162, 54, "blue", ["2. Pack Job", ("Bifrost v7 hdr", "small")], kind="card", icon="edit_note", icon_size=22)
    u3 = f.node(412, 48, 162, 54, "blue", ["3. Submit", ("SUBMIT+WAIT", "small")], kind="card", icon="play_arrow", icon_size=22)
    u4 = f.node(596, 48, 160, 54, "blue", ["4. Verify", ("status == 0x1", "small")], kind="card", icon="rule", icon_size=22)
    f.wire([u1.right(), u2.left()], tone="blue")
    f.wire([u2.right(), u3.left()], tone="blue")
    f.wire([u3.right(), u4.left()], tone="blue")

    f.rect(28, 148, 744, 106, "c-amber", r=14)
    f.heading(44, 174, "Kernel Space (EL1): Linux 6.18 DRM (/dev/dri/renderD128, panfrost)", icon="shield", tone="amber")
    k1 = f.node(44, 186, 222, 54, "amber", ["GEM + Mali MMU", ("Pins pages · 64b gpu_va", "small")], kind="card", icon="layers", icon_size=22)
    k2 = f.node(288, 186, 222, 54, "amber", ["DRM Scheduler", ("Writes JS_HEAD_NEXT", "small")], kind="card", icon="schedule", icon_size=22)
    k3 = f.node(532, 186, 224, 54, "amber", ["DMA Fence + IRQ", ("Wakes WAIT_BO thread", "small")], kind="card", icon="notifications_active", icon_size=22)

    f.wire([(u1.cx, 116), (u1.cx, 146)], tone="wire")
    f.wire([(u3.cx, 116), (u3.cx, 146)], tone="wire")
    f.wire([(k3.cx, 148), (k3.cx, 118)], tone="green")

    f.rect(28, 286, 744, 114, "c-teal", r=14)
    f.heading(44, 312, "Silicon (RK3566): Mali-G52 2EE Job Manager & Dual-Mapped LPDDR4", icon="developer_board", tone="teal")
    h1 = f.node(44, 326, 226, 60, "green", ["Unified LPDDR4", ("CPU ptr <-> GPU VA", "small")], kind="card", icon="view_module", icon_size=24)
    h2 = f.node(292, 326, 218, 60, "purple", ["Job Manager", ("JS0/JS1/JS2 slots", "small")], kind="card", icon="settings_suggest", icon_size=24)
    h3 = f.node(532, 326, 224, 60, "teal", ["Shader Core", ("FMA + GIC IRQ", "small")], kind="card", icon="memory", icon_size=24)

    f.wire([(k2.cx, 254), (k2.cx, 284)], tone="amber")
    f.wire([h2.left(), h1.right()], tone="teal", dash=True)
    f.wire([h2.right(), h3.left()], tone="purple")
    f.wire([(h3.cx, 286), (h3.cx, 256)], tone="green")

    f.save([
        "Control crosses EL0 -> EL1 via six compact ioctl(2) contracts; bulk tensor and descriptor data never crosses a copy boundary.",
        "Linux panfrost enforces a 500 ms per-job hardware watchdog on each job slot, motivating row-striped dispatch for large single-core workloads.",
    ])


def draw_ch03_job_descriptor():
    f = Fig(
        "ch03_job_descriptor",
        "Figure 3-2. Bit-exact memory layout of Bifrost v7 MaliJobHeader (32 B) and MaliWriteValueJob (64 B).",
        286,
    )

    f.heading(28, 22, "MaliJobHeader (bytes 0x00 to 0x1F)", icon="table_rows", tone="purple")
    f.cell(28, 36, 180, 56, "red", ["0x00: exception_status", ("u32 (HW writes 0x1)", "small")], kind="mid", r=8)
    f.cell(216, 36, 180, 56, "amber", ["0x04: first_incomplete", ("u32 (fault task id)", "small")], kind="mid", r=8)
    f.cell(404, 36, 368, 56, "purple", ["0x08: fault_pointer", ("u64 (64-bit faulting GPU VA on MMU fault)", "small")], kind="mid", r=8)

    f.cell(28, 102, 236, 56, "blue", ["0x10: flags_and_index", ("b0:64b | b1..7:type | b16..31:idx", "small")], kind="mid", r=8)
    f.cell(272, 102, 180, 56, "gray", ["0x14: dependencies", ("u32 (prior job id)", "small")], kind="mid", r=8)
    f.cell(460, 102, 312, 56, "teal", ["0x18: next_job", ("u64 (next job GPU VA, 0=end)", "small")], kind="mid", r=8)

    f.heading(28, 186, "MaliWriteValueJob Payload (bytes 0x20 to 0x3F)", icon="edit_note", tone="teal")
    f.cell(28, 200, 260, 58, "green", ["0x20: address", ("u64 (destination BO gpu_va)", "small")], kind="mid", r=8)
    f.cell(296, 200, 168, 58, "amber", ["0x28: write_type", ("2=TS, 3=ZERO", "small")], kind="mid", r=8)
    f.cell(472, 200, 146, 58, "blue", ["0x30: immediate", ("u64 payload", "small")], kind="mid", r=8)
    f.hatch(626, 200, 146, 58, "gray", r=8)
    f.text(699, 234, "0x38: pad2 (8 B)", "mono", anchor="middle")

    f.save([
        "Marked #[repr(C)] in src/drm/descriptors.rs to guarantee exact byte offsets matching Mesa src/panfrost/genxml/v7.xml.",
        "Both descriptors are written with write_volatile and verified with read_volatile after WAIT_BO returns.",
    ])


def draw_ch04_architecture():
    f = Fig(
        "ch04_architecture",
        "Figure 4-1. Hardware-agnostic Ironwooda runtime: terse functional Rust over four backends.",
        396,
    )

    top = f.node(
        28, 10, 744, 72, "blue",
        [
            "Layer 1: Scientific Array & Matrix API (src/sci/)",
            ("(&weights + &bias).mul(2.0).relu()  |  left.matmul(&right)", "mono"),
        ],
        icon="code",
        icon_size=28,
    )

    f.rect(28, 108, 744, 108, "c-purple", r=14)
    f.heading(44, 134, "Layer 2: Modular Compute Runtime (src/)", icon="widgets", tone="purple")
    f.cell(44, 148, 170, 52, "purple", ["sci/ + runtime/", ("Array, Matrix, Gpu", "small")], kind="card", r=8)
    f.cell(224, 148, 170, 52, "purple", ["dsl/ + core/", ("Expr, KernelBody, Grid", "small")], kind="card", r=8)
    f.cell(404, 148, 170, 52, "purple", ["ops/", ("Reg32, f16x2, Pipe", "small")], kind="card", r=8)
    f.cell(584, 148, 172, 52, "purple", ["drm/ + error.rs", ("Panfrost, Faults", "small")], kind="card", r=8)

    f.wire([top.bottom(), (top.cx, 106)], tone="wire")

    b1 = f.node(28, 250, 174, 132, "amber", ["Linux DRM/GLES", ("GBM + EGL 3.1", "small"), ("Mali/Adreno/RPi", "small"), ("Intel/AMD/Mesa", "small")], icon="developer_board", layout="top", icon_size=28)
    b2 = f.node(218, 250, 174, 132, "teal", ["macOS Metal 3", ("Objective-C FFI", "small"), ("Apple Silicon", "small"), ("Intel Iris Plus", "small")], icon="laptop", layout="top", icon_size=28)
    b3 = f.node(408, 250, 174, 132, "green", ["Multi-Core CPU", ("thread::scope", "small"), ("par_map/par_zip", "small"), ("Every Platform", "small")], icon="apps", layout="top", icon_size=28)
    b4 = f.node(598, 250, 174, 132, "red", ["Panfrost DRM", ("Raw ioctl(2)", "small"), ("Mali MMU BOs", "small"), ("Bifrost v7 Jobs", "small")], icon="terminal", layout="top", icon_size=28)

    for b in (b1, b2, b3, b4):
        f.wire([(b.cx, 216), (b.cx, b.y - 2)], tone="wire")

    f.save([
        "All GPU APIs (libgbm/libEGL/libGLESv2 on Linux, Metal.framework/libobjc on macOS) are loaded dynamically with deterministic RAII Drop cleanup.",
        "Algebraic Expr and KernelBody sum types lower once into GLSL 3.10 ES on Linux, Metal Shading Language on macOS, and CPU eval.",
    ])


def draw_ch05_register_tiling():
    f = Fig(
        "ch05_register_tiling",
        "Figure 5-1. Register-tiled 32x32 workgroup GEMM: 1 vec4 load per thread, 256 FLOPs per barrier.",
        356,
    )

    f.rect(28, 12, 168, 232, "c-blue", r=14)
    f.heading(40, 38, "tile_a[32][2]", icon="table_rows", tone="blue")
    f.text(112, 58, "32 rows x 8 K (vec4)", "small", anchor="middle", tone="blue")
    f.cell(42, 72, 140, 36, "blue", [("rows 0..3 (vec4)", "mono")], kind="card", r=6)
    f.cell(42, 114, 140, 44, "amber", [("rows 4*ly..+3", "monob"), ("4 vec4 regs", "small")], kind="mid", r=6)
    f.cell(42, 164, 140, 36, "blue", [("rows 28..31", "mono")], kind="card", r=6)
    f.text(112, 226, "Broadcast across warp", "small", anchor="middle")

    f.rect(222, 12, 218, 112, "c-teal", r=14)
    f.heading(236, 38, "tile_b[8][8] (vec4)", icon="view_module", tone="teal")
    f.text(331, 58, "8 K-rows x 32 cols", "small", anchor="middle", tone="teal")
    f.cell(236, 72, 190, 38, "teal", [("b_k = tile_b[k][lx]", "mono")], kind="card", r=6)

    math_b = f.node(
        222, 142, 218, 102, "amber",
        ["Inner Loop (0..7)", ("acc0 += a0 * b_k", "mono"), ("acc1..3 += a * b_k", "mono")],
        icon="bolt",
        icon_size=24,
    )
    f.wire([(196, 136), (220, 178)], tone="amber")
    f.wire([(331, 124), (331, 140)], tone="teal")

    f.rect(468, 12, 304, 232, "c-purple", r=14)
    f.heading(484, 38, "Thread (lx, ly) Output Tile", icon="apps", tone="purple")
    f.text(620, 58, "4 vec4 accumulators (16 regs)", "small", anchor="middle", tone="purple")

    for r in range(4):
        y = 74 + r * 38
        f.text(486, y + 21, f"acc{r}", "monob", tone="purple")
        for c in range(4):
            x = 532 + c * 56
            f.cell(x, y, 50, 30, "purple", [(f"c{r}{c}", "mono")], kind="card", r=5)
    f.text(620, 232, "4 coalesced vec4 stores at end", "small", anchor="middle")
    f.wire([math_b.right(), (466, math_b.cy)], tone="purple")

    f.rect(28, 260, 744, 84, "c-gray", r=14)
    f.heading(44, 286, "Traffic Reduction per 1024x1024 GEMM", icon="tune", tone="gray")
    f.cell(44, 298, 170, 34, "red", [("Naive: 0.25 F/B", "monob")], kind="card", r=6)
    f.cell(224, 298, 170, 34, "amber", [("8x8 Tile: 2.0 F/B", "monob")], kind="card", r=6)
    f.cell(404, 298, 172, 34, "purple", [("Reg32 f32: 8.0 F/B", "monob")], kind="card", r=6)
    f.cell(586, 298, 170, 34, "teal", [("Reg32 f16: 16.0 F/B", "monob")], kind="card", r=6)

    f.save([
        "Each thread in an 8x8 workgroup loads 1 vec4 of A and 1 vec4 of B per K=8 tile, then executes 128 FMAs (256 FLOPs) purely from registers before the next barrier().",
        "Packed f16x2 (uvec2 / half4) halves DRAM bandwidth again while engaging dual-rate FP16 shader pipelines.",
    ])


def draw_ch04_lld_ast_codegen():
    f = Fig(
        "ch04_lld_ast_codegen",
        "Figure 4-2. Low-level design of the algebraic Expr and KernelBody lowering pipeline.",
        378,
    )

    caller = f.node(
        28, 12, 744, 64, "amber",
        [
            "Caller Expression Closure (Pure Rust, Zero Raw Shader Strings)",
            ("angles.sin() * 2.0 + 1.0   |   (&x + &y).relu().clamp(0.0, 15.0)", "mono"),
        ],
        icon="code",
        icon_size=26,
    )

    expr_box = f.node(
        28, 108, 356, 104, "teal",
        [
            "Expr Sum Type (src/dsl/expr.rs)",
            ("Var | Lit(f32) | Unary(UnaryOp, Box<Expr>)", "small"),
            ("Binary(BinOp, lhs, rhs) | Clamp | Select(Cond)", "small"),
            ("Operators +, -, *, / build immutable AST nodes", "small"),
        ],
        icon="call_split",
        icon_size=26,
    )
    body_box = f.node(
        416, 108, 356, 104, "purple",
        [
            "KernelBody Sum Type (src/dsl/spec.rs)",
            ("Map1D | Zip1D | Tabulate1D | Tabulate2D", "small"),
            ("Paired with BufferParam, UniformParam, Grid", "small"),
            ("Bounds check (i < n) generated once by compiler", "small"),
        ],
        icon="layers",
        icon_size=26,
    )

    f.wire([(expr_box.cx, caller.y + caller.h), (expr_box.cx, expr_box.y)], tone="amber")
    f.wire([(body_box.cx, caller.y + caller.h), (body_box.cx, body_box.y)], tone="amber")
    f.wire([(expr_box.x + expr_box.w, expr_box.cy), (body_box.x, body_box.cy)], tone="teal")

    glsl = f.node(
        28, 250, 232, 112, "amber",
        [
            "ShaderLang::GlslEs31",
            ("#version 310 es", "mono"),
            ("layout(std430) SSBOs", "small"),
            ("Linux Mali / Mesa GLES", "small"),
        ],
        icon="developer_board",
        icon_size=24,
    )
    msl = f.node(
        284, 250, 232, 112, "blue",
        [
            "ShaderLang::Metal3",
            ("kernel void iron_main", "mono"),
            ("device float* [[buffer]]", "small"),
            ("macOS Apple Metal 3", "small"),
        ],
        icon="laptop",
        icon_size=24,
    )
    cpu_eval = f.node(
        540, 250, 232, 112, "green",
        [
            "Expr::eval(&env)",
            ("Direct AST walk in Rust", "mono"),
            ("std::thread::scope", "small"),
            ("Multi-core CPU fallback", "small"),
        ],
        icon="dns",
        icon_size=24,
    )

    rail_y = 232
    f.wire([(expr_box.cx, expr_box.y + expr_box.h), (expr_box.cx, rail_y)], tone="teal", head=False)
    f.wire([(body_box.cx, body_box.y + body_box.h), (body_box.cx, rail_y)], tone="purple", head=False)
    f.rule(glsl.cx, rail_y, cpu_eval.cx, rail_y, tone="gray", width=1.8)

    for target, tone in ((glsl, "amber"), (msl, "blue"), (cpu_eval, "green")):
        f.wire([(target.cx, rail_y), (target.cx, target.y)], tone=tone)

    f.save([
        "Algebraic sum types (Expr, UnaryOp, BinOp, CmpOp, KernelBody, ShaderLang) make invalid shader states unrepresentable.",
        "Every backend emitter matches exhaustively so adding a new operator updates GLSL, Metal 3, and CPU evaluation together.",
    ])


def draw_ch04_lld_memory_lifecycle():
    f = Fig(
        "ch04_lld_memory_lifecycle",
        "Figure 4-3. Low-level design of ownership, Rc<GpuInner>, lazy kernel caching, and RAII Drop.",
        370,
    )

    tls = f.node(
        28, 12, 232, 92, "blue",
        [
            "Thread-Local Context",
            ("ACTIVE_GPU: OnceCell<Gpu>", "small"),
            ("Lazy init on first use", "small"),
        ],
        icon="settings_suggest",
        icon_size=24,
    )
    gpu_inner = f.node(
        296, 12, 476, 92, "purple",
        [
            "Rc<GpuInner>   (Shared Ownership, Zero Lifetimes)",
            ("backend: Backend (LinuxGles | MacosMetal | Cpu)", "small"),
            ("cache: RefCell<BuiltinKernelCache> (9 lazy RawKernel slots)", "small"),
        ],
        icon="memory",
        icon_size=26,
    )
    f.wire([(tls.x + tls.w, tls.cy), (gpu_inner.x, gpu_inner.cy)], tone="blue")

    buf_box = f.node(
        28, 140, 232, 96, "teal",
        [
            "Buf<T> / Array",
            ("device: Gpu (Rc clone)", "small"),
            ("raw: RawBuffer (SSBO/MTL)", "small"),
            ("Drop -> drop_raw_buffer()", "small"),
        ],
        icon="inventory_2",
        icon_size=24,
    )
    mat_box = f.node(
        284, 140, 232, 96, "amber",
        [
            "Mat<f32> / Matrix",
            ("buffer: Buf<f32>", "small"),
            ("shape: (m, n) row-major", "small"),
            ("Precision::F32 (4 B/elem)", "small"),
        ],
        icon="view_module",
        icon_size=24,
    )
    f16_box = f.node(
        540, 140, 232, 96, "green",
        [
            "MatrixF16 (.to_f16())",
            ("packed: Buf<u32> (f16x2)", "small"),
            ("Zero host repack in loops", "small"),
            ("Precision::F16 (2 B/elem)", "small"),
        ],
        icon="tune",
        icon_size=24,
    )

    rail_y = 122
    f.wire([(gpu_inner.cx, gpu_inner.y + gpu_inner.h), (gpu_inner.cx, rail_y)], tone="purple", head=False)
    f.rule(buf_box.cx, rail_y, f16_box.cx, rail_y, tone="gray", width=1.8)
    for box, tone in ((buf_box, "teal"), (mat_box, "amber"), (f16_box, "green")):
        f.wire([(box.cx, rail_y), (box.cx, box.y)], tone=tone)

    drop_bar = f.node(
        28, 272, 744, 82, "red",
        [
            "Deterministic Teardown Invariant (Safe Drop Order)",
            ("1. Every Buf<T> and Kernel holds an Rc clone of GpuInner, so the GPU context can never drop early.", "small"),
            ("2. Buf::drop releases its GL SSBO or Metal buffer; GpuInner::drop frees cached kernels then destroys EGL/Metal.", "small"),
        ],
        icon="shield",
        icon_size=28,
    )
    for box, tone in ((buf_box, "teal"), (mat_box, "amber"), (f16_box, "green")):
        f.wire([(box.cx, box.y + box.h), (box.cx, drop_bar.y)], tone=tone)

    f.save([
        "Cloning Rc<GpuInner> removes Rust lifetime parameters from Array, Matrix, MatrixF16, Buf<T>, and Kernel.",
        "Because every resource retains a strong reference to GpuInner, EGL/Metal context destruction always happens last.",
    ])


def draw_ch06_speedup_chart():
    f = Fig(
        "ch06_speedup_chart",
        "Figure 6-1. Measured 1024x1024 GEMM Throughput with Silicon ALU Width and Live Telemetry.",
        420,
    )

    f.rect(28, 8, 744, 196, "c-gray", r=14)
    f.heading(44, 34, "Orange Pi 3B: ARM Mali-G52 2EE (16 FP32 / 32 FP16 ALUs, 0.85->1.00 V, 54.4 C)", icon="developer_board", tone="amber")

    mali_rows = [
        ("CPU 1-core (ikj)", 1.07, "1.00x", "gray", "2016 ms"),
        ("CPU 4-core (all A55)", 3.93, "3.67x", "blue", "546 ms"),
        ("GPU 8x8 Shared-Tiled", 2.50, "2.34x", "amber", "860 ms"),
        ("GPU 32x32 Reg-Tiled f32", 8.42, "7.87x", "purple", "255 ms"),
        ("GPU 32x32 Reg-Tiled f16x2", 11.57, "10.81x", "teal", "186 ms"),
    ]
    max_mali = 11.57
    bar_x = 220
    max_w = 282.0
    for idx, (lbl, gf, sp, tone, ms) in enumerate(mali_rows):
        y = 48 + idx * 29
        w = max(14.0, (gf / max_mali) * max_w)
        f.text(bar_x - 10, y + 17, lbl, "small", anchor="end")
        f.rect(bar_x, y + 2, w, 22, f"m-{tone}", r=6)
        f.text(bar_x + w + 8, y + 17, f"{gf:.2f} GF/s ({sp}, {ms})", "monob", tone=tone)

    f.rect(28, 218, 744, 196, "c-gray", r=14)
    f.heading(44, 244, "MacBookPro16,2: Intel Iris Plus G7 (512 / 1024 ALUs, 26.12 W system PD load)", icon="laptop", tone="teal")

    metal_rows = [
        ("CPU 1-core (ikj)", 4.66, "1.00x", "gray", "460 ms"),
        ("CPU 8-core (all cores)", 10.73, "2.30x", "blue", "200 ms"),
        ("GPU 8x8 Shared-Tiled", 46.03, "9.87x", "amber", "46.7 ms"),
        ("GPU 32x32 Reg-Tiled f32", 176.37, "37.81x", "purple", "12.2 ms"),
        ("GPU 32x32 Reg-Tiled half4", 591.44, "126.79x", "teal", "3.6 ms"),
    ]
    max_metal = 591.44
    for idx, (lbl, gf, sp, tone, ms) in enumerate(metal_rows):
        y = 258 + idx * 29
        w = max(14.0, (gf / max_metal) * max_w)
        f.text(bar_x - 10, y + 17, lbl, "small", anchor="end")
        f.rect(bar_x, y + 2, w, 22, f"m-{tone}", r=6)
        f.text(bar_x + w + 8, y + 17, f"{gf:.2f} GF/s ({sp}, {ms})", "monob", tone=tone)

    f.save([
        "Hardware scale difference: Intel Iris Plus G7 integrates 32x as many ALUs (512 FP32 / 1024 FP16) as the single-core Mali-G52 2EE (16 / 32).",
        "All measurements include full hardware synchronization and pass element-by-element verification (max_err = 0.00e0) against CPU.",
    ])


def main():
    draw_ch01_power_and_soc()
    draw_ch01_uma_vs_discrete()
    draw_ch02_grid_hierarchy()
    draw_ch02_roofline()
    draw_ch03_submission_pipeline()
    draw_ch03_job_descriptor()
    draw_ch04_architecture()
    draw_ch04_lld_ast_codegen()
    draw_ch04_lld_memory_lifecycle()
    draw_ch05_register_tiling()
    draw_ch06_speedup_chart()

    assets = ROOT.parent / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src" / "figures" / "ch06_speedup_chart.svg", assets / "benchmark-speedup.svg")
    print("Generated all 11 light + dark Material Design figures and README speedup chart.")


if __name__ == "__main__":
    main()
