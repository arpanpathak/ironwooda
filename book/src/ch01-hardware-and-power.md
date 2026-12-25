# 1. Silicon Architecture, Power Delivery, and Unified Memory

<img class="plate" src="art/ch01-plate.svg" alt="Section 01: Silicon and Power, RK3566 power islands, DVFS voltage rails, and unified LPDDR4 memory">

A GPU kernel written in Rust looks purely mathematical, yet two physical facts on the circuit board decide how fast it runs and whether benchmarks can be trusted: how main memory is wired to the CPU and GPU, and how electrical power is delivered and scaled across the chip. This chapter builds the physical picture of both before any kernel code is written.

## 1.1 Discrete PCIe Graphics and Unified Memory Architecture

Before a graphics processor can multiply two matrices, the input numbers have to sit somewhere the GPU can read them, and the results have to end up somewhere the CPU can inspect them. Hardware designers solve this wiring problem in two fundamentally different ways (Figure 1-2).

### Discrete PCIe Graphics Cards

In a desktop workstation or server with a plug-in graphics card, the CPU and GPU live on separate boards and attach to separate pools of memory. The CPU connects to host RAM (DDR4 or DDR5), while the GPU sits inches away from its own private, ultra-wide Video RAM (`VRAM`, typically GDDR6 or HBM).

To move data between the two worlds, bytes have to cross the Peripheral Component Interconnect Express (`PCIe`) cable connecting the motherboard to the card. Even though VRAM inside the card can deliver over `1,000 GB/s`, a 16-lane PCIe Gen4 bus sustains roughly `25` to `32 GB/s` and adds microsecond-scale latency to each transfer. Consequently, every discrete-GPU computation pays a three-part trip: copy inputs across PCIe into VRAM, run the kernel against VRAM, and copy outputs back across PCIe to host RAM. If the computation itself is small, moving bytes over the cable takes longer than the arithmetic unless transfers overlap asynchronously with execution.

### Unified Memory Architecture (`UMA`)

Laptops, phones, tablets, and single-board computers take a simpler physical layout. Instead of two boards joined by a cable, the CPU cores, the GPU shader cores, and the memory controller are fabricated inside one System-on-Chip (`SoC`) package wired to one shared pool of physical DRAM.

Because both the CPU and the GPU connect to the same physical RAM chips, no host-to-device copy over an external bus is required: the CPU writes numbers into memory pages, and the GPU reads those same physical frames directly. The tradeoff is raw bandwidth. Shared mobile or laptop memory (such as `LPDDR4` on an ARM board or shared DDR on a laptop) is much narrower than discrete GDDR6. That physical constraint makes caching and register reuse (Chapter 5) the dominant factor on unified-memory machines.

On our two reference testbeds, this architecture appears as follows:

- On the **Orange Pi 3B**, the Rockchip RK3566 SoC links four ARM Cortex-A55 CPU cores and one ARM Mali-G52 2EE shader core over an on-die `500 MHz` Advanced eXtensible Interface (`AXI4`) bus to `7.5 GiB` of `1.10 V` LPDDR4 memory.
- On the **MacBookPro16,2**, Metal buffers allocated with `MTLResourceStorageModeShared` expose identical physical pages of the `16 GiB` system DRAM to both the Intel CPU and the Intel Iris Plus GPU.

<figure>
<img src="figures/ch01_uma_vs_discrete.svg" alt="Discrete PCIe GPU memory copy path versus Unified Memory Architecture on RK3566 and Metal"/>
</figure>

**Table 1-1. Architectural comparison across discrete PCIe GPUs and unified-memory SoC targets.**

| Architectural Property | Discrete PCIe GPU (CUDA) | Orange Pi 3B (RK3566 / Mali-G52) | MacBookPro16,2 (Intel Iris Plus / Metal 3) |
| :--- | :--- | :--- | :--- |
| Memory Topology | Split Host RAM + Private VRAM | Unified LPDDR4 (`7.5 GiB`) | Unified System DRAM (`16 GiB`) |
| Interconnect | External PCIe x16 link | On-die `500 MHz` AXI4 fabric | On-package coherent ring interconnect |
| Host-to-Device Transfer | Explicit DMA copy across PCIe required | Shared physical pages via dual MMU mapping | Shared physical pages (`MTLResourceStorageModeShared`) |
| Typical Power Envelope | `150 W` to `700 W` | `5 W` to `15 W` (`5.00 V` USB-C) | `15 W` to `45 W` mobile package |
| Primary Compute Bottleneck | PCIe latency + VRAM bandwidth | Single shader core + LPDDR4 bandwidth | Shared memory bandwidth + ALU utilization |

## 1.2 Power Delivery and Dynamic Voltage Scaling

An embedded computer such as the Orange Pi 3B receives `5.00 V` DC from a USB Type-C charger (`3.0 A` maximum, `15 W` envelope), yet the transistors inside its `22 nm` processor cannot survive `5.00 V`. At `22 nm`, the insulating oxide layer beneath each transistor gate is only dozens of atoms thick; applying more than `1.20 V` permanently punctures that insulator. At the same time, different chips on the board expect different supply voltages: core logic runs near `0.80` to `1.05 V`, LPDDR4 memory runs at `1.10 V`, flash storage and clock circuits run at `1.80 V`, and external header pins run at `3.30 V`.

### Switching Buck Converters and Linear Regulators

There are two standard ways to step a DC voltage down, and boards use both for different jobs:

- **Linear regulators (`LDO`, Low-Dropout):** Place a controlled resistance in series with the load and shed the extra voltage as heat equal to \\((V_{\text{in}} - V_{\text{out}}) \cdot I\\). At small currents, an LDO is simple and electrically quiet, which makes it ideal for analog clock generators (`PLLs`) and low-current `1.80 V` signaling. At high current, however, the waste is prohibitive: stepping `5.00 V` down to `1.00 V` at `2 A` through an LDO would turn `8 W` into waste heat just to deliver `2 W` to the processor.
- **Switching buck converters:** Rapidly switch the `5.00 V` input on and off into an external inductor and capacitor, smoothing the pulses down to `0.80` to `1.10 V` at above `85%` efficiency. High-current domains (CPU, GPU, interconnect logic, and DRAM) therefore require switching buck converters.

On the Orange Pi 3B, a single Power Management Integrated Circuit (`PMIC`, the Rockchip `RK809`) integrates five switching buck converters and nine LDOs alongside a dedicated external buck converter for the CPU cluster (Figure 1-1). Because the CPU and GPU sit on separate regulator outputs, the Linux kernel can raise or lower each processor's voltage independently over a two-wire `I2C0` control bus.

### Dynamic CMOS Switching Power and DVFS Physics

Inside Complementary Metal-Oxide-Semiconductor (`CMOS`) logic, every wire and transistor gate acts like a tiny capacitor \\(C\\). Pulling a node from `0` up to supply voltage \\(V\\) draws charge \\(Q = C V\\) (total energy \\(C V^2\\)) from the power rail: half (\\(\tfrac{1}{2} C V^2\\)) sits stored on the node and half turns into heat in the pull-up transistor. Discharging the node back to `0` dissipates the remaining \\(\tfrac{1}{2} C V^2\\) in the pull-down transistor. One complete `0 -> 1 -> 0` cycle therefore converts \\(C V^2\\) joules into heat. Multiplying by clock frequency \\(f\\) and the average fraction of switching gates per cycle (\\(\alpha\\)) gives the dynamic CMOS power law:

$$P_{\text{dynamic}} = \alpha \cdot C \cdot V^2 \cdot f$$

Because transistors switch faster at higher voltage, reducing a processor's clock speed allows the operating system to reduce its supply voltage at the same time, a technique called **Dynamic Voltage and Frequency Scaling (`DVFS`)**. Since voltage appears squared, modest voltage steps yield large power savings.

On the Orange Pi 3B, `/sys/class/devfreq/fde60000.gpu/available_frequencies` exposes six GPU operating points (`200`, `300`, `400`, `600`, `700`, and `800 MHz`) controlled by the Linux `simple_ondemand` governor. Dropping `VDD_GPU` from `1.00 V` at `800 MHz` down to `0.80 V` at `200 MHz` reduces active dynamic power by more than sixfold:

$$\frac{P_{\text{full}}}{P_{\text{idle}}} = \frac{1.00^2 \times 800}{0.80^2 \times 200} = \frac{800}{128} = 6.25\times$$

When the GPU queue is empty, Linux runtime power management goes one step further: it stops the clock and opens an internal power switch inside the on-die Power Management Unit (`PMU`), cutting both dynamic switching and static leakage near zero.

<figure>
<img src="figures/ch01_power_and_soc.svg" alt="Orange Pi 3B power tree from 5V USB-C through RK809 PMIC to RK3566 SoC voltage domains and GPU wake flow"/>
</figure>

**Table 1-2. Orange Pi 3B internal voltage rails and electrical operating envelopes.**

| Rail Identifier | Regulator Source | Voltage Range | Electrical Subsystem Role |
| :--- | :--- | :--- | :--- |
| `VCC_5V0_SYS` | USB-C VBUS input | `5.00 V` (`+/- 5%`) | Primary board rail feeding PMIC bucks, USB host ports, and 5 V header pins |
| `VDD_CPU` | Dedicated buck (`I2C` DVFS) | `0.80 V` to `1.05 V` | Supplies four Cortex-A55 cores scaling from `408 MHz` to `1.8 GHz` |
| `VDD_GPU` | RK809 `BUCK2` (`I2C` DVFS) | `0.80 V` to `1.00 V` | Supplies Mali-G52 2EE shader core and L2 cache (`200 MHz` to `800 MHz`) |
| `VDD_LOGIC` | RK809 `BUCK1` | `0.90 V` nominal | Supplies AXI4 coherent bus, Mali MMU, DMA engines, and bus bridges |
| `VCC_DDR` | RK809 `BUCK3` | `1.10 V` nominal | Supplies LPDDR4 DRAM arrays and SoC memory PHY (`VDD2`) |
| `VCC_3V3_S0` | RK809 `BUCK4` | `3.30 V` nominal | Supplies peripheral I/O banks, Ethernet PHY, and 40-pin GPIO domain |
| `VCC_1V8_S0` | RK809 `LDO` | `1.80 V` nominal | Supplies eMMC/SPI signaling, LPDDR4 `VDD1`, and internal analog PLLs |

<div class="callout keyidea">
<span class="label">Measurement requirement</span>

An unmeasured warmup dispatch shall precede timed runs on mobile and embedded GPUs. Timing the first cold submission conflates `simple_ondemand` DVFS ramp-up, PMIC regulator settling, and shader cache compilation with steady-state silicon throughput.

</div>

## 1.3 Electrical Lifecycle of a GPU Compute Submission

To connect this electrical model to real code, consider adding two four-element vectors in `ironwooda`:

```rust
use ironwooda::{array, device_info};

fn main() {
    let info = device_info();
    println!("Active device: {} ({})", info.name, info.backend.label());

    let a = array![1.0, 2.0, 3.0, 4.0];
    let b = array![10.0, 20.0, 30.0, 40.0];
    let sum = &a + &b;

    println!("a + b = {sum}");
}
```

Between evaluating `&a + &b` and printing `sum` on the Orange Pi 3B, four physical steps occur in order:

1. **Waking the GPU power island:** At rest, the Mali-G52 core is power-gated. When our process submits a compute job through `/dev/dri/renderD128`, the Linux `panfrost` driver switches power back on inside the RK3566 PMU, waits for power-good confirmation, ungates the clocks, and signals the RK809 PMIC over `I2C0` to step `VDD_GPU` up toward `1.00 V` (`800 MHz`).
2. **Notifying the hardware scheduler:** The CPU passes work to the GPU by writing the 64-bit GPU virtual address of a command descriptor into Memory-Mapped I/O (`MMIO`) control registers on the Mali Job Manager (`JS_HEAD_NEXT_LO` and `JS_HEAD_NEXT_HI` at physical base `0xfde60000`).
3. **Direct Memory Access (`DMA`) and execution:** The Job Manager fetches the descriptor and the input floats of `a` and `b` in bursts over the `500 MHz` AXI4 fabric from `1.10 V` LPDDR4 without CPU copy loops, executes the addition shader, and writes the sums back to LPDDR4.
4. **Completion interrupt and sleep:** After the final workgroup finishes, the GPU writes `0x1` (`DONE`) into `exception_status` in memory and raises a hardware interrupt through the ARM Generic Interrupt Controller (`GIC`). The `panfrost` interrupt handler wakes the waiting Rust thread. After roughly `50 ms` of inactivity, runtime power management puts the GPU back to sleep.

## 1.4 External I/O Voltage Domains and Bench Safety

Just as the SoC isolates its `0.90 V` logic core from `5.00 V` USB power, its external General-Purpose I/O (`GPIO`) and serial console (`UART`) pins run strictly at `3.30 V`. Internal electrostatic discharge clamping diodes tie every digital pin to the `3.30 V` rail (`VCC_3V3_S0`). Connecting a `5.0 V` USB-to-serial adapter during kernel or GPU driver debugging pushes voltage above `3.6 V`, forward-biasing those protection diodes into `VCC_3V3_S0` and risking permanent damage to the SoC I/O pad ring.

Table 1-3 records the electrical limits of the Orange Pi 3B expansion header for reference during hardware bring-up.

**Table 1-3. Electrical pin specification for the Orange Pi 3B 40-pin header and debug UART.**

| Pin Group | Physical Pin Numbers | Electrical Level | Operating Limits and Role |
| :--- | :--- | :--- | :--- |
| `5V` Supply | Pins `2`, `4` | `5.00 V` DC | Direct connection to `VCC_5V0_SYS`; supplies cooling fans or external regulators |
| `3.3V` Supply | Pins `1`, `17` | `3.30 V` DC | Regulated board rail; combined external load shall not exceed `300 mA` |
| Common Ground (`GND`) | Pins `6`, `9`, `14`, `20`, `25`, `30`, `34`, `39` | `0.00 V` reference | Electrical return path; connect ground before attaching signal probes |
| Digital GPIO / `SPI` / `I2C` | Remaining header pins | `0.0 V` Low / `3.3 V` High | Logic High `>= 2.0 V`, Logic Low `<= 0.8 V`; current shall not exceed `8 mA` per pin |
| Debug `UART` (3-pin) | Dedicated `TX`, `RX`, `GND` | `3.30 V` TTL | `1500000` baud (`8N1`) kernel console for early boot and GPU fault diagnostics |

<div class="callout caution">
<span class="label">Hardware safety</span>

A `5.0 V` TTL USB-to-serial adapter or `5.0 V` logic signal shall not be connected to any RK3566 GPIO or UART pin. Verify that any debug UART adapter is set to `3.30 V` before connecting signal wires.

</div>

<div class="callout summary">
<span class="label">Summary</span>

Unified memory architectures eliminate PCIe host-to-device copies by sharing one physical DRAM pool across CPU and GPU cores. On the Orange Pi 3B, switching buck converters and LDOs inside the RK809 PMIC supply isolated DVFS voltage islands (`VDD_GPU` from `0.80 V` to `1.00 V` across `200` to `800 MHz`), allowing Linux runtime power management to power-gate idle silicon and wake the Mali-G52 shader core on demand upon each DRM submission.

</div>
