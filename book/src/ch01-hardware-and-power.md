# 1. Silicon Architecture, Power Delivery, and Unified Memory

<img class="plate" src="art/ch01-plate.svg" alt="Chapter 01: Silicon and Power, RK3566 power islands, DVFS voltage rails, and unified LPDDR4 memory">

The operational limits of a GPU compute runtime are fixed by physical silicon constraints before the first line of kernel code executes. Clock stability, memory coherence, dispatch latency, and thermal headroom are governed directly by the board power delivery network, the clock distribution tree, and the physical topology connecting the host processor to main memory.

This chapter derives those hardware foundations from first principles, comparing discrete PCIe workstations against unified-memory systems on a chip (Orange Pi 3B RK3566 and macOS Metal platforms), then tracing the complete electrical lifecycle of a GPU compute submission from USB-C input voltage down to the Generic Interrupt Controller completion signal.

## 1.1 Discrete PCIe Graphics versus Unified Memory Architecture

Compute platforms attach graphics processors to system memory through two distinct physical topologies (Figure 1-2). Selecting the correct buffer ownership model and kernel dispatch strategy depends on recognizing which topology hosts the workload.

In a **discrete PCIe workstation**, the CPU connects to host DDR4 or DDR5 memory while the graphics card maintains an isolated pool of high-bandwidth GDDR6 or HBM memory (`VRAM`) across a Peripheral Component Interconnect Express (`PCIe`) link. Although discrete VRAM achieves hundreds to thousands of gigabytes per second of internal bandwidth, every input array must first be serialized over PCIe (`16` to `64 GB/s` across x16 Gen4/Gen5 lanes), processed on the GPU, and copied back to host RAM. For small or medium workloads, PCIe transfer latency dominates total wall-clock time unless transfers are overlapped asynchronously with execution.

In a **Unified Memory Architecture (`UMA`)**, the CPU cores, GPU shader cores, and memory controller reside on a single silicon die (or package) and share one physical DRAM pool. On the Orange Pi 3B, the Rockchip RK3566 System-on-Chip (`SoC`) connects four ARM Cortex-A55 cores and one ARM Mali-G52 2EE shader core over a shared `500 MHz` Advanced eXtensible Interface (`AXI4`) interconnect to `7.5 GiB` of `1.10 V` LPDDR4 memory. Similarly, on macOS hosts with integrated Intel Iris Plus or Apple Silicon GPUs, buffers created with `MTLResourceStorageModeShared` expose identical physical RAM pages to both the CPU and the Metal compute pipelines.

<figure>
<img src="figures/ch01_uma_vs_discrete.svg" alt="Discrete PCIe GPU memory copy path versus Unified Memory Architecture on RK3566 and Metal"/>
</figure>

**Table 1-1. Architectural comparison across discrete PCIe GPUs and unified-memory SoC targets.**

| Architectural Property | Discrete PCIe GPU (CUDA) | Orange Pi 3B (RK3566 / Mali-G52) | MacBook Pro (Intel Iris Plus / Metal 3) |
| :--- | :--- | :--- | :--- |
| Memory Topology | Split Host RAM + Private VRAM | Unified LPDDR4 (`7.5 GiB`) | Unified System DRAM |
| Interconnect | External PCIe x16 link | On-die `500 MHz` AXI4 fabric | On-package coherent ring interconnect |
| Host-to-Device Copy | Explicit DMA across PCIe required | Zero-copy via dual MMU mapping | Zero-copy (`MTLResourceStorageModeShared`) |
| Typical Power Envelope | `150 W` to `700 W` | `5 W` to `15 W` (`5.00 V` USB-C) | `15 W` to `45 W` mobile package |
| Primary Compute Bottleneck | PCIe latency + VRAM bandwidth | Single shader core + LPDDR4 bandwidth | Shared memory bandwidth + ALU utilization |

## 1.2 The Rockchip RK3566 SoC and Power Delivery Network

The Rockchip RK3566 is fabricated on a `22 nm` Fully Depleted Silicon-on-Insulator (`FD-SOI`) process. External power enters the Orange Pi 3B board through the USB Type-C receptacle at a nominal `5.00 V` DC (`3.0 A` rating, `15 W` maximum envelope). Modern `22 nm` core transistors cannot withstand `5.00 V`; applying voltages above `1.20 V` across thin gate oxides causes immediate dielectric breakdown.

To convert `5.00 V` into isolated low-voltage rails, the board routes primary power into a Rockchip `RK809` Power Management Integrated Circuit (`PMIC`) containing five synchronous buck converters and nine Low-Dropout (`LDO`) regulators, supplemented by a dedicated high-current external buck regulator for the CPU cluster (Figure 1-1). The Linux kernel programs regulator output voltages over the `I2C0` control bus whenever a subsystem changes operating frequency.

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

### Dynamic Switching Power and DVFS Physics

Digital CMOS circuits dissipate dynamic switching power proportionally to switched capacitance \\(C\\), operating clock frequency \\(f\\), and the square of the supply voltage \\(V\\):

$$P_{\text{dynamic}} = \alpha \cdot C \cdot V^2 \cdot f$$

where \\(\alpha\\) denotes the average transistor switching activity factor per clock cycle. Because power scales quadratically with voltage, dropping `VDD_GPU` from `1.00 V` to `0.80 V` while simultaneously scaling the clock from `800 MHz` to `200 MHz` reduces active switching power by a factor of:

$$\frac{1.00^2 \times 800}{0.80^2 \times 200} = \frac{800}{128} = 6.25\times$$

On the verified Orange Pi 3B testbed, `/sys/class/devfreq/fde60000.gpu/available_frequencies` exposes six hardware operating points: `200`, `300`, `400`, `600`, `700`, and `800 MHz` managed by the Linux `simple_ondemand` governor. During idle intervals the GPU rests at `200 MHz` and is power-gated by runtime PM; under sustained matrix multiplication load, the governor ramps the core straight to `800 MHz`.

<div class="callout keyidea">
<span class="label">Key idea</span>

Hardware benchmarking on mobile and embedded GPUs requires an explicit warmup dispatch prior to timing. Measuring the first cold submission conflates `simple_ondemand` DVFS ramp-up, PMIC regulator settling, and shader cache compilation with steady-state silicon throughput.

</div>

## 1.3 Electrical Lifecycle of a GPU Compute Submission

When a Rust process submits a compute job to `/dev/dri/renderD128`, four deterministic hardware phases occur across the board:

1. **Idle Power-Gated State:** With an empty submission queue, Linux runtime power management gates the Mali-G52 core clock and disconnects the shader-core power switch inside the RK3566 Power Management Unit (`PMU`). Both dynamic switching power and static subthreshold leakage drop near zero.
2. **PMU Wake and DVFS Ramp:** Receiving `DRM_IOCTL_PANFROST_SUBMIT` causes the `panfrost` driver to assert power-domain enable bits in the RK3566 PMU, wait for the power-good handshake, ungate the core and AXI clocks, and issue an `I2C0` command to the RK809 PMIC raising `VDD_GPU` to match the requested frequency operating point (up to `800 MHz`).
3. **MMIO Doorbell and AXI4 Burst Fetch:** The kernel writes the 64-bit GPU virtual address of the job chain into the Mali Job Manager register pair `JS_HEAD_NEXT_LO` and `JS_HEAD_NEXT_HI` (mapped at physical MMIO base `0xfde60000`). The Job Manager immediately initiates `AXI4` DMA read bursts over the `500 MHz` interconnect to pull the descriptor and input tensor cache lines from `1.10 V` LPDDR4.
4. **Completion Writeback and GIC Interrupt:** Upon retiring the final workgroup, the GPU writes `0x1` (`DONE`) into the job header's `exception_status` field in LPDDR4 and asserts a wired Shared Peripheral Interrupt (`SPI`) into the ARM Generic Interrupt Controller (`GIC`). The `panfrost` interrupt handler signals the DMA completion fence, waking the blocked host thread inside `WAIT_BO`. After an idle grace period (typically `50 ms`), runtime PM returns the GPU to the power-gated state.

## 1.4 Expansion Header Voltages and Hardware Debugging Safety

Embedded systems debugging frequently combines SSH access with a physical serial console (`UART`) or logic analyzer attached to the board header to capture kernel panics and `panfrost` MMU fault traces before network interfaces recover. Every signal pin on the Orange Pi 3B expansion header operates at `3.30 V` CMOS logic and is *not* `5.0 V` tolerant.

**Table 1-3. Electrical pin specification for the Orange Pi 3B 40-pin header and debug UART.**

| Pin Group | Physical Pin Numbers | Electrical Level | Operating Limits and Role |
| :--- | :--- | :--- | :--- |
| `5V` Supply | Pins `2`, `4` | `5.00 V` DC | Direct connection to `VCC_5V0_SYS`; powers cooling fans or external regulators |
| `3.3V` Supply | Pins `1`, `17` | `3.30 V` DC | Regulated board rail; keep combined external load below `300 mA` |
| Common Ground (`GND`) | Pins `6`, `9`, `14`, `20`, `25`, `30`, `34`, `39` | `0.00 V` reference | Electrical return path; connect ground first before attaching signal probes |
| Digital GPIO / `SPI` / `I2C` | Remaining header pins | `0.0 V` Low / `3.3 V` High | Logic High `>= 2.0 V`, Logic Low `<= 0.8 V`, maximum `8 mA` per pin |
| Debug `UART` (3-pin) | Dedicated `TX`, `RX`, `GND` | `3.30 V` TTL | `1500000` baud (`8N1`) kernel console for early boot and GPU fault inspection |

<div class="callout caution">
<span class="label">Hardware safety</span>

Never attach a `5.0 V` TTL USB-to-serial adapter or a `5.0 V` logic output directly to any RK3566 GPIO or UART pin. Voltages exceeding `3.6 V` forward-bias the internal electrostatic discharge clamping diodes into `VCC_3V3_S0` and permanently destroy the SoC I/O pad ring.

</div>

<div class="callout summary">
<span class="label">Chapter summary</span>

Unified memory architectures eliminate explicit PCIe host-to-device copies by sharing one physical DRAM pool across CPU and GPU cores. On the Orange Pi 3B, the RK809 PMIC supplies isolated DVFS voltage islands (`VDD_GPU` from `0.80 V` to `1.00 V` across `200` to `800 MHz`), allowing Linux runtime PM to power-gate idle silicon and wake the Mali-G52 shader core on demand upon each DRM submission.

</div>
