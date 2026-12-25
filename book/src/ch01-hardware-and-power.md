# 1. Silicon Architecture, Power Delivery, and Unified Memory

<img class="plate" src="art/ch01-plate.svg" alt="Section 01: Silicon and Power, RK3566 power islands, DVFS voltage rails, and unified LPDDR4 memory">

When a programmer calls `a.matmul(&b)` in Rust, the request appears purely mathematical: multiply two grids of floating-point numbers and return the product. Underneath that single method call, however, sits a physical machine bounded by electricity, heat, wire delay, and memory topology. A kernel that ignores how data moves across silicon wires, or how a board wakes an idle graphics core from sleep, can easily run ten times slower than expected or produce misleading benchmark numbers.

Before writing a single compute shader, we need a clear physical picture of two foundational questions: where the bytes live in memory, and how electrical power reaches the transistors that compute on them.

## 1.1 Where the Bytes Live: Discrete Cards versus Unified Memory

A computer program stores matrices, images, and audio buffers as contiguous arrays of bytes in main memory (Dynamic Random-Access Memory, or `DRAM`). How the graphics processor reaches those bytes divides modern machines into two distinct hardware families, illustrated in Figure 1-2.

### Discrete PCIe Workstations

In a desktop workstation or server with a plug-in graphics card, the host processor (CPU) and the graphics processor (GPU) live on separate circuit boards with separate memory pools. The CPU attaches to system RAM (DDR4 or DDR5), while the graphics card carries its own private, ultra-fast Video RAM (`VRAM`, typically GDDR6 or HBM) soldered inches from the GPU die.

The two worlds communicate over the Peripheral Component Interconnect Express (`PCIe`) bus. Even a fast 16-lane PCIe Gen4 link transfers roughly `25` to `32 GB/s` in practice, whereas the card's internal VRAM may exceed `1,000 GB/s`. Consequently, every calculation on a discrete card follows a three-step round-trip:

1. Copy input arrays across PCIe from host RAM into private VRAM.
2. Execute the GPU compute kernel against VRAM.
3. Copy the output array back across PCIe into host RAM so the CPU can read it.

If a matrix is small, the time spent moving bytes across the PCIe cable exceeds the time spent doing arithmetic. Overlapping transfers with computation using asynchronous queues becomes mandatory on discrete cards.

### Unified Memory Architectures (`UMA`)

Laptops, phones, tablets, and single-board computers like the Orange Pi 3B take a different route. Instead of two chips on two boards, the CPU cores, the GPU shader cores, and the memory controller sit together on one piece of silicon called a System-on-Chip (`SoC`), connected to one shared pool of physical DRAM.

On the Orange Pi 3B, the Rockchip RK3566 SoC links four ARM Cortex-A55 CPU cores and one ARM Mali-G52 2EE GPU core to `7.5 GiB` of `LPDDR4` memory through an on-chip highway called the Advanced eXtensible Interface (`AXI4`, running at `500 MHz`). On a MacBook with Intel Iris Plus or Apple Silicon graphics, Metal buffers allocated with `MTLResourceStorageModeShared` similarly expose the exact same physical RAM pages to both the CPU and the GPU.

In a unified memory machine, there is no PCIe cable to cross. The CPU can write floating-point numbers into a shared buffer, notify the GPU, and let the GPU read those exact physical memory pages directly. The tradeoff is bandwidth: unified LPDDR4 or laptop DDR memory is far narrower than discrete GDDR6, which makes caching and register reuse (the subject of Chapter 5) even more important on edge and laptop hardware.

<figure>
<img src="figures/ch01_uma_vs_discrete.svg" alt="Discrete PCIe GPU memory copy path versus Unified Memory Architecture on RK3566 and Metal"/>
</figure>

**Table 1-1. Physical memory and power comparison across discrete and unified-memory targets.**

| Architectural Property | Discrete PCIe GPU (CUDA) | Orange Pi 3B (RK3566 / Mali-G52) | MacBookPro16,2 (Intel Iris Plus / Metal 3) |
| :--- | :--- | :--- | :--- |
| Memory Topology | Split Host RAM + Private VRAM | Unified LPDDR4 (`7.5 GiB`) | Unified System DRAM (`16 GiB`) |
| Interconnect | External PCIe x16 link | On-die `500 MHz` AXI4 fabric | On-package coherent ring interconnect |
| Host-to-Device Transfer | Explicit DMA copy across PCIe | Shared physical pages via dual MMU mapping | Shared physical pages (`MTLResourceStorageModeShared`) |
| Typical Power Envelope | `150 W` to `700 W` | `5 W` to `15 W` (`5.00 V` USB-C) | `15 W` to `45 W` mobile package |
| Primary Compute Bottleneck | PCIe latency + VRAM bandwidth | Single shader core + LPDDR4 bandwidth | Shared memory bandwidth + ALU utilization |

## 1.2 Power Delivery: Why Voltage Governs Speed and Heat

Students coming from pure software often wonder why an embedded board needs a complex network of power regulators when a single `5.00 V` USB-C cable plugs into the side of the board. The answer lies in transistor physics.

Modern logic gates are built from Complementary Metal-Oxide-Semiconductor (`CMOS`) transistors: microscopic switches fabricated on a `22 nm` process on the RK3566. The insulating glass layer (gate oxide) inside a `22 nm` transistor is only a few dozen atoms thick. Applying `5.00 V` directly across that gate would punch right through the insulator and destroy the chip permanently. Core logic transistors therefore operate near `0.80 V` to `1.05 V`, while external connectors and memory chips require `1.10 V`, `1.80 V`, or `3.30 V`.

To supply those distinct voltages safely, the Orange Pi 3B routes incoming `5.00 V` USB-C power into a Power Management Integrated Circuit (`PMIC`), the Rockchip `RK809` (Figure 1-1). Inside the PMIC sit two kinds of voltage regulators:

- **Synchronous buck converters**, which chop high voltage into rapid pulses and smooth them through inductors to step `5.00 V` down to `0.80–1.10 V` at high efficiency (`>85%`) for power-hungry domains like the CPU, GPU, and RAM.
- **Low-Dropout (`LDO`) linear regulators**, which shed excess voltage as a small amount of heat in exchange for electrically quiet power suited to analog clock generators (`PLLs`) and low-current I/O pins.

<figure>
<img src="figures/ch01_power_and_soc.svg" alt="Orange Pi 3B power tree from 5V USB-C through RK809 PMIC to RK3566 SoC voltage domains and GPU wake flow"/>
</figure>

**Table 1-2. Orange Pi 3B internal voltage rails and their subsystem roles.**

| Rail Identifier | Regulator Source | Voltage Range | Electrical Subsystem Role |
| :--- | :--- | :--- | :--- |
| `VCC_5V0_SYS` | USB-C VBUS input | `5.00 V` (`+/- 5%`) | Primary board rail feeding PMIC bucks, USB ports, and 5 V header pins |
| `VDD_CPU` | Dedicated buck (`I2C` DVFS) | `0.80 V` to `1.05 V` | Supplies four Cortex-A55 cores scaling from `408 MHz` to `1.8 GHz` |
| `VDD_GPU` | RK809 `BUCK2` (`I2C` DVFS) | `0.80 V` to `1.00 V` | Supplies Mali-G52 2EE shader core and L2 cache (`200 MHz` to `800 MHz`) |
| `VDD_LOGIC` | RK809 `BUCK1` | `0.90 V` nominal | Supplies AXI4 bus, Mali MMU, DMA engines, and bus bridges |
| `VCC_DDR` | RK809 `BUCK3` | `1.10 V` nominal | Supplies LPDDR4 DRAM arrays and memory PHY |
| `VCC_3V3_S0` | RK809 `BUCK4` | `3.30 V` nominal | Supplies peripheral I/O banks, Ethernet, and 40-pin GPIO domain |
| `VCC_1V8_S0` | RK809 `LDO` | `1.80 V` nominal | Supplies eMMC/SPI signaling, LPDDR4 `VDD1`, and internal analog PLLs |

### The CMOS Power Equation and Dynamic Frequency Scaling

Every time a CMOS logic gate flips from `0` to `1` or back again, it charges and discharges the tiny electrical capacitance \\(C\\) of its connected wires and gates. Over a second, the dynamic power converted into heat obeys one of the most important equations in computer engineering:

$$P_{\text{dynamic}} = \alpha \cdot C \cdot V^2 \cdot f$$

Here \\(\alpha\\) is the average fraction of transistors switching per clock tick, \\(C\\) is the switched capacitance, \\(V\\) is the supply voltage, and \\(f\\) is the clock frequency in hertz.

Notice the exponent on \\(V\\): **power scales linearly with frequency, yet quadratically with voltage.** Higher clock speeds require slightly higher supply voltage so transistors switch quickly enough to beat the next clock edge. That coupling gives the operating system enormous leverage through **Dynamic Voltage and Frequency Scaling (`DVFS`)**.

Let us work through the exact numbers on the Orange Pi 3B. The Linux kernel exposes six GPU operating points under `/sys/class/devfreq/fde60000.gpu/available_frequencies`: `200`, `300`, `400`, `600`, `700`, and `800 MHz`. At idle (`200 MHz`), the PMIC lowers `VDD_GPU` to `0.80 V`. Under full matrix multiplication load (`800 MHz`), the kernel sends a command over the two-wire `I2C0` control bus asking the RK809 to raise `VDD_GPU` to `1.00 V`. Comparing active switching power between the two states yields:

$$\frac{P_{\text{full}}}{P_{\text{idle}}} = \frac{1.00^2 \times 800\text{ MHz}}{0.80^2 \times 200\text{ MHz}} = \frac{800}{128} = 6.25\times$$

Running four times slower cuts dynamic power by more than sixfold. When the GPU has no work at all, the kernel goes one step further and **power-gates** the shader core entirely, cutting the clock and opening an internal power switch so leakage drops near zero.

<div class="callout keyidea">
<span class="label">Why First-Run Benchmarks Lie</span>

Because mobile and embedded GPUs sleep at `200 MHz` (or completely power-gated) when idle, timing the very first GPU dispatch in a program measures PMIC voltage ramp-up, clock stabilization, and shader compilation rather than steady-state arithmetic speed. Always execute at least one untimed warmup dispatch before starting a benchmark clock.

</div>

## 1.3 What Physically Happens When Rust Launches a GPU Kernel

To connect software to hardware, consider a tiny `ironwooda` program that creates two vectors and adds them on the GPU:

```rust
use ironwooda::{array, device_info};

fn main() {
    let info = device_info();
    println!("Running on: {} ({})", info.name, info.backend.label());

    let a = array![1.0, 2.0, 3.0, 4.0];
    let b = array![10.0, 20.0, 30.0, 40.0];
    let sum = &a + &b;

    println!("a + b = {sum}");
}
```

Between `&a + &b` and `println!`, four physical hardware stages unfold in sequence on a Linux ARM board:

1. **Waking the Power Island:** Before the call, the Mali-G52 core is power-gated. When the user process submits work to `/dev/dri/renderD128`, the kernel `panfrost` driver flips power-enable bits in the on-die Power Management Unit (`PMU`), waits for power-good confirmation, ungates the clocks, and instructs the RK809 PMIC over `I2C0` to raise `VDD_GPU` toward `1.00 V`.
2. **Ringing the Hardware Doorbell:** The CPU cannot hand Rust structs to the GPU directly; instead, the driver writes the 64-bit GPU virtual address of a command descriptor into special Memory-Mapped I/O (`MMIO`) hardware registers (`JS_HEAD_NEXT_LO` and `JS_HEAD_NEXT_HI` at physical address `0xfde60000`). Writing that address acts like ringing a doorbell.
3. **DMA Fetch Over the Bus:** Woken by the doorbell, the Mali Job Manager uses Direct Memory Access (`DMA`) to fetch the descriptor and the input floats of `a` and `b` in bursts across the `500 MHz` AXI4 interconnect from LPDDR4, without the CPU executing a single copy loop. The shader core computes the sums and writes them back to the output buffer in LPDDR4.
4. **Interrupt Wakeup:** When the final thread retires, the GPU writes completion status `0x1` (`DONE`) into memory and asserts a hardware interrupt line wired into the ARM Generic Interrupt Controller (`GIC`). The kernel interrupt handler wakes the sleeping Rust thread, which can now read `sum` from the shared DRAM pages. After roughly `50 ms` of quiet, the driver puts the GPU back to sleep.

## 1.4 Bench Safety: Serial Consoles and Pin Voltages

Systems engineers debugging Linux GPU drivers frequently attach a USB-to-serial adapter (`UART`) to the board's 40-pin expansion header to watch kernel boot logs and driver fault traces. Because those pins connect directly into the RK3566 I/O pad ring, electrical levels matter. Every digital signal pin on the Orange Pi 3B operates at **`3.30 V` logic** and cannot tolerate `5.0 V`.

**Table 1-3. Electrical limits for the Orange Pi 3B 40-pin expansion header and debug UART.**

| Pin Group | Physical Pin Numbers | Electrical Level | Operating Limits and Role |
| :--- | :--- | :--- | :--- |
| `5V` Supply | Pins `2`, `4` | `5.00 V` DC | Direct connection to `VCC_5V0_SYS` (fans or external regulators) |
| `3.3V` Supply | Pins `1`, `17` | `3.30 V` DC | Regulated rail; combined external draw must stay below `300 mA` |
| Common Ground (`GND`) | Pins `6`, `9`, `14`, `20`, `25`, `30`, `34`, `39` | `0.00 V` reference | Connect ground first before attaching signal wires |
| Digital GPIO / `SPI` / `I2C` | Remaining header pins | `0.0 V` Low / `3.3 V` High | Logic High `>= 2.0 V`, Low `<= 0.8 V`; max `8 mA` per pin |
| Debug `UART` (3-pin) | Dedicated `TX`, `RX`, `GND` | `3.30 V` TTL | `1500000` baud (`8N1`) kernel console for early boot and GPU faults |

<div class="callout caution">
<span class="label">Protect the SoC I/O Ring</span>

Never attach a `5.0 V` TTL serial adapter to an RK3566 GPIO or UART pin. Voltages above `3.6 V` forward-bias the internal electrostatic protection diodes into `VCC_3V3_S0` and can permanently damage the chip. Always verify that the USB-to-UART adapter is set to `3.3 V` before connecting.

</div>

<div class="callout summary">
<span class="label">Key Takeaways</span>

Unified memory machines share one physical DRAM pool between CPU and GPU, avoiding PCIe copy overhead at the price of narrower memory bandwidth. Dynamic CMOS power scales as \\(V^2 f\\), so operating systems sleep idle GPUs and step voltage and frequency together under load. Understanding those two physical facts explains why warmup runs are mandatory and why memory reuse dominates embedded GPU performance.

</div>
