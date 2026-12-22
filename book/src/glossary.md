# Glossary

This reference defines the hardware, operating system, and GPU computing acronyms used throughout the book.

<div class="md-glossary-term" id="term-abi">
<h3><span class="md-term-chip">ABI</span> <span class="md-term-full">Application Binary Interface</span></h3>
<p>Exact binary layout contract governing struct field offsets, alignment padding, register calling conventions, and kernel <code>ioctl(2)</code> parameter structures across user space and kernel space.</p>
</div>

<div class="md-glossary-term" id="term-axi4">
<h3><span class="md-term-chip">AXI4</span> <span class="md-term-full">Advanced eXtensible Interface 4</span></h3>
<p>High-throughput ARM on-chip interconnect connecting the Cortex-A55 cluster, Mali-G52 GPU, DMA engines, and LPDDR4 memory controller on the RK3566 SoC.</p>
</div>

<div class="md-glossary-term" id="term-bo">
<h3><span class="md-term-chip">BO</span> <span class="md-term-full">Buffer Object</span></h3>
<p>Page-aligned physical memory allocation managed by the Linux DRM Graphics Execution Manager (GEM) and mapped simultaneously into CPU user virtual memory and Mali GPU MMU page tables.</p>
</div>

<div class="md-glossary-term" id="term-cmos">
<h3><span class="md-term-chip">CMOS</span> <span class="md-term-full">Complementary Metal-Oxide-Semiconductor</span></h3>
<p>Transistor logic family whose dynamic switching power scales linearly with clock frequency and quadratically with supply voltage.</p>
</div>

<div class="md-glossary-term" id="term-cpu">
<h3><span class="md-term-chip">CPU</span> <span class="md-term-full">Central Processing Unit</span></h3>
<p>Latency-optimized host processor executing operating system services, sequential control logic, and GPU command submission.</p>
</div>

<div class="md-glossary-term" id="term-dma">
<h3><span class="md-term-chip">DMA</span> <span class="md-term-full">Direct Memory Access</span></h3>
<p>Hardware transfer mechanism enabling the GPU Job Manager and load/store units to read and write physical DRAM directly without CPU copy loops.</p>
</div>

<div class="md-glossary-term" id="term-dram">
<h3><span class="md-term-chip">DRAM</span> <span class="md-term-full">Dynamic Random-Access Memory</span></h3>
<p>Off-chip main system memory storing matrices, buffers, and descriptors at approximately 60 to 100 ns access latency.</p>
</div>

<div class="md-glossary-term" id="term-drm">
<h3><span class="md-term-chip">DRM</span> <span class="md-term-full">Direct Rendering Manager</span></h3>
<p>Mainline Linux kernel subsystem exposing render nodes such as <code>/dev/dri/renderD128</code> for GPU memory allocation, scheduling, and hardware synchronization.</p>
</div>

<div class="md-glossary-term" id="term-dvfs">
<h3><span class="md-term-chip">DVFS</span> <span class="md-term-full">Dynamic Voltage and Frequency Scaling</span></h3>
<p>Closed-loop power management technique adjusting regulator voltage and clock frequency (for example, 200 to 800 MHz on RK3566 Mali-G52) according to active compute utilization.</p>
</div>

<div class="md-glossary-term" id="term-el0">
<h3><span class="md-term-chip">EL0</span> <span class="md-term-full">Exception Level 0</span></h3>
<p>ARM64 unprivileged user mode in which application binaries and Rust runtimes execute.</p>
</div>

<div class="md-glossary-term" id="term-el1">
<h3><span class="md-term-chip">EL1</span> <span class="md-term-full">Exception Level 1</span></h3>
<p>ARM64 privileged kernel mode executing the Linux kernel, Mali MMU page-table updates, and interrupt handlers.</p>
</div>

<div class="md-glossary-term" id="term-fd-soi">
<h3><span class="md-term-chip">FD-SOI</span> <span class="md-term-full">Fully Depleted Silicon-on-Insulator</span></h3>
<p>Planar transistor fabrication process (22 nm on RK3566) isolating the channel above a buried oxide layer to reduce static leakage current.</p>
</div>

<div class="md-glossary-term" id="term-ffi">
<h3><span class="md-term-chip">FFI</span> <span class="md-term-full">Foreign Function Interface</span></h3>
<p>Direct ABI-level invocation of C and Objective-C system libraries (GBM, EGL, GLES, Metal) from Rust via <code>extern "C"</code> declarations and <code>dlopen(3)</code>.</p>
</div>

<div class="md-glossary-term" id="term-fma">
<h3><span class="md-term-chip">FMA</span> <span class="md-term-full">Fused Multiply-Add</span></h3>
<p>Single-instruction floating-point operation computing <code>a * b + c</code> with one rounding step (2 FLOPs per instruction).</p>
</div>

<div class="md-glossary-term" id="term-fp16">
<h3><span class="md-term-chip">FP16</span> <span class="md-term-full">IEEE 754 Binary16 Half-Precision Float</span></h3>
<p>16-bit floating-point representation (1 sign bit, 5 exponent bits, 10 mantissa bits) that halves memory footprint and engages dual-rate ALU execution on Mali and Metal GPUs.</p>
</div>

<div class="md-glossary-term" id="term-fp32">
<h3><span class="md-term-chip">FP32</span> <span class="md-term-full">IEEE 754 Binary32 Single-Precision Float</span></h3>
<p>32-bit floating-point representation (1 sign bit, 8 exponent bits, 23 mantissa bits) used as the baseline scientific compute format.</p>
</div>

<div class="md-glossary-term" id="term-gbm">
<h3><span class="md-term-chip">GBM</span> <span class="md-term-full">Generic Buffer Management</span></h3>
<p>Mesa user-space library attaching headless EGL contexts directly to Linux DRM render file descriptors without requiring X11 or Wayland.</p>
</div>

<div class="md-glossary-term" id="term-gem">
<h3><span class="md-term-chip">GEM</span> <span class="md-term-full">Graphics Execution Manager</span></h3>
<p>Linux DRM kernel memory manager allocating physical pages, assigning 32-bit Buffer Object handles, and tracking completion fences.</p>
</div>

<div class="md-glossary-term" id="term-gemm">
<h3><span class="md-term-chip">GEMM</span> <span class="md-term-full">General Matrix Multiplication</span></h3>
<p>Dense linear algebra kernel computing the product of two matrices, requiring 2MNK floating-point operations for shapes MxK and KxN.</p>
</div>

<div class="md-glossary-term" id="term-gic">
<h3><span class="md-term-chip">GIC</span> <span class="md-term-full">Generic Interrupt Controller</span></h3>
<p>ARM64 interrupt routing controller delivering Mali Job Manager completion interrupts to Cortex-A55 cores.</p>
</div>

<div class="md-glossary-term" id="term-gles">
<h3><span class="md-term-chip">GLES</span> <span class="md-term-full">OpenGL ES</span></h3>
<p>Cross-vendor embedded graphics and compute API (version 3.1 introduces compute shaders and shader storage buffers) supported natively by Mesa across Linux GPUs.</p>
</div>

<div class="md-glossary-term" id="term-glsl">
<h3><span class="md-term-chip">GLSL</span> <span class="md-term-full">OpenGL Shading Language</span></h3>
<p>C-like shader language compiled by Mesa into native hardware machine code (such as ARM Mali Bifrost v7 clauses).</p>
</div>

<div class="md-glossary-term" id="term-gpio">
<h3><span class="md-term-chip">GPIO</span> <span class="md-term-full">General-Purpose Input/Output</span></h3>
<p>Software-configurable digital signal pins on an embedded board expansion header operating at 3.3 V CMOS levels on the Orange Pi 3B.</p>
</div>

<div class="md-glossary-term" id="term-gpu">
<h3><span class="md-term-chip">GPU</span> <span class="md-term-full">Graphics Processing Unit</span></h3>
<p>Throughput-oriented parallel processor executing wide lockstep warps across dense arithmetic pipelines.</p>
</div>

<div class="md-glossary-term" id="term-i2c">
<h3><span class="md-term-chip">I2C</span> <span class="md-term-full">Inter-Integrated Circuit</span></h3>
<p>Two-wire serial control bus connecting the RK3566 SoC to the RK809 PMIC for dynamic regulator voltage programming.</p>
</div>

<div class="md-glossary-term" id="term-irq">
<h3><span class="md-term-chip">IRQ</span> <span class="md-term-full">Interrupt Request</span></h3>
<p>Asynchronous hardware completion signal raised by the GPU Job Manager to wake sleeping user threads inside <code>WAIT_BO</code>.</p>
</div>

<div class="md-glossary-term" id="term-isa">
<h3><span class="md-term-chip">ISA</span> <span class="md-term-full">Instruction Set Architecture</span></h3>
<p>Hardware instruction encoding and register file contract (for example, ARM Mali Bifrost v7, Valhall, ARM64, or x86-64).</p>
</div>

<div class="md-glossary-term" id="term-ldo">
<h3><span class="md-term-chip">LDO</span> <span class="md-term-full">Low-Dropout Regulator</span></h3>
<p>Linear voltage regulator supplying low-noise peripheral and analog rails such as 1.80 V and 3.30 V board domains.</p>
</div>

<div class="md-glossary-term" id="term-lpddr4">
<h3><span class="md-term-chip">LPDDR4</span> <span class="md-term-full">Low-Power Double Data Rate 4</span></h3>
<p>Low-voltage (1.10 V) synchronous DRAM used as unified physical memory on the Orange Pi 3B.</p>
</div>

<div class="md-glossary-term" id="term-mmio">
<h3><span class="md-term-chip">MMIO</span> <span class="md-term-full">Memory-Mapped Input/Output</span></h3>
<p>Device control and status registers mapped into physical address space (such as Mali Job Manager registers at <code>0xfde60000</code>).</p>
</div>

<div class="md-glossary-term" id="term-mmu">
<h3><span class="md-term-chip">MMU</span> <span class="md-term-full">Memory Management Unit</span></h3>
<p>Hardware address translator mapping virtual addresses into physical DRAM frames while enforcing read/write permissions.</p>
</div>

<div class="md-glossary-term" id="term-msl">
<h3><span class="md-term-chip">MSL</span> <span class="md-term-full">Metal Shading Language</span></h3>
<p>C++14-derived compute and graphics shading language compiled natively by Apple Metal 3 on macOS.</p>
</div>

<div class="md-glossary-term" id="term-pcie">
<h3><span class="md-term-chip">PCIe</span> <span class="md-term-full">Peripheral Component Interconnect Express</span></h3>
<p>High-speed serial expansion bus connecting discrete graphics cards to host DRAM on desktop and server motherboards.</p>
</div>

<div class="md-glossary-term" id="term-pmic">
<h3><span class="md-term-chip">PMIC</span> <span class="md-term-full">Power Management Integrated Circuit</span></h3>
<p>Multi-channel switching and linear regulator chip (Rockchip RK809) stepping 5.00 V USB-C input down to core silicon rails.</p>
</div>

<div class="md-glossary-term" id="term-pmu">
<h3><span class="md-term-chip">PMU</span> <span class="md-term-full">Power Management Unit</span></h3>
<p>On-die hardware controller responsible for power-gating and waking independent CPU, GPU, and interconnect voltage islands.</p>
</div>

<div class="md-glossary-term" id="term-raii">
<h3><span class="md-term-chip">RAII</span> <span class="md-term-full">Resource Acquisition Is Initialization</span></h3>
<p>Ownership discipline binding buffer, context, mapping, and handle cleanup deterministically to Rust <code>Drop</code> execution.</p>
</div>

<div class="md-glossary-term" id="term-saxpy">
<h3><span class="md-term-chip">SAXPY</span> <span class="md-term-full">Single-Precision A*X Plus Y</span></h3>
<p>Canonical memory-bandwidth-bound vector kernel computing <code>y[i] = alpha * x[i] + y[i]</code>.</p>
</div>

<div class="md-glossary-term" id="term-simd">
<h3><span class="md-term-chip">SIMD</span> <span class="md-term-full">Single Instruction, Multiple Data</span></h3>
<p>Vector datapath executing one arithmetic instruction simultaneously across multiple packed data lanes (such as <code>vec4</code> or <code>half4</code>).</p>
</div>

<div class="md-glossary-term" id="term-simt">
<h3><span class="md-term-chip">SIMT</span> <span class="md-term-full">Single Instruction, Multiple Threads</span></h3>
<p>GPU execution model in which independent thread lanes share one instruction fetch unit and execute in lockstep within a warp.</p>
</div>

<div class="md-glossary-term" id="term-soc">
<h3><span class="md-term-chip">SoC</span> <span class="md-term-full">System-on-Chip</span></h3>
<p>Integrated silicon package combining CPU cores, GPU shader cores, interconnects, and memory controllers on a single die.</p>
</div>

<div class="md-glossary-term" id="term-sram">
<h3><span class="md-term-chip">SRAM</span> <span class="md-term-full">Static Random-Access Memory</span></h3>
<p>Low-latency on-chip memory backing L1/L2 caches and workgroup shared memory tiles.</p>
</div>

<div class="md-glossary-term" id="term-ssbo">
<h3><span class="md-term-chip">SSBO</span> <span class="md-term-full">Shader Storage Buffer Object</span></h3>
<p>Read/write linear storage buffer bound to numbered binding slots inside GLES 3.1 compute shaders.</p>
</div>

<div class="md-glossary-term" id="term-ttl">
<h3><span class="md-term-chip">TTL</span> <span class="md-term-full">Transistor-Transistor Logic</span></h3>
<p>Single-ended digital signaling convention used on board debug UART headers (3.30 V logic on Orange Pi 3B).</p>
</div>

<div class="md-glossary-term" id="term-uart">
<h3><span class="md-term-chip">UART</span> <span class="md-term-full">Universal Asynchronous Receiver-Transmitter</span></h3>
<p>Serial console interface (1,500,000 baud 8N1 on RK3566) used for observing early kernel boot and panfrost fault logs.</p>
</div>

<div class="md-glossary-term" id="term-uma">
<h3><span class="md-term-chip">UMA</span> <span class="md-term-full">Unified Memory Architecture</span></h3>
<p>Shared physical DRAM architecture allowing host CPUs and integrated GPUs to operate on the same physical pages without PCIe copies.</p>
</div>

<div class="md-glossary-term" id="term-va">
<h3><span class="md-term-chip">VA</span> <span class="md-term-full">Virtual Address</span></h3>
<p>Logical address translated by a hardware MMU into a physical DRAM address before memory access.</p>
</div>

<div class="md-glossary-term" id="term-vram">
<h3><span class="md-term-chip">VRAM</span> <span class="md-term-full">Video Random-Access Memory</span></h3>
<p>Dedicated high-bandwidth memory soldered onto a discrete PCIe graphics card, isolated from host system RAM.</p>
</div>
