# 3. Direct GPU Submission with Linux Panfrost DRM

<img class="plate" src="art/ch03-plate.svg" alt="Section 03: Panfrost DRM, EL0 user space ioctl contracts, EL1 Linux kernel MMU and scheduler, and Mali Job Manager">

Most GPU tutorials treat the driver as a magic black box: call a library function, pass a shader string, and wait for results. For day-to-day application code, high-level libraries like OpenGL ES, Vulkan, and Metal are indeed the right layer to use. Yet if a student wants to understand what a computer *actually* does when a program talks to a GPU, lifting the hood once changes everything.

Beneath Mesa's OpenGL ES and Vulkan user-space libraries on mainline Linux, every single GPU allocation and compute job on an ARM Mali board crosses the operating system privilege boundary through one character device file, `/dev/dri/renderD128`, managed by the mainline `panfrost` Direct Rendering Manager (`DRM`) kernel driver. In `src/drm/`, `ironwooda` implements a minimal direct `panfrost` client in ~500 lines of Rust so readers can inspect and execute raw hardware submissions end-to-end.

## 3.1 Why User Programs Cannot Touch GPU Registers Directly

Operating systems separate execution into two hardware privilege levels on ARM64: unprivileged user mode (`EL0`), where our Rust binary runs, and privileged kernel mode (`EL1`), where Linux runs.

As we saw in Section 1.3, the Mali-G52 Job Manager is controlled by hardware registers mapped at physical address `0xfde60000`, and the GPU reads memory via Direct Memory Access (`DMA`). If an ordinary `EL0` program could write directly to `0xfde60000`, it could instruct the GPU to DMA-read kernel password tables or overwrite another process's memory, bypassing the CPU's memory protection completely.

The Linux kernel solves this by placing two safeguards between user programs and GPU silicon:

1. **A hardware Mali Memory Management Unit (`MMU`):** Just as the CPU has a page table mapping virtual addresses to physical DRAM frames, the Mali GPU has its own independent MMU with a private page table per open file descriptor. A GPU job submitted by Process A can physically read and write *only* the DRAM pages Linux mapped into Process A's Mali page table.
2. **Six `ioctl(2)` system-call contracts:** Instead of touching registers, user space asks the `panfrost` kernel driver to allocate memory, map pages, and enqueue job chains via standard POSIX `ioctl(2)` calls (Figure 3-1).

<figure>
<img src="figures/ch03_submission_pipeline.svg" alt="Direct Linux Panfrost DRM submission pipeline across EL0 user space, EL1 kernel DRM scheduler, and RK3566 Mali Job Manager"/>
</figure>

### Encoding Linux `ioctl` Request Numbers

On Linux, an `ioctl` request code is a 32-bit integer packing four fields so the kernel can validate the transfer direction and struct size before copying bytes across the `EL0`/`EL1` boundary:

$$\text{request} = (\text{dir} \ll 30) \mid (\text{size} \ll 16) \mid (\text{magic} \ll 8) \mid \text{nr}$$

Here `magic` is `'d'` (`0x64`) for the DRM subsystem, `dir` is `1` (write from user to kernel) or `3` (read and write), `size` is the exact byte length of the `#[repr(C)]` parameter struct, and `nr` is the command index (`panfrost` driver commands start at `DRM_COMMAND_BASE = 0x40`). Table 3-1 documents all six contracts implemented in `src/drm/panfrost.rs` along with their expected kernel `errno` failure modes.

**Table 3-1. Linux `panfrost` DRM `ioctl(2)` ABI contracts (`include/uapi/drm/panfrost_drm.h`).**

| Constant | Direction | Command `nr` | Struct Bytes | Contract and Failure Modes (`errno`) |
| :--- | :--- | :--- | :--- | :--- |
| `DRM_IOCTL_PANFROST_GET_PARAM` | Read/Write (`3`) | `0x44` | `16` | Queries hardware ID (`0` -> `0x7402`), revision (`1` -> `0x1000`), shader core mask (`2` -> `0x1`), and L2 mask (`4` -> `0x1`). Returns `EINVAL` for unknown parameter IDs. |
| `DRM_IOCTL_PANFROST_CREATE_BO` | Read/Write (`3`) | `0x42` | `24` | Allocates 4096-byte page-aligned physical DRAM, maps it into the process's Mali MMU page table, and returns a 32-bit GEM `handle` plus a 64-bit GPU virtual address (`offset`). Returns `ENOMEM` when RAM is exhausted. |
| `DRM_IOCTL_PANFROST_MMAP_BO` | Read/Write (`3`) | `0x43` | `16` | Converts a GEM `handle` into a synthetic file offset accepted by `mmap(2)`. Returns `ENOENT` if the handle is invalid or closed. |
| `DRM_IOCTL_PANFROST_SUBMIT` | Write (`1`) | `0x40` | `40` | Enqueues a Bifrost job chain rooted at 64-bit GPU virtual address `job_chain_va`, referencing an array of `bo_handles`. Returns `EINVAL` on empty handle lists or `EFAULT` on invalid user pointers. |
| `DRM_IOCTL_PANFROST_WAIT_BO` | Write (`1`) | `0x41` | `16` | Suspends the calling thread in kernel space until all GPU fences referencing `handle` signal completion, or returns `ETIMEDOUT` once `timeout_ns` expires. |
| `DRM_IOCTL_GEM_CLOSE` | Write (`1`) | `0x09` | `8` | Decrements the Buffer Object reference count and releases Mali MMU entries and physical pages once active GPU jobs finish. |

## 3.2 One Physical Page, Two Virtual Addresses

Understanding dual virtual addressing is the single most valuable OS-level insight in GPU programming. When we allocate a Graphics Execution Manager (`GEM`) Buffer Object (`MaliBuffer`) on a unified-memory board, the kernel allocates `4096`-byte-aligned physical pages in LPDDR4 and exposes those *same* physical pages through two completely separate address spaces:

- **CPU Virtual Address (`cpu_ptr: *mut u8`):** Obtained by passing the cookie from `MMAP_BO` into POSIX `mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, render_fd, offset)`. Our Rust code writes input numbers and hardware descriptors through `cpu_ptr`.
- **GPU Virtual Address (`gpu_va: u64`):** Returned directly by `CREATE_BO` (for example, `0x2000000`). The Mali hardware MMU translates `gpu_va` to the exact same physical LPDDR4 frames.

Why does this distinction matter? Because the Mali hardware has no knowledge of the CPU's page table. Any pointer written *inside* a GPU job descriptor (such as `MaliJobHeader::next_job` or the target address of a `WRITE_VALUE` command) **must store `buffer.gpu_va()`, never `cpu_ptr`**. Writing a CPU virtual address into a GPU descriptor causes an immediate hardware `MMU_FAULT` (`0xC0` to `0xFF`) because that address is unmapped in the Mali page table.

## 3.3 Hardware Job Descriptors and Three-Stage Bring-Up

The Mali-G52 Job Manager consumes linked lists of hardware descriptors stored in shared DRAM. Every descriptor starts with a 32-byte `#[repr(C)]` `MaliJobHeader` matching Mesa's Bifrost v7 hardware specification (`src/panfrost/genxml/v7.xml`). Figure 3-2 lays out every byte offset of the base header and the 64-byte `MaliWriteValueJob`.

<figure>
<img src="figures/ch03_job_descriptor.svg" alt="Bit-exact memory layout of 32-byte MaliJobHeader and 64-byte MaliWriteValueJob Bifrost v7 descriptors"/>
</figure>

**Table 3-2. Bit layout of `MaliJobHeader::flags_and_index` (byte offset `0x10`).**

| Bit Range | Field Name | Value and Hardware Meaning |
| :--- | :--- | :--- |
| Bit `0` | `is_64b` | `1` selects 64-bit descriptor addressing (mandatory on Bifrost v7) |
| Bits `1..=7` | `job_type` | `1` = `NULL`, `2` = `WRITE_VALUE`, `7` = `COMPUTE` |
| Bits `8..=15` | Reserved / Barrier | `0` for standalone jobs; barrier bits serialize earlier jobs in a chain |
| Bits `16..=31` | `job_index` | 1-based unsigned index identifying the job within a linked chain |

### Bring-Up Discipline: Isolate One Hardware Subsystem at a Time

If a systems engineer writes a full compute shader, descriptor chain, and `ioctl` wrapper all at once and the GPU hangs, there is no way to know whether the bug sits in struct padding, MMU mapping, shader machine code, or interrupt handling. Experienced hardware engineers bring up a GPU in three minimal, verifiable steps (implemented in `examples/mali_probe.rs`):

1. **Stage 1: The `NULL` Ping (`JOB_TYPE_NULL = 1`).** `MaliDrmDevice::ping()` allocates one 4096-byte Buffer Object, writes a 32-byte `MaliJobHeader` using `ptr::write_volatile` (preventing the compiler from optimizing away the write to hardware-visible memory), submits its `gpu_va()`, sleeps in `WAIT_BO`, and reads back `exception_status` via `ptr::read_volatile`. Seeing `0x1` (`DONE`) proves five things at once: `/dev/dri/renderD128` permissions are valid, our `ioctl` struct layouts match the kernel ABI, the Mali MMU translated `gpu_va()`, the Job Manager fetched our descriptor over AXI4, and the GIC interrupt woke our thread.
2. **Stage 2: Hardware Memory Write (`JOB_TYPE_WRITE_VALUE = 2`).** `MaliDrmDevice::verify_gpu_memory_write()` allocates two separate Buffer Objects: `descriptor_bo` and `payload_bo`. The CPU writes a recognizable sentinel (`0xDEAD_BEEF_CAFE_BABE`) into `payload_bo`, builds a 64-byte `MaliWriteValueJob` pointing at `payload_bo.gpu_va()` with `WRITE_TYPE_ZERO` (`3`), and lists *both* GEM handles in `SubmitRequest::bo_handles` so the kernel pins both buffers in the Mali MMU. After `WAIT_BO` succeeds, reading `0x0000000000000000` back from `payload_bo` proves that the GPU itself wrote into unified LPDDR4 and that CPU/GPU cache coherence held.
3. **Stage 3: Compiled Compute Jobs (`JOB_TYPE_COMPUTE = 7`).** Full compute shaders add a Renderer State Descriptor, uniform buffers, and Bifrost v7 instruction clauses, work that `ironwooda` delegates cleanly to Mesa's Panfrost compiler inside `src/backend/linux_gles.rs` so we do not duplicate a vendor ISA compiler.

```rust
use ironwooda::{GpuError, MaliDrmDevice};

fn probe_mali_hardware() -> Result<(), GpuError> {
    let drm = MaliDrmDevice::open()?;
    let info = drm.info();
    println!(
        "GPU: {} (id=0x{:04x}, cores={})",
        info.name(),
        info.gpu_prod_id,
        info.shader_cores()
    );

    // Stage 1: Verify kernel ABI, MMU translation, and GIC interrupt wakeup.
    let ping_status = drm.ping()?;
    assert_eq!(ping_status, 0x1);

    // Stage 2: Verify the Mali Job Manager zeroes a second GEM buffer in LPDDR4.
    let overwritten = drm.verify_gpu_memory_write()?;
    assert_eq!(overwritten, 0);

    Ok(())
}
```

## 3.4 Hardware Fault Codes and the 500 ms Watchdog

When a hardware job fails, the Mali Job Manager writes a diagnostic status code into `exception_status` and records the offending address in `fault_pointer`. `GpuError::decode_mali_status` translates common hardware codes into readable messages: `0x40` indicates a malformed descriptor (`JOB_CONFIG_FAULT`), `0x48` indicates an interconnect error (`JOB_BUS_FAULT`), `0x51` indicates an invalid Bifrost shader instruction, and `0xC0..=0xFF` indicates a Mali MMU page fault (such as passing a CPU pointer instead of `gpu_va()`).

Mainline Linux `panfrost` also enforces a strict **`500 ms` per-job timeout watchdog** on every active hardware job slot (`JS0`, `JS1`, `JS2`). The watchdog exists so a buggy infinite loop in a shader cannot freeze a desktop or embedded Linux machine forever. On a single-core Mali-G52, however, an unoptimized `1024 x 1024` matrix multiplication takes nearly two full seconds, which is four times the watchdog limit. Submitted as one single dispatch, the kernel declares a GPU hang after `500 ms`, resets the Mali core, and leaves the output matrix corrupt or zeroed.

<div class="callout note">
<span class="label">How Ironwooda Respects the 500 ms Watchdog</span>

Inside `src/runtime/device.rs`, `watchdog_stripe_rows` automatically splits large Linux GLES matrix multiplications (`m >= 1024`) into horizontal bands of `128` rows (for baseline kernels) or `256` rows (for tiled kernels), passing the starting row via a `ROW_OFFSET` uniform. Each band finishes well under `250 ms`, allowing multi-second computations to complete reliably on a single embedded shader core with zero hardware resets.

</div>

<div class="callout summary">
<span class="label">Key Takeaways</span>

Linux enforces GPU memory safety through a per-process Mali MMU and six `panfrost` `ioctl(2)` system calls over `/dev/dri/renderD128`. Dual-mapped Buffer Objects let host Rust code and GPU silicon share one physical LPDDR4 page through two distinct virtual addresses, three-stage bring-up (`NULL` -> `WRITE_VALUE` -> `COMPUTE`) isolates hardware bugs cleanly, and row-striped dispatches keep long single-core jobs safely beneath the kernel's `500 ms` watchdog.

</div>
