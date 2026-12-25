# 3. Direct GPU Submission with Linux Panfrost DRM

<img class="plate" src="art/ch03-plate.svg" alt="Section 03: Panfrost DRM, EL0 user space ioctl contracts, EL1 Linux kernel MMU and scheduler, and Mali Job Manager">

OpenGL ES, Vulkan, and Metal are user-space libraries. Underneath them, talking to a GPU works much like talking to any other high-speed hardware peripheral (such as a network card or NVMe disk): the CPU places a command structure in shared RAM, writes the address of that structure into a hardware control register on the device, and waits for a hardware interrupt when the device finishes.

On a multi-user operating system like Linux, letting arbitrary user programs write hardware registers directly would break memory safety completely, because a GPU reads and writes RAM via Direct Memory Access (`DMA`) and could overwrite kernel memory or another process's data. This chapter explains how the mainline Linux `panfrost` Direct Rendering Manager (`DRM`) driver mediates safe GPU submission on ARM Mali hardware, and how `src/drm/` exercises that interface directly in Rust.

## 3.1 Kernel Memory Isolation and System-Call Contracts

ARM64 processors separate execution into unprivileged user mode (`EL0`), where applications run, and privileged kernel mode (`EL1`), where Linux runs. To let user programs drive the GPU at full speed without exposing raw physical memory, Linux introduces two safeguards (Figure 3-1):

1. **A private GPU page table per process:** Just as the CPU has a Memory Management Unit (`MMU`) isolating process virtual memory, the Mali GPU has its own independent MMU programmed exclusively by the kernel in `EL1`. Opening `/dev/dri/renderD128` creates a private Mali address space; hardware jobs submitted through that file descriptor can access only the physical DRAM pages mapped into that context.
2. **A narrow `ioctl(2)` system-call gate:** User space shall never touch Mali MMIO registers (`0xfde60000`) or edit page tables directly. Instead, six `ioctl(2)` requests ask the `panfrost` driver to inspect hardware info, allocate shared memory buffers, map them into CPU memory, submit job chains, wait for completion, and free allocations.

<figure>
<img src="figures/ch03_submission_pipeline.svg" alt="Direct Linux Panfrost DRM submission pipeline across EL0 user space, EL1 kernel DRM scheduler, and RK3566 Mali Job Manager"/>
</figure>

### Linux `ioctl(2)` Request Encoding and `panfrost` ABI Contracts

Because `ioctl(2)` multiplexes many driver commands through one system call, Linux encodes four small fields into each 32-bit request integer so the kernel can verify direction and struct size before copying bytes across the `EL0`/`EL1` boundary:

$$\text{request} = (\text{dir} \ll 30) \mid (\text{size} \ll 16) \mid (\text{magic} \ll 8) \mid \text{nr}$$

For DRM drivers, `magic` is `'d'` (`0x64`), `dir` is `1` (write to kernel) or `3` (read and write), `size` is the byte length of the `#[repr(C)]` argument struct, and `nr` is the command index (`panfrost` commands start at `0x40`). With that encoding in mind, Table 3-1 provides the exact ABI reference implemented in `src/drm/panfrost.rs`.

**Table 3-1. Linux `panfrost` DRM `ioctl(2)` ABI contracts (`include/uapi/drm/panfrost_drm.h`).**

| Constant | Direction | Command `nr` | Struct Bytes | Contract and Failure Modes (`errno`) |
| :--- | :--- | :--- | :--- | :--- |
| `DRM_IOCTL_PANFROST_GET_PARAM` | Read/Write (`3`) | `0x44` | `16` | Queries hardware ID (`0` -> `0x7402`), revision (`1` -> `0x1000`), shader core mask (`2` -> `0x1`), and L2 mask (`4` -> `0x1`). Returns `EINVAL` for unknown parameter IDs. |
| `DRM_IOCTL_PANFROST_CREATE_BO` | Read/Write (`3`) | `0x42` | `24` | Allocates 4096-byte page-aligned physical DRAM, installs entries in the per-context Mali MMU page table, and returns a 32-bit GEM `handle` plus a 64-bit GPU virtual address (`offset`). Returns `ENOMEM` when RAM is exhausted. |
| `DRM_IOCTL_PANFROST_MMAP_BO` | Read/Write (`3`) | `0x43` | `16` | Translates a GEM `handle` into a page-aligned synthetic file offset cookie accepted by `mmap(2)`. Returns `ENOENT` if the handle is invalid or closed. |
| `DRM_IOCTL_PANFROST_SUBMIT` | Write (`1`) | `0x40` | `40` | Enqueues a Bifrost job chain rooted at 64-bit GPU VA `job_chain_va` referencing an array of `bo_handles`. Returns `EINVAL` on empty handle arrays or `EFAULT` on unreadable user pointers. |
| `DRM_IOCTL_PANFROST_WAIT_BO` | Write (`1`) | `0x41` | `16` | Blocks in kernel space until all GPU fences referencing `handle` signal completion or `timeout_ns` elapses (`ETIMEDOUT`). |
| `DRM_IOCTL_GEM_CLOSE` | Write (`1`) | `0x09` | `8` | Decrements the GEM reference count and frees MMU mappings and physical pages once active jobs complete. |

## 3.2 Dual Virtual Addressing: CPU `mmap` versus Mali MMU

On a unified-memory board, the CPU and GPU read the same physical LPDDR4 frames without copying bytes, yet each processor looks up addresses through its own page table. When the Linux Graphics Execution Manager (`GEM`) allocates a Buffer Object (`MaliBuffer`), two different virtual addresses point to the exact same 4096-byte physical memory:

- **CPU Virtual Address (`cpu_ptr: *mut u8`):** Passing the synthetic offset cookie from `MMAP_BO` into POSIX `mmap(NULL, aligned_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, render_fd, mmap_offset)` lets the kernel's DRM page-fault handler map those physical frames into our `EL0` CPU page table without leaking raw physical addresses. Host Rust code writes job descriptors and reads results through `cpu_ptr`.
- **GPU Virtual Address (`gpu_va: u64`):** Returned directly by `CREATE_BO` inside the process's Mali MMU page table (for example, `0x2000000`).

Because the Mali GPU knows only its own page table, **every pointer stored inside a hardware job descriptor** (such as `MaliJobHeader::next_job` or `MaliWriteValueJob::address`) **shall store `buffer.gpu_va()`, never `cpu_ptr`**. Placing a CPU pointer inside a GPU descriptor causes an immediate hardware `MMU_FAULT` (`0xC0` to `0xFF`).

## 3.3 Job Descriptors and Three-Stage Hardware Bring-Up

The Mali-G52 Job Manager consumes linked lists of fixed-layout binary structures in shared DRAM. Every command starts with a 32-byte `#[repr(C)]` `MaliJobHeader` defined by Mesa's Bifrost v7 hardware specification (`src/panfrost/genxml/v7.xml`).

When testing bare-metal GPU submission for the first time, launching a full compute shader immediately makes bugs hard to separate: a struct padding error, an MMU fault, and a shader bug all appear as failures or hangs. Bring-up should therefore advance in three minimal stages (`examples/mali_probe.rs`), using `ptr::write_volatile` and `ptr::read_volatile` so the compiler never reorders or optimizes away hardware-visible descriptor writes around the `ioctl` system-call barrier:

1. **Stage 1: Minimal `NULL` Ping (`JOB_TYPE_NULL = 1`).** `MaliDrmDevice::ping()` allocates one 4096-byte buffer, writes a 32-byte header, submits `gpu_va()`, waits via `WAIT_BO`, and reads `exception_status`. Seeing `0x1` (`DONE`) confirms device permissions, `ioctl` struct layout, Mali MMU translation, MMIO submission, and GIC interrupt wakeups with zero shader code involved.
2. **Stage 2: Hardware Memory Write (`JOB_TYPE_WRITE_VALUE = 2`).** `MaliDrmDevice::verify_gpu_memory_write()` allocates two buffers (`descriptor_bo` and `payload_bo`), writes sentinel `0xDEAD_BEEF_CAFE_BABE` into `payload_bo`, builds a 64-byte `MaliWriteValueJob` targeting `payload_bo.gpu_va()` with `WRITE_TYPE_ZERO` (`3`), and lists both GEM handles in `SubmitRequest::bo_handles`. Reading `0x0000000000000000` back after `WAIT_BO` proves multi-buffer MMU residency and GPU-to-CPU memory coherence in unified LPDDR4.
3. **Stage 3: Compute Shaders (`JOB_TYPE_COMPUTE = 7`).** Adds a Renderer State Descriptor, uniforms, and Bifrost v7 instruction clauses, which `ironwooda` delegates to Mesa's Panfrost compiler inside `src/backend/linux_gles.rs`.

Figure 3-2 and Table 3-2 provide the exact byte offsets and packed header bitfields for Stages 1 and 2.

<figure>
<img src="figures/ch03_job_descriptor.svg" alt="Bit-exact memory layout of 32-byte MaliJobHeader and 64-byte MaliWriteValueJob Bifrost v7 descriptors"/>
</figure>

**Table 3-2. Bit layout of `MaliJobHeader::flags_and_index` (byte offset `0x10`).**

| Bit Range | Field Name | Value and Hardware Meaning |
| :--- | :--- | :--- |
| Bit `0` | `is_64b` | `1` selects 64-bit descriptor pointer mode (mandatory on Bifrost v7) |
| Bits `1..=7` | `job_type` | `1` = `NULL`, `2` = `WRITE_VALUE`, `7` = `COMPUTE` |
| Bits `8..=15` | Reserved / Barrier | `0` for standalone jobs; barrier bits serialize earlier chain stages |
| Bits `16..=31` | `job_index` | 1-based unsigned index identifying the job within a multi-job chain |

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

    let ping_status = drm.ping()?;
    let overwritten = drm.verify_gpu_memory_write()?;
    assert_eq!(ping_status, 0x1);
    assert_eq!(overwritten, 0);

    Ok(())
}
```

## 3.4 Hardware Fault Codes and the 500 ms Watchdog

When a hardware job aborts, the Mali Job Manager writes a non-`0x1` fault code into `exception_status` and records the offending address in `fault_pointer`. `GpuError::decode_mali_status(code)` translates common codes (`0x40` configuration fault, `0x48` AXI bus fault, `0x51` invalid Bifrost instruction, `0xC0..=0xFF` MMU page fault) into structured diagnostics.

Mainline Linux `panfrost` also enforces a **`500 ms` per-job timeout watchdog** on every hardware job slot (`JS0`, `JS1`, `JS2`) so an infinite loop inside a buggy shader cannot freeze the system permanently. On a single-core Mali-G52, however, an unstriped `1024 x 1024` baseline matrix multiplication runs for nearly `2,000 ms`, exceeding that timeout by four times. Without splitting the work, the kernel declares a GPU hang after `500 ms`, resets the Mali block, and leaves output matrices incomplete or zeroed.

<div class="callout note">
<span class="label">Watchdog mitigation</span>

`watchdog_stripe_rows` in `src/runtime/device.rs` partitions large Linux GLES matrix multiplications (`m >= 1024`) into `128`-row bands (baseline kernel) or `256`-row bands (tiled kernels) dispatched via a `ROW_OFFSET` uniform. Each band finishes below `250 ms`, keeping `1024 x 1024` dispatches safely beneath the `500 ms` kernel watchdog limit with zero hardware resets.

</div>

<div class="callout summary">
<span class="label">Summary</span>

Mainline Linux `panfrost` mediates bare-metal ARM Mali access through per-context MMU page tables and six `ioctl(2)` contracts over `/dev/dri/renderD128`. Dual-mapped GEM Buffer Objects let host code write Bifrost v7 descriptors through CPU `mmap` pointers while passing 64-bit Mali MMU addresses to the Job Manager, and row-striped dispatches keep long single-core jobs beneath the kernel's `500 ms` watchdog.

</div>
