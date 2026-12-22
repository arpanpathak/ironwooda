# 3. Direct GPU Submission with Linux Panfrost DRM

<img class="plate" src="art/ch03-plate.svg" alt="Section 03: Panfrost DRM, EL0 user space ioctl contracts, EL1 Linux kernel MMU and scheduler, and Mali Job Manager">

High-level graphics stacks such as Vulkan or OpenGL ES compile shading languages into vendor machine code, manage descriptor pools, and track resource hazards. Beneath those user-space libraries, every command submitted to an ARM Mali GPU on mainline Linux crosses the user-kernel privilege boundary through the character device `/dev/dri/renderD128`, managed by the mainline `panfrost` Direct Rendering Manager (`DRM`) kernel driver.

## 3.1 Privilege Boundary and Six Panfrost `ioctl(2)` Contracts

User-space processes in `EL0` shall not access Mali Job Manager MMIO registers (`0xfde60000`) or modify Mali MMU page tables directly. Unmediated physical DMA programming would allow unprivileged processes to corrupt kernel memory. The Linux kernel enforces memory isolation by mediating all GPU allocation, address mapping, and job submission through six `ioctl(2)` system calls (Figure 3-1).

<figure>
<img src="figures/ch03_submission_pipeline.svg" alt="Direct Linux Panfrost DRM submission pipeline across EL0 user space, EL1 kernel DRM scheduler, and RK3566 Mali Job Manager"/>
</figure>

On Linux, each `ioctl` request integer encodes transfer direction (`dir`), driver command number (`nr`), subsystem magic byte (`'d' = 0x64` for DRM), and parameter structure byte size (`size`):

$$\text{request} = (\text{dir} \ll 30) \mid (\text{size} \ll 16) \mid (\text{0x64} \ll 8) \mid \text{nr}$$

Driver-specific `panfrost` commands begin at `DRM_COMMAND_BASE` (`0x40`). Table 3-1 specifies each `ioctl` contract issued by `src/drm/panfrost.rs`, including ABI struct sizes and kernel `errno` failure codes.

**Table 3-1. Linux `panfrost` DRM `ioctl(2)` ABI contracts (`include/uapi/drm/panfrost_drm.h`).**

| Constant | Direction | Command `nr` | Struct Bytes | Contract and Failure Modes (`errno`) |
| :--- | :--- | :--- | :--- | :--- |
| `DRM_IOCTL_PANFROST_GET_PARAM` | Read/Write (`3`) | `0x44` | `16` | Queries hardware ID (`0` -> `0x7402`), revision (`1` -> `0x1000`), shader core mask (`2` -> `0x1`), and L2 mask (`4` -> `0x1`). Returns `EINVAL` for unknown parameter IDs. |
| `DRM_IOCTL_PANFROST_CREATE_BO` | Read/Write (`3`) | `0x42` | `24` | Allocates 4096-byte page-aligned physical DRAM, installs entries in the per-context Mali MMU page table, and returns a 32-bit GEM `handle` plus a 64-bit GPU virtual address (`offset`). Returns `ENOMEM` when RAM is exhausted. |
| `DRM_IOCTL_PANFROST_MMAP_BO` | Read/Write (`3`) | `0x43` | `16` | Translates a GEM `handle` into a synthetic file offset cookie accepted by `mmap(2)`. Returns `ENOENT` if the handle is invalid or closed. |
| `DRM_IOCTL_PANFROST_SUBMIT` | Write (`1`) | `0x40` | `40` | Enqueues a Bifrost job chain rooted at 64-bit GPU VA `job_chain_va` touching an array of `bo_handles`. Returns `EINVAL` on empty handle arrays or `EFAULT` on unreadable user pointers. |
| `DRM_IOCTL_PANFROST_WAIT_BO` | Write (`1`) | `0x41` | `16` | Blocks in kernel space until all GPU fences referencing `handle` signal completion or `timeout_ns` elapses (`ETIMEDOUT`). |
| `DRM_IOCTL_GEM_CLOSE` | Write (`1`) | `0x09` | `8` | Decrements the GEM reference count and frees MMU mappings and physical pages once all jobs complete. |

## 3.2 Dual Virtual Addressing: CPU `mmap` versus Mali MMU

Each 4096-byte physical page in unified LPDDR4 is accessed through two virtual address spaces simultaneously:

- **CPU Virtual Address (`cpu_ptr: *mut u8`):** Obtained via POSIX `mmap(NULL, aligned_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, render_fd, mmap_offset)`. Host code writes descriptor fields and reads completion status through this pointer.
- **GPU Virtual Address (`gpu_va: u64`):** Assigned by `DRM_IOCTL_PANFROST_CREATE_BO` inside the per-file-descriptor Mali MMU page table (for example, `0x2000000`).

Because the Mali GPU dereferences only GPU virtual addresses, every pointer embedded inside a hardware job descriptor (such as `MaliJobHeader::next_job` or `MaliWriteValueJob::address`) shall store `buffer.gpu_va()`, never a CPU pointer. Passing a CPU virtual address triggers an immediate `MMU_FAULT` (`0xC0` to `0xFF`) in hardware.

## 3.3 Bifrost v7 Hardware Job Descriptors

Every command accepted by the Mali-G52 Job Manager begins with a 32-byte `#[repr(C)]` `MaliJobHeader` matching Mesa's hardware XML specification (`src/panfrost/genxml/v7.xml`). Figure 3-2 maps every byte offset of both the base header and the 64-byte `MaliWriteValueJob`.

<figure>
<img src="figures/ch03_job_descriptor.svg" alt="Bit-exact memory layout of 32-byte MaliJobHeader and 64-byte MaliWriteValueJob Bifrost v7 descriptors"/>
</figure>

**Table 3-2. Bit layout of `MaliJobHeader::flags_and_index` (offset `0x10`).**

| Bit Range | Field Name | Value and Hardware Meaning |
| :--- | :--- | :--- |
| Bit `0` | `is_64b` | `1` selects 64-bit descriptor pointer mode (mandatory on Bifrost v7) |
| Bits `1..=7` | `job_type` | `1` = `NULL`, `2` = `WRITE_VALUE`, `7` = `COMPUTE` |
| Bits `8..=15` | Reserved / Barrier | `0` for standalone jobs; barrier bits serialize prior chain stages |
| Bits `16..=31` | `job_index` | 1-based unsigned index identifying the job within a multi-job chain |

### Progressive Hardware Verification (`examples/mali_probe.rs`)

Bare-metal GPU bring-up should proceed in three isolated stages so driver or ABI faults remain separate from shader compilation faults:

1. **Stage 1 (`JOB_TYPE_NULL = 1`):** `MaliDrmDevice::ping()` allocates one 4096-byte Buffer Object, writes a 32-byte `MaliJobHeader` with `write_volatile`, submits its `gpu_va()`, waits via `WAIT_BO`, and reads back `exception_status` with `read_volatile`. Observing `0x1` (`DONE`) verifies device permissions, `ioctl` ABI alignment, Mali MMU translation, Job Manager doorbell delivery, and GIC interrupt wakeups.
2. **Stage 2 (`JOB_TYPE_WRITE_VALUE = 2`):** `MaliDrmDevice::verify_gpu_memory_write()` allocates two separate Buffer Objects: `descriptor_bo` and `payload_bo`. Host code writes sentinel `0xDEAD_BEEF_CAFE_BABE` into `payload_bo`, populates a 64-byte `MaliWriteValueJob` targeting `payload_bo.gpu_va()` with `WRITE_TYPE_ZERO` (`3`), and submits both GEM handles. After `WAIT_BO` returns `0x1`, reading `0x0000000000000000` from `payload_bo` verifies multi-BO MMU residency and hardware writeback into unified LPDDR4.
3. **Stage 3 (`JOB_TYPE_COMPUTE = 7`):** Adds a Renderer State Descriptor, uniform pointers, and compiled Bifrost v7 machine-code clauses, generated automatically by Mesa's Panfrost compiler under `src/backend/linux_gles.rs`.

```rust
use ironwooda::{GpuError, MaliDrmDevice};

fn probe_mali_hardware() -> Result<(), GpuError> {
    let drm = MaliDrmDevice::open()?;
    let info = drm.info();
    println!("GPU: {} (id=0x{:04x}, cores={})", info.name(), info.gpu_prod_id, info.shader_cores());

    let ping_status = drm.ping()?;
    let overwritten = drm.verify_gpu_memory_write()?;
    assert_eq!(ping_status, 0x1);
    assert_eq!(overwritten, 0);
    Ok(())
}
```

## 3.4 Fault Decoding and the 500 ms Job-Slot Watchdog

When a hardware job fails to complete cleanly, the Mali Job Manager writes a non-`0x1` fault code into `exception_status` and records the offending address in `fault_pointer`. `GpuError::decode_mali_status(code)` maps each hardware code (`0x40` config fault, `0x48` AXI bus fault, `0x51` invalid Bifrost instruction, `0xC0..=0xFF` MMU page fault) into a structured diagnostic.

Mainline Linux `panfrost` enforces a **`500 ms` per-job timeout watchdog** on every active job slot (`JS0`, `JS1`, `JS2`). If a single unstriped dispatch exceeds `500 ms` (for example, an unoptimized `1024 x 1024` matrix multiplication on one Mali-G52 core), the kernel declares a GPU hang, aborts the slot, resets the Mali hardware block, and leaves output buffers incomplete or zeroed.

<div class="callout note">
<span class="label">Watchdog mitigation</span>

`src/runtime/device.rs` (`watchdog_stripe_rows`) partitions large Linux GLES matrix multiplications into `128`-row or `256`-row bands dispatched via a `ROW_OFFSET` uniform. Each band completes below `250 ms`, keeping `1024 x 1024` dispatches below the `500 ms` kernel watchdog limit with zero hardware resets.

</div>

<div class="callout summary">
<span class="label">Summary</span>

Mainline Linux `panfrost` exposes bare-metal ARM Mali hardware through six `ioctl(2)` contracts over `/dev/dri/renderD128`. Dual-mapped GEM Buffer Objects allow host code to write Bifrost v7 descriptors through CPU `mmap` pointers while passing 64-bit Mali MMU addresses to the Job Manager, and row-striped dispatches keep long single-core compute passes beneath the kernel's `500 ms` watchdog.

</div>
