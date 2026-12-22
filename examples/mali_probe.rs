//! Hardware capability probe inspecting both execution layers of [`ironwooda`]:
//!
//! 1. **Portable Compute Backend ([`ironwooda::Gpu`]):** Reports the active Linux DRM/GLES,
//!    macOS Metal 3, or multi-core host CPU device along with workgroup and warp limits.
//! 2. **Direct Linux `panfrost` DRM Layer ([`MaliDrmDevice`]):** When running on an ARM Mali
//!    board such as the Orange Pi 3B, opens `/dev/dri/renderD128` directly via raw `ioctl(2)`
//!    calls, queries hardware registers, submits a `NULL` ping job, and verifies a GPU-initiated
//!    `WRITE_VALUE` memory write into an `mmap(2)`-ed GEM buffer object.

use ironwooda::{GpuError, MaliDrmDevice, gpu};

fn main() -> Result<(), GpuError> {
    // -------------------------------------------------------------------------
    // Layer 1: Portable Compute Backend
    // -------------------------------------------------------------------------
    // Automatically discovers the fastest available GPU driver on the current OS
    // without requiring a display server or windowing environment.
    println!("=== Layer 1: Portable Compute Backend ===");

    let device = gpu()?;
    let info = device.info();

    println!("Backend        : {}", info.backend.label());
    println!("Device         : {}", info.name);
    println!("Driver         : {}", info.driver);
    println!("Max WG threads : {}", info.max_threads_per_group);
    println!("Warp width     : {} lanes", info.warp_size);

    // -------------------------------------------------------------------------
    // Layer 2: Bare-Metal Linux panfrost DRM (/dev/dri/renderD128)
    // -------------------------------------------------------------------------
    // Talks straight to the Linux kernel `panfrost` driver using raw `ioctl(2)`
    // and Bifrost v7 64-byte job descriptors. Skips cleanly on non-Mali hosts.
    println!("\n=== Layer 2: Bare-Metal Linux panfrost DRM (/dev/dri/renderD128) ===");

    match MaliDrmDevice::open() {
        Ok(drm) => {
            let mali = drm.info();

            println!("Device         : {}", mali.name());
            println!("GPU_PROD_ID    : 0x{:04x}", mali.gpu_prod_id);
            println!("GPU_REVISION   : 0x{:04x}", mali.gpu_revision);
            println!(
                "SHADER_PRESENT : 0x{:x} ({} core)",
                mali.shader_present,
                mali.shader_cores()
            );
            println!("L2_PRESENT     : 0x{:x}", mali.l2_present);

            // Submit a minimal NULL job descriptor and verify the hardware writes
            // `0x1` (DONE) into the descriptor's `exception_status` word.
            let ping_status = drm.ping()?;
            println!("NULL job ping  : 0x{:x} (DONE)", ping_status);

            // Allocate a GEM buffer initialized to `0xdeadbeefcafebabe`, submit a
            // hardware `WRITE_VALUE` job targeting its GPU virtual address, and
            // confirm the Mali Job Manager zeroed the word in shared DRAM.
            let after_write = drm.verify_gpu_memory_write()?;
            println!(
                "WRITE_VALUE BO : 0xdeadbeefcafebabe -> 0x{:016x} (verified GPU write)",
                after_write
            );
        }
        Err(err) => {
            // Expected on macOS or non-Mali Linux machines where `/dev/dri/renderD128`
            // is not backed by the `panfrost` driver.
            println!("Skipped ({err})");
        }
    }

    Ok(())
}
