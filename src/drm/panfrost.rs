//! Linux `panfrost` DRM `ioctl(2)` and dual-mapped GEM Buffer Object implementation.

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::fs::{File, OpenOptions};
    use std::io::Error;
    use std::os::fd::{AsRawFd, RawFd};
    use std::ptr::{null_mut, read_volatile, write_volatile};

    use crate::drm::descriptors::{MaliInfo, MaliJobHeader, MaliWriteValueJob};
    use crate::error::GpuError;

    const DRM_IOCTL_BASE: usize = b'd' as usize;
    const DRM_COMMAND_BASE: usize = 0x40;
    const PROT_READ_WRITE: i32 = 3;
    const MAP_SHARED: i32 = 1;

    const fn encode_ioctl(direction: usize, command: usize, struct_bytes: usize) -> usize {
        (direction << 30) | (struct_bytes << 16) | (DRM_IOCTL_BASE << 8) | command
    }

    const DRM_IOCTL_GEM_CLOSE: usize = encode_ioctl(1, 0x09, 8);
    const IOCTL_SUBMIT: usize = encode_ioctl(1, DRM_COMMAND_BASE, 40);
    const IOCTL_WAIT_BO: usize = encode_ioctl(1, DRM_COMMAND_BASE + 0x01, 16);
    const IOCTL_CREATE_BO: usize = encode_ioctl(3, DRM_COMMAND_BASE + 0x02, 24);
    const IOCTL_MMAP_BO: usize = encode_ioctl(3, DRM_COMMAND_BASE + 0x03, 16);
    const IOCTL_GET_PARAM: usize = encode_ioctl(3, DRM_COMMAND_BASE + 0x04, 16);

    const PARAM_GPU_PROD_ID: u32 = 0;
    const PARAM_GPU_REVISION: u32 = 1;
    const PARAM_SHADER_PRESENT: u32 = 2;
    const PARAM_L2_PRESENT: u32 = 4;

    #[repr(C)]
    struct GemCloseRequest {
        handle: u32,
        pad: u32,
    }

    #[repr(C)]
    struct GetParamRequest {
        param: u32,
        pad: u32,
        value: u64,
    }

    #[repr(C)]
    struct CreateBoRequest {
        size: u32,
        flags: u32,
        handle: u32,
        pad: u32,
        offset: u64,
    }

    #[repr(C)]
    struct MmapBoRequest {
        handle: u32,
        flags: u32,
        offset: u64,
    }

    #[repr(C)]
    struct SubmitRequest {
        job_chain_va: u64,
        in_syncs: u64,
        in_sync_count: u32,
        out_sync: u32,
        bo_handles: u64,
        bo_handle_count: u32,
        requirements: u32,
    }

    #[repr(C)]
    struct WaitBoRequest {
        handle: u32,
        pad: u32,
        timeout_ns: i64,
    }

    unsafe extern "C" {
        fn ioctl(fd: i32, request: usize, ...) -> i32;
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }

    fn check_ioctl(return_code: i32) -> Result<(), GpuError> {
        if return_code == 0 {
            Ok(())
        } else {
            Err(GpuError::Io(Error::last_os_error()))
        }
    }

    fn close_gem_handle(render_fd: RawFd, gem_handle: u32) {
        let mut request = GemCloseRequest {
            handle: gem_handle,
            pad: 0,
        };
        // SAFETY: `gem_handle` is a valid GEM handle owned by `render_fd`.
        unsafe {
            let _ = ioctl(render_fd, DRM_IOCTL_GEM_CLOSE, &mut request);
        }
    }

    /// Dual-mapped CPU/GPU Buffer Object managed by the Linux `panfrost` GEM allocator.
    ///
    /// Automatically unmaps CPU virtual memory (`munmap`) and closes the GEM handle
    /// (`DRM_IOCTL_GEM_CLOSE`) when dropped.
    pub struct MaliBuffer {
        render_fd: RawFd,
        gem_handle: u32,
        gpu_va: u64,
        cpu_ptr: *mut u8,
        byte_size: usize,
    }

    impl MaliBuffer {
        /// Returns the kernel GEM handle required by `DRM_IOCTL_PANFROST_SUBMIT`.
        pub const fn handle(&self) -> u32 {
            self.gem_handle
        }

        /// Returns the 64-bit GPU virtual address mapped in the Mali MMU page tables.
        pub const fn gpu_va(&self) -> u64 {
            self.gpu_va
        }

        /// Returns the raw CPU pointer into unified physical DRAM pages.
        pub const fn as_ptr(&self) -> *mut u8 {
            self.cpu_ptr
        }

        /// Returns the page-aligned allocation size in bytes.
        pub const fn size(&self) -> usize {
            self.byte_size
        }
    }

    impl Drop for MaliBuffer {
        fn drop(&mut self) {
            // SAFETY: `cpu_ptr` was returned by `mmap(2)` with length `byte_size`
            // and is unmapped once before closing the underlying GEM handle.
            unsafe {
                let _ = munmap(self.cpu_ptr, self.byte_size);
            }
            close_gem_handle(self.render_fd, self.gem_handle);
        }
    }

    /// Direct handle to `/dev/dri/renderD128` managed by the mainline Linux `panfrost` driver.
    pub struct MaliDrmDevice {
        render_file: File,
        info: MaliInfo,
    }

    impl MaliDrmDevice {
        /// Opens `/dev/dri/renderD128` and queries Mali hardware identity registers.
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::Io`] if `/dev/dri/renderD128` cannot be opened or queried.
        pub fn open() -> Result<Self, GpuError> {
            Self::open_path("/dev/dri/renderD128")
        }

        /// Opens an explicit DRM render node path and queries `panfrost` hardware parameters.
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::Io`] on permission or `ioctl` failure.
        pub fn open_path(node_path: &str) -> Result<Self, GpuError> {
            let render_file = OpenOptions::new().read(true).write(true).open(node_path)?;
            let render_fd = render_file.as_raw_fd();

            let info = MaliInfo {
                gpu_prod_id: query_hardware_param(render_fd, PARAM_GPU_PROD_ID)?,
                gpu_revision: query_hardware_param(render_fd, PARAM_GPU_REVISION)?,
                shader_present: query_hardware_param(render_fd, PARAM_SHADER_PRESENT)?,
                l2_present: query_hardware_param(render_fd, PARAM_L2_PRESENT)?,
            };

            Ok(Self { render_file, info })
        }

        /// Returns the cached hardware identification and core topology.
        pub const fn info(&self) -> MaliInfo {
            self.info
        }

        /// Allocates a page-aligned Buffer Object visible simultaneously to CPU and Mali GPU.
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::InvalidGeometry`] if `requested_bytes == 0` or overflows `u32`,
        /// or [`GpuError::Io`] if GEM creation or `mmap(2)` fails.
        pub fn alloc(&self, requested_bytes: usize) -> Result<MaliBuffer, GpuError> {
            if requested_bytes == 0 {
                return Err(GpuError::InvalidGeometry("BO size must be non-zero"));
            }
            let aligned_bytes = (requested_bytes + 4095) & !4095;
            let size_u32 = u32::try_from(aligned_bytes)
                .map_err(|_| GpuError::InvalidGeometry("BO size exceeds u32::MAX"))?;

            let render_fd = self.render_file.as_raw_fd();
            let mut create_req = CreateBoRequest {
                size: size_u32,
                flags: 0,
                handle: 0,
                pad: 0,
                offset: 0,
            };
            // SAFETY: `create_req` matches `struct drm_panfrost_create_bo` in `panfrost_drm.h`.
            unsafe { check_ioctl(ioctl(render_fd, IOCTL_CREATE_BO, &mut create_req))? };

            let mut mmap_req = MmapBoRequest {
                handle: create_req.handle,
                flags: 0,
                offset: 0,
            };
            // SAFETY: `mmap_req` references the live GEM handle created above.
            if let Err(error) = unsafe { check_ioctl(ioctl(render_fd, IOCTL_MMAP_BO, &mut mmap_req)) }
            {
                close_gem_handle(render_fd, create_req.handle);
                return Err(error);
            }

            // SAFETY: `mmap_req.offset` is the synthetic mmap cookie returned by `MMAP_BO`.
            let cpu_ptr = unsafe {
                mmap(
                    null_mut(),
                    aligned_bytes,
                    PROT_READ_WRITE,
                    MAP_SHARED,
                    render_fd,
                    mmap_req.offset as i64,
                )
            };
            if cpu_ptr as usize == usize::MAX {
                let io_error = Error::last_os_error();
                close_gem_handle(render_fd, create_req.handle);
                return Err(GpuError::Io(io_error));
            }

            Ok(MaliBuffer {
                render_fd,
                gem_handle: create_req.handle,
                gpu_va: create_req.offset,
                cpu_ptr,
                byte_size: aligned_bytes,
            })
        }

        /// Submits a Bifrost job chain rooted at `job_chain_va` and blocks until completion.
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::InvalidGeometry`] if `bo_handles` is empty, or [`GpuError::Io`]
        /// if `SUBMIT` or `WAIT_BO` fails.
        pub fn submit_and_wait(
            &self,
            job_chain_va: u64,
            bo_handles: &[u32],
        ) -> Result<(), GpuError> {
            if bo_handles.is_empty() {
                return Err(GpuError::InvalidGeometry(
                    "submit requires at least one Buffer Object handle",
                ));
            }
            let render_fd = self.render_file.as_raw_fd();
            let mut submit_req = SubmitRequest {
                job_chain_va,
                in_syncs: 0,
                in_sync_count: 0,
                out_sync: 0,
                bo_handles: bo_handles.as_ptr() as u64,
                bo_handle_count: bo_handles.len() as u32,
                requirements: 0,
            };
            // SAFETY: `bo_handles` stays valid for the duration of the `ioctl` call.
            unsafe { check_ioctl(ioctl(render_fd, IOCTL_SUBMIT, &mut submit_req))? };

            let mut wait_req = WaitBoRequest {
                handle: bo_handles[0],
                pad: 0,
                timeout_ns: i64::MAX,
            };
            // SAFETY: `bo_handles[0]` is a valid GEM handle submitted above.
            unsafe { check_ioctl(ioctl(render_fd, IOCTL_WAIT_BO, &mut wait_req))? };
            Ok(())
        }

        /// Submits a 32-byte Bifrost `NULL` job and verifies hardware returns `DONE` (`0x1`).
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::HardwareFault`] if the Job Manager reports a non-`0x1` status.
        pub fn ping(&self) -> Result<u32, GpuError> {
            let descriptor_bo = self.alloc(4096)?;
            let header_ptr = descriptor_bo.as_ptr() as *mut MaliJobHeader;

            // SAFETY: `descriptor_bo` is 4096-byte page-aligned writable memory.
            unsafe {
                write_volatile(header_ptr, MaliJobHeader::new(MaliJobHeader::JOB_TYPE_NULL, 1));
            }

            self.submit_and_wait(descriptor_bo.gpu_va(), &[descriptor_bo.handle()])?;

            // SAFETY: `WAIT_BO` guarantees hardware status write visibility.
            let hardware_status = unsafe { read_volatile(&(*header_ptr).exception_status) };
            if hardware_status != 0x1 {
                return Err(GpuError::HardwareFault(hardware_status));
            }
            Ok(hardware_status)
        }

        /// Submits a `WRITE_VALUE` job to verify multi-BO GPU memory writes.
        ///
        /// Pre-fills a target Buffer Object with `0xDEAD_BEEF_CAFE_BABE`, instructs the
        /// Mali Job Manager to overwrite it with `0`, and returns the resulting `u64` value.
        ///
        /// # Errors
        ///
        /// Returns [`GpuError::HardwareFault`] if the Job Manager reports a non-`0x1` status.
        pub fn verify_gpu_memory_write(&self) -> Result<u64, GpuError> {
            let descriptor_bo = self.alloc(4096)?;
            let payload_bo = self.alloc(4096)?;

            let payload_ptr = payload_bo.as_ptr() as *mut u64;
            let job_ptr = descriptor_bo.as_ptr() as *mut MaliWriteValueJob;

            // SAFETY: Both Buffer Objects are 4096-byte page-aligned writable mappings.
            unsafe {
                write_volatile(payload_ptr, 0xDEAD_BEEF_CAFE_BABE);
                write_volatile(
                    job_ptr,
                    MaliWriteValueJob {
                        header: MaliJobHeader::new(MaliJobHeader::JOB_TYPE_WRITE_VALUE, 1),
                        address: payload_bo.gpu_va(),
                        write_type: MaliWriteValueJob::WRITE_TYPE_ZERO,
                        pad: 0,
                        immediate_value: 0,
                        pad2: 0,
                    },
                );
            }

            self.submit_and_wait(
                descriptor_bo.gpu_va(),
                &[descriptor_bo.handle(), payload_bo.handle()],
            )?;

            // SAFETY: `WAIT_BO` guarantees Job Manager write visibility.
            let hardware_status = unsafe { read_volatile(&(*job_ptr).header.exception_status) };
            if hardware_status != 0x1 {
                return Err(GpuError::HardwareFault(hardware_status));
            }
            Ok(unsafe { read_volatile(payload_ptr) })
        }
    }

    fn query_hardware_param(render_fd: RawFd, param_id: u32) -> Result<u64, GpuError> {
        let mut request = GetParamRequest {
            param: param_id,
            pad: 0,
            value: 0,
        };
        // SAFETY: `request` matches `struct drm_panfrost_get_param` in `panfrost_drm.h`.
        unsafe { check_ioctl(ioctl(render_fd, IOCTL_GET_PARAM, &mut request))? };
        Ok(request.value)
    }
}

#[cfg(not(target_os = "linux"))]
mod stub_impl {
    use crate::drm::descriptors::MaliInfo;
    use crate::error::GpuError;

    /// Non-Linux stub for [`MaliDrmDevice`].
    pub struct MaliDrmDevice;

    impl MaliDrmDevice {
        /// Always returns [`GpuError::UnsupportedPlatform`] on non-Linux hosts.
        pub fn open() -> Result<Self, GpuError> {
            Err(GpuError::UnsupportedPlatform(
                "panfrost DRM driver requires Linux with /dev/dri/renderD128",
            ))
        }

        /// Returns placeholder hardware metadata on non-Linux hosts.
        pub const fn info(&self) -> MaliInfo {
            MaliInfo {
                gpu_prod_id: 0,
                gpu_revision: 0,
                shader_present: 0,
                l2_present: 0,
            }
        }

        /// Always returns [`GpuError::UnsupportedPlatform`] on non-Linux hosts.
        pub fn ping(&self) -> Result<u32, GpuError> {
            Err(GpuError::UnsupportedPlatform(
                "panfrost DRM driver requires Linux",
            ))
        }

        /// Always returns [`GpuError::UnsupportedPlatform`] on non-Linux hosts.
        pub fn verify_gpu_memory_write(&self) -> Result<u64, GpuError> {
            Err(GpuError::UnsupportedPlatform(
                "panfrost DRM driver requires Linux",
            ))
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{MaliBuffer, MaliDrmDevice};

#[cfg(not(target_os = "linux"))]
pub use stub_impl::MaliDrmDevice;
