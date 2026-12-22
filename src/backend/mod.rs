//! Multi-hardware compute backend registry (Linux DRM/GLES, macOS Metal 3, and Multi-Core CPU).

pub mod cpu;
#[cfg(target_os = "linux")]
pub mod linux_gles;
#[cfg(target_os = "macos")]
pub mod macos_metal;

use crate::core::{Grid, Uniform};
use crate::error::GpuError;

/// Active compute backend chosen by [`crate::Gpu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Headless Linux DRM/GBM/EGL/GLES 3.1 compute (Mali, Adreno, Intel, AMD, RPi, NVIDIA).
    LinuxGles,
    /// Native macOS Apple Metal 3 compute (Apple Silicon and Intel GPUs).
    MacosMetal,
    /// Portable multi-core CPU backend (`std::thread::scope`).
    Cpu,
}

impl BackendKind {
    /// Returns a concise human-readable name for this backend.
    pub const fn label(self) -> &'static str {
        match self {
            Self::LinuxGles => "Linux DRM/GLES Compute",
            Self::MacosMetal => "macOS Metal Compute",
            Self::Cpu => "Multi-Core CPU",
        }
    }
}

/// Hardware device capabilities reported by the active compute backend.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    /// Active backend kind.
    pub backend: BackendKind,
    /// Hardware renderer or processor name.
    pub name: String,
    /// Driver or runtime version string.
    pub driver: String,
    /// Maximum total threads permitted in a single workgroup.
    pub max_threads_per_group: u32,
    /// Hardware lockstep warp / SIMD-group width (`8` Mali Bifrost, `16` Valhall, `32` Metal/CUDA, `64` AMD).
    pub warp_size: u32,
}

/// Opaque list of backend buffer handles collected by [`crate::BufArgs`].
#[doc(hidden)]
pub struct BufList<'dev> {
    pub(crate) handles: Vec<&'dev RawBuffer>,
}

impl<'dev> BufList<'dev> {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            handles: Vec::with_capacity(capacity),
        }
    }

    pub(crate) fn push(&mut self, handle: &'dev RawBuffer) {
        self.handles.push(handle);
    }
}

/// Backend-specific device buffer storage handle.
#[derive(Debug)]
pub(crate) enum RawBuffer {
    #[cfg(target_os = "linux")]
    LinuxGles(u32),
    #[cfg(target_os = "macos")]
    MacosMetal(*mut std::ffi::c_void),
    Cpu(std::cell::RefCell<Vec<u8>>),
}

/// Backend-specific compiled compute kernel handle.
#[derive(Debug)]
pub(crate) enum RawKernel {
    #[cfg(target_os = "linux")]
    LinuxGles(u32),
    #[cfg(target_os = "macos")]
    MacosMetal {
        pipeline_state: *mut std::ffi::c_void,
        workgroup_size: (u32, u32, u32),
    },
    #[allow(dead_code)]
    Cpu,
}

/// Internal polymorphic backend enum dispatching to Linux GLES, macOS Metal, or CPU.
pub(crate) enum Backend {
    #[cfg(target_os = "linux")]
    LinuxGles(linux_gles::LinuxGlesBackend),
    #[cfg(target_os = "macos")]
    MacosMetal(macos_metal::MetalBackend),
    Cpu(cpu::CpuBackend),
}

impl Backend {
    /// Opens the fastest available hardware GPU, falling back cleanly to multi-core CPU.
    pub(crate) fn auto() -> Self {
        #[cfg(target_os = "linux")]
        if let Ok(device) = linux_gles::LinuxGlesBackend::open_auto() {
            return Self::LinuxGles(device);
        }
        #[cfg(target_os = "macos")]
        if let Ok(device) = macos_metal::MetalBackend::open() {
            return Self::MacosMetal(device);
        }
        Self::Cpu(cpu::CpuBackend::new())
    }

    /// Opens a hardware GPU explicitly, failing if no GPU driver is accessible.
    pub(crate) fn open_gpu() -> Result<Self, GpuError> {
        #[cfg(target_os = "linux")]
        {
            return Ok(Self::LinuxGles(linux_gles::LinuxGlesBackend::open_auto()?));
        }
        #[cfg(target_os = "macos")]
        {
            return Ok(Self::MacosMetal(macos_metal::MetalBackend::open()?));
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            Err(GpuError::UnsupportedPlatform(
                "no native GPU backend available on this operating system; use Gpu::cpu()",
            ))
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn open_drm_path(node_path: &str) -> Result<Self, GpuError> {
        Ok(Self::LinuxGles(linux_gles::LinuxGlesBackend::open_path(
            node_path,
        )?))
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn open_drm_path(_node_path: &str) -> Result<Self, GpuError> {
        Err(GpuError::UnsupportedPlatform(
            "DRM render nodes (/dev/dri/renderD*) are available only on Linux",
        ))
    }

    pub(crate) fn cpu() -> Self {
        Self::Cpu(cpu::CpuBackend::new())
    }

    pub(crate) fn info(&self) -> &DeviceInfo {
        match self {
            #[cfg(target_os = "linux")]
            Self::LinuxGles(backend) => backend.info(),
            #[cfg(target_os = "macos")]
            Self::MacosMetal(backend) => backend.info(),
            Self::Cpu(backend) => backend.info(),
        }
    }

    pub(crate) fn is_gpu(&self) -> bool {
        !matches!(self, Self::Cpu(_))
    }

    pub(crate) fn alloc_bytes(&self, initial_bytes: &[u8]) -> Result<RawBuffer, GpuError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::LinuxGles(backend) => backend.alloc_bytes(initial_bytes).map(RawBuffer::LinuxGles),
            #[cfg(target_os = "macos")]
            Self::MacosMetal(backend) => {
                backend.alloc_bytes(initial_bytes).map(RawBuffer::MacosMetal)
            }
            Self::Cpu(_) => Ok(RawBuffer::Cpu(std::cell::RefCell::new(
                initial_bytes.to_vec(),
            ))),
        }
    }

    pub(crate) fn alloc_zeroed(&self, byte_length: usize) -> Result<RawBuffer, GpuError> {
        match self {
            #[cfg(target_os = "linux")]
            Self::LinuxGles(backend) => backend.alloc_zeroed(byte_length).map(RawBuffer::LinuxGles),
            #[cfg(target_os = "macos")]
            Self::MacosMetal(backend) => {
                backend.alloc_zeroed(byte_length).map(RawBuffer::MacosMetal)
            }
            Self::Cpu(_) => Ok(RawBuffer::Cpu(std::cell::RefCell::new(vec![
                0u8;
                byte_length
            ]))),
        }
    }

    pub(crate) fn read_bytes(
        &self,
        buffer: &RawBuffer,
        byte_length: usize,
    ) -> Result<Vec<u8>, GpuError> {
        match (self, buffer) {
            #[cfg(target_os = "linux")]
            (Self::LinuxGles(backend), RawBuffer::LinuxGles(buffer_id)) => {
                backend.read_bytes(*buffer_id, byte_length)
            }
            #[cfg(target_os = "macos")]
            (Self::MacosMetal(backend), RawBuffer::MacosMetal(buffer_ptr)) => {
                backend.read_bytes(*buffer_ptr, byte_length)
            }
            (Self::Cpu(_), RawBuffer::Cpu(storage)) => Ok(storage.borrow().clone()),
            _ => Err(GpuError::Runtime(
                "buffer does not belong to this backend".into(),
            )),
        }
    }

    pub(crate) fn drop_buffer(&self, buffer: &mut RawBuffer) {
        match (self, buffer) {
            #[cfg(target_os = "linux")]
            (Self::LinuxGles(backend), RawBuffer::LinuxGles(buffer_id)) => {
                backend.drop_buffer(*buffer_id)
            }
            #[cfg(target_os = "macos")]
            (Self::MacosMetal(backend), RawBuffer::MacosMetal(buffer_ptr)) => {
                backend.drop_buffer(*buffer_ptr)
            }
            _ => {}
        }
    }

    pub(crate) fn compile_raw(
        &self,
        glsl_source: &str,
        msl_source: &str,
        workgroup_size: (u32, u32, u32),
    ) -> Result<RawKernel, GpuError> {
        let _ = (glsl_source, msl_source, workgroup_size);
        match self {
            #[cfg(target_os = "linux")]
            Self::LinuxGles(backend) => backend.compile_glsl(glsl_source).map(RawKernel::LinuxGles),
            #[cfg(target_os = "macos")]
            Self::MacosMetal(backend) => Ok(RawKernel::MacosMetal {
                pipeline_state: backend.compile_msl(msl_source)?,
                workgroup_size,
            }),
            Self::Cpu(_) => Err(GpuError::UnsupportedPlatform(
                "custom GPU shader compilation requires a GPU backend",
            )),
        }
    }

    pub(crate) fn drop_kernel(&self, kernel: &mut RawKernel) {
        match (self, kernel) {
            #[cfg(target_os = "linux")]
            (Self::LinuxGles(backend), RawKernel::LinuxGles(program_id)) => {
                backend.drop_program(*program_id)
            }
            #[cfg(target_os = "macos")]
            (Self::MacosMetal(backend), RawKernel::MacosMetal { pipeline_state, .. }) => {
                backend.drop_pipeline(*pipeline_state)
            }
            _ => {}
        }
    }

    pub(crate) fn dispatch(
        &self,
        kernel: &RawKernel,
        grid: Grid,
        buffers: &[&RawBuffer],
        uniforms: &[Uniform],
        sync_after: bool,
    ) -> Result<(), GpuError> {
        let _ = (kernel, grid, buffers, uniforms, sync_after);
        match (self, kernel) {
            #[cfg(target_os = "linux")]
            (Self::LinuxGles(backend), RawKernel::LinuxGles(program_id)) => {
                let buffer_ids = extract_gles_ids(buffers)?;
                backend.dispatch(*program_id, grid, &buffer_ids, uniforms);
                if sync_after {
                    backend.sync();
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            (
                Self::MacosMetal(backend),
                RawKernel::MacosMetal {
                    pipeline_state,
                    workgroup_size,
                },
            ) => {
                let buffer_ptrs = extract_metal_ptrs(buffers)?;
                backend.dispatch(*pipeline_state, grid, *workgroup_size, &buffer_ptrs, uniforms)
            }
            (Self::Cpu(_), _) => Err(GpuError::UnsupportedPlatform(
                "shader dispatch requires a GPU backend",
            )),
            _ => Err(GpuError::Runtime("mismatched kernel backend".into())),
        }
    }

    pub(crate) fn sync(&self) {
        match self {
            #[cfg(target_os = "linux")]
            Self::LinuxGles(backend) => backend.sync(),
            #[cfg(target_os = "macos")]
            Self::MacosMetal(_) => {}
            Self::Cpu(_) => {}
        }
    }
}

#[cfg(target_os = "linux")]
fn extract_gles_ids(buffers: &[&RawBuffer]) -> Result<Vec<u32>, GpuError> {
    let mut ids = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        match buffer {
            RawBuffer::LinuxGles(buffer_id) => ids.push(*buffer_id),
            _ => return Err(GpuError::Runtime("mismatched buffer backend".into())),
        }
    }
    Ok(ids)
}

#[cfg(target_os = "macos")]
fn extract_metal_ptrs(buffers: &[&RawBuffer]) -> Result<Vec<*mut std::ffi::c_void>, GpuError> {
    let mut ptrs = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        match buffer {
            RawBuffer::MacosMetal(ptr) => ptrs.push(*ptr),
            _ => return Err(GpuError::Runtime("mismatched buffer backend".into())),
        }
    }
    Ok(ptrs)
}
