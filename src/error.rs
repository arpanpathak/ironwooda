//! Unified error types and ARM Mali hardware fault decoding.
//!
//! Every fallible operation in `ironwooda` returns `Result<T, GpuError>`. Library code
//! never panics on driver failures, invalid matrix dimensions, shader syntax errors,
//! or missing hardware devices.

use std::fmt;
use std::io;

/// Unified error type returned by all `ironwooda` runtime, compiler, and driver calls.
///
/// Callers can propagate errors uniformly with the `?` operator and inspect specific
/// hardware or compiler diagnostics through the variants below.
#[derive(Debug)]
pub enum GpuError {
    /// Operating system I/O, `ioctl(2)`, or `mmap(2)` failure carrying the kernel `errno`.
    Io(io::Error),
    /// Buffer length, matrix shape, or launch grid dimension was zero, misaligned, or incompatible.
    InvalidGeometry(&'static str),
    /// ARM Mali Job Manager reported a non-DONE (`!= 0x1`) hardware exception status word.
    HardwareFault(u32),
    /// GPU runtime initialization, memory mapping, or command dispatch failed.
    Runtime(String),
    /// Compute shader compilation or pipeline linking failed, carrying the driver compiler log.
    ShaderCompile(String),
    /// The requested hardware backend is not supported on the current host operating system.
    UnsupportedPlatform(&'static str),
}

impl GpuError {
    /// Translates an ARM Mali Bifrost Job Manager `exception_status` word into a diagnostic message.
    ///
    /// Status codes are written by the GPU hardware directly into byte offset `0x00` of a
    /// [`crate::MaliJobHeader`] upon job completion or fault.
    ///
    /// Reference: Linux `drivers/gpu/drm/panfrost/panfrost_job.c` and Mesa `src/panfrost/genxml/v7.xml`.
    pub const fn decode_mali_status(status_code: u32) -> &'static str {
        match status_code {
            0x00 => "NOT_STARTED (job never reached a hardware job slot)",
            0x01 => "DONE (completed without error)",
            0x02 => "INTERRUPTED (preempted by kernel scheduler)",
            0x03 => "STOPPED (soft-stopped by driver)",
            0x04 => "TERMINATED (hard-terminated by driver)",
            0x08 => "ACTIVE (currently executing on shader core)",
            0x40 => "JOB_CONFIG_FAULT (invalid job descriptor fields)",
            0x41 => "JOB_POWER_FAULT (shader core power domain unavailable)",
            0x42 => "JOB_READ_FAULT (bus error reading job descriptor)",
            0x43 => "JOB_WRITE_FAULT (bus error writing status or output)",
            0x44 => "JOB_AFFINITY_FAULT (no enabled core matches affinity mask)",
            0x48 => "JOB_BUS_FAULT (AXI interconnect bus error)",
            0x50 => "INSTR_INVALID_PC (shader program counter out of range)",
            0x51 => "INSTR_INVALID_ENC (malformed Bifrost instruction encoding)",
            0x58 => "DATA_INVALID_FAULT (invalid memory operand)",
            0xC0..=0xFF => "MMU_FAULT (GPU virtual address translation or permission fault)",
            _ => "UNKNOWN_HARDWARE_STATUS (inspect dmesg for panfrost fault details)",
        }
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(io_error) => write!(formatter, "system I/O error: {io_error}"),
            Self::InvalidGeometry(reason) => write!(formatter, "invalid geometry: {reason}"),
            Self::HardwareFault(status_code) => write!(
                formatter,
                "Mali hardware fault 0x{status_code:02x}: {}",
                Self::decode_mali_status(*status_code)
            ),
            Self::Runtime(message) => write!(formatter, "GPU runtime error: {message}"),
            Self::ShaderCompile(compiler_log) => {
                write!(formatter, "GPU shader compilation failed:\n{compiler_log}")
            }
            Self::UnsupportedPlatform(reason) => {
                write!(formatter, "unsupported platform: {reason}")
            }
        }
    }
}

impl std::error::Error for GpuError {}

impl From<io::Error> for GpuError {
    fn from(io_error: io::Error) -> Self {
        Self::Io(io_error)
    }
}
