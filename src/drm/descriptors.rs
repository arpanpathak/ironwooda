//! ARM Mali Bifrost v7 hardware identification and Job Manager binary descriptors.

/// Hardware identification and topology reported by Linux `panfrost`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaliInfo {
    /// Mali GPU product identifier (for example, `0x7402` for Mali-G52 2EE r1p0).
    pub gpu_prod_id: u64,
    /// Mali GPU revision register (`major << 12 | minor << 4 | status`).
    pub gpu_revision: u64,
    /// Bitmask of powered shader cores (`0x1` on RK3566 single-core Mali-G52 2EE).
    pub shader_present: u64,
    /// Bitmask of L2 cache slices (`0x1` on RK3566).
    pub l2_present: u64,
}

impl MaliInfo {
    /// Lockstep warp width for ARM Mali Bifrost GPUs (`8` threads per warp).
    pub const WARP_SIZE: u32 = 8;

    /// Returns a human-readable GPU architecture name for known Mali product IDs.
    pub const fn name(&self) -> &'static str {
        match self.gpu_prod_id {
            0x7212 => "ARM Mali-G52",
            0x7402 => "ARM Mali-G52 2EE (Bifrost v7)",
            0x7093 => "ARM Mali-G31",
            0x9093 => "ARM Mali-G57 (Valhall)",
            _ => "ARM Mali GPU",
        }
    }

    /// Returns the count of enabled shader cores from `shader_present`.
    pub const fn shader_cores(&self) -> u32 {
        self.shader_present.count_ones()
    }
}

/// Bifrost v7 32-byte hardware job header shared by all Mali Job Manager descriptors.
///
/// Binary layout matches Mesa `src/panfrost/genxml/v7.xml` (`JOB_HEADER`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MaliJobHeader {
    /// Initialized to `0` by CPU; hardware writes `0x1` (`DONE`) or a fault code on exit.
    pub exception_status: u32,
    /// Set by hardware when a multi-task job faults mid-execution.
    pub first_incomplete_task: u32,
    /// Faulting 64-bit GPU virtual address recorded on MMU or bus errors.
    pub fault_pointer: u64,
    /// Bitfield: bit `0` = `is_64b`, bits `1..=7` = `job_type`, bits `16..=31` = `job_index`.
    pub flags_and_index: u32,
    /// Optional 1-based dependency job indices within the same job chain.
    pub dependencies: u32,
    /// 64-bit GPU virtual address of the next job descriptor (`0` ends the chain).
    pub next_job: u64,
}

impl MaliJobHeader {
    /// Job Manager `NULL` synchronization job (`job_type = 1`).
    pub const JOB_TYPE_NULL: u32 = 1;
    /// Job Manager `WRITE_VALUE` direct memory write job (`job_type = 2`).
    pub const JOB_TYPE_WRITE_VALUE: u32 = 2;
    /// Job Manager `COMPUTE` shader dispatch job (`job_type = 7`).
    pub const JOB_TYPE_COMPUTE: u32 = 7;

    /// Packs a 64-bit Bifrost v7 job header for `job_type` and 1-based `job_index`.
    pub const fn new(job_type: u32, job_index: u16) -> Self {
        Self {
            exception_status: 0,
            first_incomplete_task: 0,
            fault_pointer: 0,
            flags_and_index: 1 | ((job_type & 0x7f) << 1) | ((job_index as u32) << 16),
            dependencies: 0,
            next_job: 0,
        }
    }
}

/// Bifrost v7 `WRITE_VALUE` hardware job descriptor (64 bytes total).
///
/// Directs the Mali Job Manager to write a 64-bit value to `address` in GPU virtual memory
/// without invoking a shader core.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MaliWriteValueJob {
    /// Standard 32-byte Bifrost job header (`job_type = 2`).
    pub header: MaliJobHeader,
    /// Destination 64-bit GPU virtual address.
    pub address: u64,
    /// Write mode (`2` = hardware timestamp, `3` = zero).
    pub write_type: u32,
    /// Reserved alignment padding.
    pub pad: u32,
    /// Immediate payload for immediate write modes.
    pub immediate_value: u64,
    /// Reserved alignment padding.
    pub pad2: u64,
}

impl MaliWriteValueJob {
    /// Writes the hardware system timestamp (zero when timestamp gating is enabled).
    pub const WRITE_TYPE_TIMESTAMP: u32 = 2;
    /// Writes `0u64` directly to the destination GPU virtual address.
    pub const WRITE_TYPE_ZERO: u32 = 3;
}
