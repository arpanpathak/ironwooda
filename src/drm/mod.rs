//! Bare-metal Linux `panfrost` Direct Rendering Manager (`DRM`) hardware driver.
//!
//! Communicates directly with `/dev/dri/renderD128` via Linux `ioctl(2)` and `mmap(2)`
//! for hardware introspection, dual-mapped GEM Buffer Objects, and Bifrost v7 Job Manager
//! descriptor submission.

pub mod descriptors;
pub mod panfrost;

pub use descriptors::{MaliInfo, MaliJobHeader, MaliWriteValueJob};
#[cfg(target_os = "linux")]
pub use panfrost::MaliBuffer;
pub use panfrost::MaliDrmDevice;
