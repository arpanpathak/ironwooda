//! Three-dimensional launch geometry (`Dim3` and `Grid`).
//!
//! GPU dispatches partition work into independent workgroups (`blocks`), each executing
//! a fixed tile of cooperating threads (`threads`). Separating grid and workgroup extents
//! allows a single kernel to scale across embedded Mali shader cores and wide desktop GPUs.

use crate::error::GpuError;

/// Three-dimensional extent for thread blocks and launch grids.
///
/// Supports conversions from `u32`, `(u32, u32)`, and `(u32, u32, u32)`:
///
/// ```
/// use ironwooda::Dim3;
///
/// assert_eq!(Dim3::from(64), Dim3::new(64, 1, 1));
/// assert_eq!(Dim3::from((8, 8)), Dim3::new(8, 8, 1));
/// assert_eq!(Dim3::from((4, 4, 2)), Dim3::new(4, 4, 2));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dim3 {
    /// Extent along the X axis (fastest-varying lane dimension for coalesced memory loads).
    pub x: u32,
    /// Extent along the Y axis.
    pub y: u32,
    /// Extent along the Z axis.
    pub z: u32,
}

impl Dim3 {
    /// Constructs a 3D extent `(x, y, z)`.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Returns the total product `x * y * z` using saturating multiplication.
    pub const fn total(self) -> usize {
        (self.x as usize)
            .saturating_mul(self.y as usize)
            .saturating_mul(self.z as usize)
    }

    /// Returns `true` when all three extents are strictly positive.
    pub const fn is_valid(self) -> bool {
        self.x > 0 && self.y > 0 && self.z > 0
    }
}

impl From<u32> for Dim3 {
    fn from(width: u32) -> Self {
        Self {
            x: width,
            y: 1,
            z: 1,
        }
    }
}

impl From<(u32, u32)> for Dim3 {
    fn from((width, height): (u32, u32)) -> Self {
        Self {
            x: width,
            y: height,
            z: 1,
        }
    }
}

impl From<(u32, u32, u32)> for Dim3 {
    fn from((width, height, depth): (u32, u32, u32)) -> Self {
        Self {
            x: width,
            y: height,
            z: depth,
        }
    }
}

/// Complete GPU dispatch geometry: workgroup count (`blocks`) and threads per workgroup (`threads`).
///
/// Workgroup sizes that are multiples of 32 (for example, `64` or `8 x 8`) align evenly
/// with 8-wide (Mali Bifrost), 16-wide (Mali Valhall and Immortalis), 32-wide (Metal and CUDA),
/// and 64-wide (AMD RDNA) lockstep execution units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// Number of independent workgroups in the dispatch.
    pub blocks: Dim3,
    /// Number of threads executing inside each workgroup.
    pub threads: Dim3,
}

impl Grid {
    /// Constructs a validated 3D launch grid from explicit block and thread extents.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if any dimension in `blocks` or `threads` is zero.
    pub fn new(blocks: impl Into<Dim3>, threads: impl Into<Dim3>) -> Result<Self, GpuError> {
        let block_extents = blocks.into();
        let thread_extents = threads.into();
        if !block_extents.is_valid() || !thread_extents.is_valid() {
            return Err(GpuError::InvalidGeometry(
                "all grid and block dimensions must be non-zero",
            ));
        }
        Ok(Self {
            blocks: block_extents,
            threads: thread_extents,
        })
    }

    /// Builds a 1D launch grid covering at least `element_count` threads.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `element_count == 0`, `threads_per_block == 0`,
    /// or the resulting block count exceeds `u32::MAX`.
    pub fn fit(element_count: usize, threads_per_block: u32) -> Result<Self, GpuError> {
        Self::linear(element_count, threads_per_block)
    }

    /// Constructs a 1D launch grid covering `element_count` items via ceiling division.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if `element_count == 0`, `threads_per_block == 0`,
    /// or the resulting block count exceeds `u32::MAX`.
    pub fn linear(element_count: usize, threads_per_block: u32) -> Result<Self, GpuError> {
        if element_count == 0 || threads_per_block == 0 {
            return Err(GpuError::InvalidGeometry(
                "element count and threads per block must be non-zero",
            ));
        }
        let block_count = checked_block_count(element_count, threads_per_block)?;
        Ok(Self {
            blocks: Dim3::new(block_count, 1, 1),
            threads: Dim3::new(threads_per_block, 1, 1),
        })
    }

    /// Builds a 2D launch grid covering `width x height` items with `tile_width x tile_height` blocks.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if any dimension is zero or overflows `u32`.
    pub fn fit_2d(
        width: usize,
        height: usize,
        tile_width: u32,
        tile_height: u32,
    ) -> Result<Self, GpuError> {
        Self::grid_2d(width, height, tile_width, tile_height)
    }

    /// Constructs a 2D launch grid covering `width x height` items with `tile_width x tile_height` blocks.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::InvalidGeometry`] if any dimension is zero or overflows `u32`.
    pub fn grid_2d(
        width: usize,
        height: usize,
        tile_width: u32,
        tile_height: u32,
    ) -> Result<Self, GpuError> {
        if width == 0 || height == 0 || tile_width == 0 || tile_height == 0 {
            return Err(GpuError::InvalidGeometry(
                "matrix dimensions and tile extents must be non-zero",
            ));
        }
        let blocks_x = checked_block_count(width, tile_width)?;
        let blocks_y = checked_block_count(height, tile_height)?;
        Ok(Self {
            blocks: Dim3::new(blocks_x, blocks_y, 1),
            threads: Dim3::new(tile_width, tile_height, 1),
        })
    }

    /// Returns the total number of workgroups in the launch grid.
    pub const fn total_blocks(self) -> usize {
        self.blocks.total()
    }

    /// Returns the total number of threads launched across all workgroups.
    pub const fn total_threads(self) -> usize {
        self.blocks.total().saturating_mul(self.threads.total())
    }
}

fn checked_block_count(total_items: usize, items_per_block: u32) -> Result<u32, GpuError> {
    let blocks = total_items.div_ceil(items_per_block as usize);
    u32::try_from(blocks)
        .map_err(|_| GpuError::InvalidGeometry("computed grid block count exceeds u32::MAX"))
}
