//! Places where tests can make a GPU step fail. The chips then restore their records and finish on
//! the CPU. Not for production use.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use openvm_metal_common::MetalError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FailPoint {
    None = 0,
    /// Before the chip touches its trace.
    Setup = 1,
    /// Before the fill kernel, after the records were saved.
    Kernel = 2,
    /// After the fill kernel wrote the rows.
    AfterKernel = 3,
    /// When the lookup histograms are checked, after the fill kernel wrote the rows.
    Check = 4,
    /// Not a failure: changes one value the GPU wrote, for `OPENVM_METAL_CHECK=1` to find.
    CorruptRow = 5,
    /// Not a failure: adds one to a lookup count, for `OPENVM_METAL_CHECK=1` to find.
    CorruptCount = 6,
}

static FAIL: AtomicU8 = AtomicU8::new(FailPoint::None as u8);

/// Makes every later GPU step at `point` fail until reset with `FailPoint::None`.
pub fn set_fail_point(point: FailPoint) {
    FAIL.store(point as u8, Relaxed);
}

pub(crate) fn injected_failure(point: FailPoint) -> Result<(), MetalError> {
    if FAIL.load(Relaxed) == point as u8 {
        return Err(MetalError(format!("injected test failure at {point:?}")));
    }
    Ok(())
}
