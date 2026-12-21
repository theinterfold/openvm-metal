//! Metal runtime for the OpenVM CPU backend on Apple Silicon.
//!
//! The CPU backend stays the prover. Selected hot loops hand their data to Metal kernels that
//! compute the same field values as the CPU code, bit for bit, on the same input.
//! Apple GPUs share memory with the CPU, so buffers are `StorageModeShared` and the host reads
//! results in place.
//!
//! Set `OPENVM_METAL=0` to turn every kernel off at run time.

#[cfg(target_os = "macos")]
mod imp;
#[cfg(target_os = "macos")]
pub use imp::*;

#[cfg(not(target_os = "macos"))]
mod imp_stub {
    /// Metal is not available on this platform.
    pub struct MetalContext;
    pub fn context() -> Option<&'static MetalContext> {
        None
    }
}
#[cfg(not(target_os = "macos"))]
pub use imp_stub::*;

/// Montgomery-form constants shared with the shaders.
pub mod consts {
    /// BabyBear prime.
    pub const BB_P: u32 = 0x7800_0001;
    /// Montgomery form of 1.
    pub const BB_ONE: u32 = 268_435_454;
}
