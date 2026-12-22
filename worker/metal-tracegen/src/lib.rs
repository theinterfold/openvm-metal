//! Metal trace generation for the OpenVM rv32im chips.
//!
//! [`SdkVmMetalBuilder`] is the SDK's CPU VM builder with the chips of the eight busiest rv32im
//! AIRs replaced by [`MetalChip`]s. The VM, the AIRs, the proving key and the record arenas are the
//! CPU ones, so no OpenVM code changes. A [`MetalChip`] fills its trace on the GPU from the records
//! the CPU executors wrote, and falls back to the CPU chip it wraps when the GPU is off, the trace
//! is small or a GPU step fails.

mod builder;
mod chip;
mod rv32im;
pub mod test_hooks;

pub use builder::SdkVmMetalBuilder;
pub use chip::{stats, KernelSpec, Lookups, MetalChip, TracegenStats};
pub use rv32im::Rv32ImMetalProverExt;
