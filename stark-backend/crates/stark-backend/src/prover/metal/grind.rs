//! Proof-of-work grinding for the BabyBear Poseidon2 duplex transcript on the GPU.
//!
//! One permutation tests one witness (see `grind.metal`). Witnesses are searched in order, in
//! batches, and the smallest accepted one of the first batch with a hit is returned: the result
//! does not depend on the thread count or the GPU, and equals the first witness a sequential CPU
//! scan finds.

use std::{any::TypeId, sync::OnceLock};

use openvm_metal_common::{bytes_of, Arg, MetalContext, MetalError, Pod};
use p3_baby_bear::{
    BabyBear, BABYBEAR_RC16_EXTERNAL_FINAL, BABYBEAR_RC16_EXTERNAL_INITIAL, BABYBEAR_RC16_INTERNAL,
};
use p3_field::PrimeField64;
use tracing::info_span;

use super::{fallback, injected_failure, word, FailPoint, Path, GRIND_GPU};

/// Mirrors `P2Consts` in poseidon2.metal; the diagonal is not read by the kernels.
#[repr(C)]
#[derive(Clone, Copy)]
struct Consts {
    rc_initial: [[u32; 16]; 4],
    rc_internal: [u32; 13],
    rc_terminal: [[u32; 16]; 4],
    diag: [u32; 16],
}

/// Mirrors `GrindParams` in grind.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    state: [u32; 16],
    slot: u32,
    mask: u32,
    start: u32,
    count: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for Consts {}
unsafe impl Pod for Params {}

/// Below this many bits the expected 2^bits permutations are too few to pay for a command buffer.
const DEFAULT_MIN_BITS: usize = 16;
/// Batches hold 2^(bits + BATCH_EXTRA_BITS) witnesses, at most 2^MAX_LOG_BATCH.
const BATCH_EXTRA_BITS: usize = 2;
const MAX_LOG_BATCH: usize = 28;

fn min_bits() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("OPENVM_METAL_GRIND_MIN_BITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MIN_BITS)
    })
}

fn consts() -> &'static Consts {
    static CONSTS: OnceLock<Consts> = OnceLock::new();
    CONSTS.get_or_init(|| {
        let rounds = |rc: &[[BabyBear; 16]; 4]| rc.map(|round| round.map(word));
        Consts {
            rc_initial: rounds(&BABYBEAR_RC16_EXTERNAL_INITIAL),
            rc_internal: BABYBEAR_RC16_INTERNAL.map(word),
            rc_terminal: rounds(&BABYBEAR_RC16_EXTERNAL_FINAL),
            diag: [0; 16],
        }
    })
}

pub(super) fn search<F: Copy + 'static>(state: &[F; 16], slot: usize, bits: usize) -> Option<F> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>()
        || slot >= 8
        || bits < min_bits().max(1)
        || bits > 27
    {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    // SAFETY: F is BabyBear (checked above), a repr(transparent) u32.
    let words: [u32; 16] = unsafe { std::mem::transmute_copy(state) };
    match gpu_search(ctx, &words, slot, bits) {
        Ok(Some(witness)) => {
            GRIND_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let witness = BabyBear::new(witness);
            // SAFETY: F is BabyBear.
            Some(unsafe { std::mem::transmute_copy::<BabyBear, F>(&witness) })
        }
        // Every witness below the field order failed: not a state to expect, the CPU decides.
        Ok(None) => None,
        Err(e) => {
            fallback(Path::Grind, "proof-of-work search", &e);
            None
        }
    }
}

fn gpu_search(
    ctx: &'static MetalContext,
    state: &[u32; 16],
    slot: usize,
    bits: usize,
) -> Result<Option<u32>, MetalError> {
    let _span = info_span!("grind_metal", bits).entered();
    injected_failure(FailPoint::Grind)?;
    let order = BabyBear::ORDER_U64;
    let batch = 1u64 << (bits + BATCH_EXTRA_BITS).min(MAX_LOG_BATCH);
    let best = ctx.pooled(16)?;
    let mut start = 0u64;
    while start < order {
        let count = batch.min(order - start);
        let prm = Params {
            state: *state,
            slot: slot as u32,
            mask: ((1u64 << bits) - 1) as u32,
            start: start as u32,
            count: count as u32,
        };
        // SAFETY: a pooled buffer of 16 bytes no GPU work uses now.
        unsafe { best.as_mut_slice::<u32>()[0] = u32::MAX };
        ctx.run(|b| {
            // SAFETY: one thread per witness; the kernel reads the constants and the parameters
            // and updates `best[0]` atomically.
            unsafe {
                b.dispatch(
                    "grind_search",
                    &[
                        Arg::Bytes(bytes_of(consts())),
                        Arg::Bytes(bytes_of(&prm)),
                        Arg::Buf(&best, 0),
                    ],
                    count as usize,
                )
            };
        })?;
        // SAFETY: the GPU work finished.
        let found = unsafe { best.as_slice::<u32>()[0] };
        if found != u32::MAX {
            return Ok(Some(found));
        }
        start += count;
    }
    Ok(None)
}
