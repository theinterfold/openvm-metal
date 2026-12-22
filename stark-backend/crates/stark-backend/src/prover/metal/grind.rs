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

use super::{fallback, injected_failure, merkle::Bn254W3Consts, word, FailPoint, Path, GRIND_GPU};
use crate::{hasher::Bn254Poseidon2Rounds, transcript::Bn254PowInput};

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

/// The same for the BN254 transcript, whose permutation costs far more on the CPU.
const DEFAULT_MIN_BITS_BN254: usize = 12;

fn min_bits() -> Option<usize> {
    static MIN: OnceLock<Option<usize>> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("OPENVM_METAL_GRIND_MIN_BITS")
            .ok()
            .and_then(|v| v.parse().ok())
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
        || bits < min_bits().unwrap_or(DEFAULT_MIN_BITS).max(1)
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

/// The width-3 BN254 Poseidon2 constants the transcripts' sponge uses (the default permutation's;
/// a transcript built on another permutation finds witnesses the CPU check rejects, and grinds on
/// the CPU).
static BN254_TRANSCRIPT: OnceLock<Bn254W3Consts> = OnceLock::new();

/// Declares the constants of the BN254 transcript sponge's width-3 permutation, once per process;
/// later calls are ignored. Without it BN254 witnesses are searched on the CPU.
pub(super) fn register_bn254_transcript(rounds: &Bn254Poseidon2Rounds) {
    if let Some(consts) = Bn254W3Consts::new(rounds) {
        let _ = BN254_TRANSCRIPT.set(consts);
    }
}

/// Mirrors `Bn254GrindParams` in poseidon2_bn254.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct Bn254Params {
    state: [u32; 24],
    base: [u32; 8],
    shift: u32,
    slot: u32,
    mask: u32,
    start: u32,
    count: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for Bn254Params {}

/// The smallest canonical witness of the BN254 transcript described by `input`, or `None` to
/// grind on the CPU (see [`search`]).
pub(super) fn search_bn254(input: &Bn254PowInput, bits: usize) -> Option<u32> {
    let consts = BN254_TRANSCRIPT.get()?;
    if input.slot >= 2
        || input.pending.len() >= 8
        || bits < min_bits().unwrap_or(DEFAULT_MIN_BITS_BN254).max(1)
        || bits > 27
    {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    // The packed values before the witness: `pending[i] 2^(31 i)`, 31 bits each.
    let mut base = [0u32; 8];
    for (i, &v) in input.pending.iter().enumerate() {
        let (limb, shift) = ((31 * i) >> 5, (31 * i) & 31);
        base[limb] |= v << shift;
        if shift > 1 {
            base[limb + 1] |= v >> (32 - shift);
        }
    }
    let prm = Bn254Params {
        state: std::array::from_fn(|i| input.state[i / 8][i % 8]),
        base,
        shift: (31 * input.pending.len()) as u32,
        slot: input.slot as u32,
        mask: ((1u64 << bits) - 1) as u32,
        start: 0,
        count: 0,
    };
    match gpu_search_bn254(ctx, consts, &prm, bits) {
        Ok(Some(witness)) => {
            GRIND_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(witness)
        }
        Ok(None) => None,
        Err(e) => {
            fallback(Path::Grind, "BN254 proof-of-work search", &e);
            None
        }
    }
}

fn gpu_search_bn254(
    ctx: &'static MetalContext,
    consts: &Bn254W3Consts,
    prm: &Bn254Params,
    bits: usize,
) -> Result<Option<u32>, MetalError> {
    let _span = info_span!("grind_metal_bn254", bits).entered();
    injected_failure(FailPoint::Grind)?;
    let order = BabyBear::ORDER_U64;
    // The search is short (2^bits permutations on average), so batches are not much longer.
    let batch = 1u64 << (bits + 1).min(MAX_LOG_BATCH);
    let best = ctx.pooled(16)?;
    let mut start = 0u64;
    while start < order {
        let count = batch.min(order - start);
        let prm = Bn254Params {
            start: start as u32,
            count: count as u32,
            ..*prm
        };
        // SAFETY: a pooled buffer of 16 bytes no GPU work uses now.
        unsafe { best.as_mut_slice::<u32>()[0] = u32::MAX };
        ctx.run(|b| {
            // SAFETY: one thread per witness; the kernel reads the constants and the parameters
            // and updates `best[0]` atomically.
            unsafe {
                b.dispatch(
                    "bn254_grind_search",
                    &[
                        Arg::Bytes(bytes_of(consts)),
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
