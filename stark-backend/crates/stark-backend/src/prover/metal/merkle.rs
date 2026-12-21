//! Poseidon2 Merkle trees on the GPU, bit-identical to the CPU backend's
//! `hash_rows_packed_babybear` + `build_digest_layers`.

use std::{any::TypeId, sync::OnceLock};

use openvm_metal_common::{
    bytes_of, Arg, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::{
    BabyBear, BABYBEAR_RC16_EXTERNAL_FINAL, BABYBEAR_RC16_EXTERNAL_INITIAL, BABYBEAR_RC16_INTERNAL,
};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{fallback, injected_failure, word, FailPoint, Path, MERKLE_GPU};

const DIGEST_BYTES: usize = 32;
/// Rows wider than this go to the CPU; it keeps the shader's `start + 8` far from u32 overflow.
const MAX_WIDTH: usize = 1 << 20;
/// p2_compress_layer computes digest indices up to `height` in 32-bit integers.
const MAX_HEIGHT: usize = 1 << 31;

/// Mirrors `P2Consts` in poseidon2.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct P2Consts {
    rc_initial: [[u32; 16]; 4],
    rc_internal: [u32; 13],
    rc_terminal: [[u32; 16]; 4],
    diag: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HashRowsParams {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompressParams {
    n: u32,
    qs: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for P2Consts {}
unsafe impl Pod for HashRowsParams {}
unsafe impl Pod for CompressParams {}
const _: () = assert!(std::mem::size_of::<P2Consts>() == 4 * (64 + 13 + 64 + 16));

/// Plonky3's `default_babybear_poseidon2_16` constants, in the form the kernels read.
fn consts() -> &'static P2Consts {
    static CONSTS: OnceLock<P2Consts> = OnceLock::new();
    CONSTS.get_or_init(|| {
        let rounds = |rc: &[[BabyBear; 16]; 4]| rc.map(|round| round.map(word));
        // The internal layer is s -> sum(s) + diag * s; see `internal_layer_mat_mul` for
        // BabyBear width 16 in p3-baby-bear (diag[0] = -2 comes from its separate state[0] step).
        let inv2 = BabyBear::TWO.inverse();
        let half = |k: u64| inv2.exp_u64(k);
        let n = BabyBear::from_u32;
        let diag = [
            -n(2),
            n(1),
            n(2),
            half(1),
            n(3),
            n(4),
            -half(1),
            -n(3),
            -n(4),
            half(8),
            half(2),
            half(3),
            half(27),
            -half(8),
            -half(4),
            -half(27),
        ];
        P2Consts {
            rc_initial: rounds(&BABYBEAR_RC16_EXTERNAL_INITIAL),
            rc_internal: BABYBEAR_RC16_INTERNAL.map(word),
            rc_terminal: rounds(&BABYBEAR_RC16_EXTERNAL_FINAL),
            diag: diag.map(word),
        }
    })
}

/// Whether Merkle trees over `F` with `Digest` digests large enough for the GPU are built there.
/// The CPU backend sends only BabyBear values with `[BabyBear; 8]` digests.
pub(super) fn available<F: 'static, Digest: 'static>() -> bool {
    TypeId::of::<F>() == TypeId::of::<BabyBear>()
        && TypeId::of::<Digest>() == TypeId::of::<[BabyBear; 8]>()
        && openvm_metal_common::context().is_some()
}

/// Byte sizes of one GPU Merkle tree; see [`plan`].
pub(super) struct MerklePlan {
    rows_bytes: usize,
    digest_bytes: usize,
}

/// The GPU tree handles BabyBear rows of 1 to 2^20 values, a power-of-two height from
/// `min_gpu_len` to 2^31, and a power-of-two `rows_per_query` up to the height, with every buffer
/// within the device limit. Anything else runs the CPU code.
pub(super) fn plan<F: 'static>(
    ctx: &MetalContext,
    vals_len: usize,
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<MerklePlan> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    if height < ctx.min_gpu_len.max(2)
        || height > MAX_HEIGHT
        || !height.is_power_of_two()
        || !rows_per_query.is_power_of_two()
        || rows_per_query > height
        || !(1..=MAX_WIDTH).contains(&width)
        || width.checked_mul(height) != Some(vals_len)
    {
        return None;
    }
    let plan = MerklePlan {
        rows_bytes: vals_len.checked_mul(4)?,
        // Leaves at digest index [0, height), then each layer right after the one before.
        digest_bytes: height.checked_mul(2 * DIGEST_BYTES)?,
    };
    let max = ctx.max_buffer_len();
    (plan.rows_bytes <= max && plan.digest_bytes <= max).then_some(plan)
}

pub(super) fn merkle_layers<F: Copy + Send + Sync + 'static>(
    vals: &[F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<Vec<Vec<[F; 8]>>> {
    let ctx = openvm_metal_common::context()?;
    let plan = plan::<F>(ctx, vals.len(), width, height, rows_per_query)?;
    match gpu_layers(ctx, &plan, vals, width, height, rows_per_query) {
        Ok(layers) => {
            MERKLE_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(layers)
        }
        Err(e) => {
            fallback(Path::Merkle, "Merkle tree", &e);
            None
        }
    }
}

fn gpu_layers<F: Copy + Send + Sync + 'static>(
    ctx: &'static MetalContext,
    plan: &MerklePlan,
    vals: &[F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Result<Vec<Vec<[F; 8]>>, MetalError> {
    let _span = info_span!("merkle_metal", width, height, rows_per_query).entered();
    // SAFETY: F is BabyBear (checked by `plan`), a repr(transparent) u32.
    let words = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u32>(), vals.len()) };
    let rows = ctx.buffer_view(words)?;
    let tree = encode_tree(ctx, plan, &rows, width, height, rows_per_query)?;
    // The staging copy of the rows (if any) goes back to the pool before the host layers are made.
    drop(rows);
    injected_failure(FailPoint::Merkle)?;
    Ok(tree.layers())
}

/// The digest layers of a finished GPU tree, as offsets into one pooled buffer.
pub(super) struct GpuTree {
    digests: PooledBuffer,
    offsets: Vec<(usize, usize)>,
    log_rpq: usize,
}

impl GpuTree {
    /// The host layers, from the layer after the `rows_per_query` compressions to the root.
    pub(super) fn layers<F: Copy>(&self) -> Vec<Vec<[F; 8]>> {
        // SAFETY: the GPU work finished; digests are 8 Montgomery words, the layout of [F; 8]
        // (callers check F is BabyBear).
        let all = unsafe { self.digests.as_slice::<[F; 8]>() };
        self.offsets[self.log_rpq..]
            .iter()
            .map(|&(offset, n)| all[offset..offset + n].to_vec())
            .collect()
    }
}

/// Hashes the `height` rows of `width` words in `rows` and builds every layer on the GPU.
/// `plan` must come from [`plan`] for the same sizes.
pub(super) fn encode_tree(
    ctx: &'static MetalContext,
    plan: &MerklePlan,
    rows: &MetalBuffer,
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Result<GpuTree, MetalError> {
    let log_height = log2_strict_usize(height);
    let log_rpq = log2_strict_usize(rows_per_query);
    let query_stride = height / rows_per_query;
    assert!(
        rows.len() >= plan.rows_bytes,
        "openvm-metal: Merkle rows buffer too small"
    );

    let digests = ctx.pooled(plan.digest_bytes)?;
    let c = consts();
    let mut offsets = Vec::with_capacity(log_height + 1);
    ctx.run(|batch| {
        let prm = HashRowsParams {
            width: width as u32,
            height: height as u32,
        };
        // SAFETY: `rows` holds height * width words and `digests` room for 2 * height digests;
        // the kernel only reads `rows`.
        unsafe {
            batch.dispatch(
                "p2_hash_rows",
                &[
                    Arg::Buf(rows, 0),
                    Arg::Buf(&digests, 0),
                    Arg::Bytes(bytes_of(c)),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                height,
            )
        };
        let (mut offset, mut n) = (0, height);
        offsets.push((offset, n));
        for k in 0..log_height {
            let prm = CompressParams {
                n: (n / 2) as u32,
                qs: if k < log_rpq { query_stride as u32 } else { 1 },
            };
            // SAFETY: layer k reads n digests at `offset` and writes n / 2 right after them,
            // inside the 2 * height digests.
            unsafe {
                batch.dispatch(
                    "p2_compress_layer",
                    &[
                        Arg::Buf(&digests, offset * DIGEST_BYTES),
                        Arg::Buf(&digests, (offset + n) * DIGEST_BYTES),
                        Arg::Bytes(bytes_of(c)),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    n / 2,
                )
            };
            offset += n;
            n /= 2;
            offsets.push((offset, n));
        }
    })?;
    Ok(GpuTree {
        digests,
        offsets,
        log_rpq,
    })
}

pub(super) fn permute<F: Copy + Send + Sync + 'static>(states: &mut [[F; 16]]) -> Option<()> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() || states.is_empty() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    // p2_permute_test indexes words as 16 * gid + i in 32 bits.
    if states.len() > 1 << 28 {
        return None;
    }
    let n = states.len() as u32;
    let buf = ctx.buffer(std::mem::size_of_val(states)).ok()?;
    // SAFETY: plain u32 words; no GPU work is pending.
    unsafe { buf.as_mut_slice::<[F; 16]>() }.copy_from_slice(states);
    ctx.run(|batch| {
        // SAFETY: one thread per 16-word state in `buf`.
        unsafe {
            batch.dispatch(
                "p2_permute_test",
                &[
                    Arg::Buf(&buf, 0),
                    Arg::Bytes(bytes_of(consts())),
                    Arg::Bytes(bytes_of(&n)),
                ],
                states.len(),
            )
        };
    })
    .ok()?;
    // SAFETY: the GPU work finished.
    states.copy_from_slice(unsafe { buf.as_slice::<[F; 16]>() });
    Some(())
}
