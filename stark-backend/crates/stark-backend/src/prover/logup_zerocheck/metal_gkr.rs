//! openvm-metal: the fractional-sumcheck GKR of [`super::fractional_sumcheck_gkr`] on the GPU.
//!
//! Same protocol, same transcript calls in the same order, same field values: only the large
//! tree levels and the large sumcheck rounds run as Metal kernels. Small levels and rounds run the
//! CPU code. The kernels work on the Montgomery words Plonky3 stores, so results are bit-identical.

use std::{alloc::Layout, any::TypeId, sync::OnceLock};

use openvm_metal_common::{
    bytes_of, Arg, HostView, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::{debug, info, info_span};

use super::fractional_sumcheck_gkr::{Frac, FracSumcheckProof};
use crate::{
    proof::GkrLayerClaims,
    prover::{
        error::LogupZerocheckError,
        metal::{fallback, injected_failure, FailPoint, Path, GKR_GPU},
    },
    FiatShamirTranscript, StarkProtocolConfig,
};

type Ef4 = BinomialExtensionField<BabyBear, 4>;
type Words = [u32; 4];

const FRAC_BYTES: usize = 32;
const EF_BYTES: usize = 16;
const GROUP_SIZE: usize = 256;
/// gkr.metal indexes ef4 values with 32-bit integers; the largest index is 2 * len - 1.
const MAX_LEN: usize = 1 << 31;
/// Kernels and rounds below this many row pairs run on the CPU, unless `OPENVM_METAL_MIN_LEN`
/// says otherwise. A command buffer costs more than a flat CPU loop over this many rows.
const GKR_MIN_LEN: usize = 1 << 10;

/// The GKR hand-over size: `OPENVM_METAL_MIN_LEN` when set (tests), else [`GKR_MIN_LEN`].
fn min_len(ctx: &MetalContext) -> usize {
    static MIN: OnceLock<Option<usize>> = OnceLock::new();
    MIN.get_or_init(|| std::env::var_os("OPENVM_METAL_MIN_LEN").map(|_| ctx.min_gpu_len))
        .unwrap_or(GKR_MIN_LEN)
}

/// The kernel parameters of gkr.metal (`GkrParams`). `lambda_w` and `rho_w` are `ef_wrap` of
/// `lambda` and `rho`: 11 times the last three words.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct RoundParams {
    lambda: Words,
    lambda_w: Words,
    rho: Words,
    rho_w: Words,
    lo_log: u32,
    first: u32,
    _pad: [u32; 2],
}

// SAFETY: only u32 fields, and the size below shows there is no padding.
unsafe impl Pod for RoundParams {}
const _: () = assert!(std::mem::size_of::<RoundParams>() == 80);

/// The most threadgroups one round dispatches: `2^b` for the largest split of [`split`].
const MAX_GROUPS: usize = 1 << 15;

/// How the row pairs of a round with `2^m` of them split for the eq weights: the low `a` bits of
/// a row-pair index pick an entry of the low table, the other `b = m - a` of the high table, and
/// one threadgroup covers all of one high index. `a` is at least 8 (or `m`), so that a group's
/// threads have work.
fn split(m: usize) -> (usize, usize) {
    let a = m.div_ceil(2).max(m.min(8));
    (a, m - a)
}

/// Entries of the eq tables of all rounds of a layer with `n` rounds.
fn tables_len(n: usize) -> usize {
    (0..n)
        .map(|k| {
            let (a, b) = split(n - k - 1);
            (1usize << a) + (1usize << b)
        })
        .sum()
}

/// Byte sizes of one GPU GKR run. [`plan`] makes one only for inputs the kernels handle, with
/// every buffer within the device limit.
struct GkrPlan {
    input_bytes: usize,
    tree_bytes: usize,
    tables_bytes: usize,
    partials_bytes: usize,
}

/// The GPU GKR handles BabyBear's degree-4 extension, power-of-two inputs of 8 to 2^31 fractions
/// and at least `4 * min_gpu_len`, on GPUs with 32-wide SIMD groups (the partial-sum reduction
/// assumes 32). Anything else runs the CPU code.
fn plan<EF: 'static>(ctx: &MetalContext, len: usize) -> Option<GkrPlan> {
    if TypeId::of::<EF>() != TypeId::of::<Ef4>() || !gkr_supported(ctx) {
        return None;
    }
    if !len.is_power_of_two() || !(8..=MAX_LEN).contains(&len) {
        return None;
    }
    if len < ctx.min_gpu_len.saturating_mul(4) {
        return None;
    }
    let input_bytes = Layout::array::<Frac<EF>>(len).ok()?.size();
    debug_assert_eq!(input_bytes, len * FRAC_BYTES);
    let plan = GkrPlan {
        input_bytes,
        // Levels 1..log_n - 1 at fraction index [2^i, 2^(i + 1)); index 0 is unused.
        tree_bytes: input_bytes,
        // The largest layer has log_n - 1 rounds.
        tables_bytes: tables_len(len.ilog2() as usize - 1) * EF_BYTES,
        partials_bytes: 2 * MAX_GROUPS * EF_BYTES,
    };
    (plan.input_bytes <= ctx.max_buffer_len()).then_some(plan)
}

/// The bytes of the pooled input of a GKR of `len` fractions over `EF`, if that GKR runs on the
/// GPU.
pub(crate) fn gpu_input_bytes<EF: 'static>(ctx: &MetalContext, len: usize) -> Option<usize> {
    plan::<EF>(ctx, len).map(|plan| plan.input_bytes)
}

/// Whether GKR inputs over `EF` large enough for the GPU run there.
pub(crate) fn available<EF: 'static>() -> bool {
    TypeId::of::<EF>() == TypeId::of::<Ef4>()
        && openvm_metal_common::context().is_some_and(gkr_supported)
}

fn gkr_supported(ctx: &MetalContext) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let ok = ["gkr_round0", "gkr_fold_round"].iter().all(|&kernel| {
            ctx.simd_width(kernel) == 32 && ctx.max_group_size(kernel) >= GROUP_SIZE
        });
        let (simd, group) = (
            ctx.simd_width("gkr_fold_round"),
            ctx.max_group_size("gkr_fold_round"),
        );
        if !ok {
            tracing::warn!(
                simd,
                group,
                "openvm-metal: GKR needs 32-wide SIMD groups; using the CPU"
            );
        }
        ok
    })
}

/// Runs the GKR on the GPU when [`plan`] accepts the input. `None` means: use the CPU code,
/// either because the input is not for the GPU or because a Metal step failed. The GPU run works
/// on a copy of the transcript, which replaces `transcript` only on success, so after a failure
/// the CPU code starts from the untouched state.
pub(super) fn try_fractional_sumcheck<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    evals: &[Frac<SC::EF>],
    assert_zero: bool,
) -> Option<Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError>> {
    let ctx = openvm_metal_common::context()?;
    let plan = plan::<SC::EF>(ctx, evals.len())?;
    let attempt = || -> Result<_, MetalError> {
        let bufs = Buffers::new(ctx, &plan, evals)?;
        let mut ts = transcript.clone();
        let result = run::<SC, TS>(ctx, &bufs, &mut ts, evals, assert_zero)?;
        Ok((result, ts))
    };
    match attempt() {
        Ok((result, ts)) => {
            *transcript = ts;
            GKR_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(result)
        }
        Err(e) => {
            fallback(Path::Gkr, "GKR", &e);
            None
        }
    }
}

/// The storage [`pooled_input`] found for a GKR input.
pub(super) enum PooledInput {
    /// The GKR of this size runs on the CPU anyway.
    NotForGpu,
    /// A pooled buffer of `len` fractions, all `Frac::default()`.
    Gpu((PooledBuffer, usize)),
    /// The buffer could not be had (counted as a fallback): keep this GKR on the CPU.
    Failed,
}

/// A pooled GPU buffer for the input of a GKR of `len` fractions, if that GKR runs on the GPU.
///
/// [`GkrInputEvals`]: super::fractional_sumcheck_gkr::GkrInputEvals
pub(super) fn pooled_input<EF: p3_field::Field>(len: usize) -> PooledInput {
    use p3_maybe_rayon::prelude::*;
    let Some(ctx) = openvm_metal_common::context() else {
        return PooledInput::NotForGpu;
    };
    let Some(plan) = plan::<EF>(ctx, len) else {
        return PooledInput::NotForGpu;
    };
    let buf =
        match injected_failure(FailPoint::GkrInput).and_then(|()| ctx.pooled(plan.input_bytes)) {
            Ok(buf) => buf,
            Err(e) => {
                fallback(Path::Gkr, "GKR input", &e);
                return PooledInput::Failed;
            }
        };
    // SAFETY: the buffer holds `plan.input_bytes` = `len` fractions of plain u32 words (EF is
    // Ef4, checked by `plan`); no GPU work uses it yet.
    let fracs = unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut Frac<EF>, len) };
    fracs
        .par_chunks_mut(1 << 16)
        .for_each(|chunk| chunk.fill(Frac::default()));
    PooledInput::Gpu((buf, len))
}

/// `OPENVM_METAL_CHECK=1`: check every GPU result against the CPU code (slow; for testing).
pub(super) fn check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OPENVM_METAL_CHECK").is_some_and(|v| v != "0"))
}

/// Reruns the CPU code from the transcript state `cpu_ts` had before the GPU run and panics at the
/// first value that differs: the proof, the returned point, or the next transcript challenge.
pub(super) fn check_against_cpu<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    metal: &Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError>,
    metal_ts: &TS,
    mut cpu_ts: TS,
    evals: &[Frac<SC::EF>],
    assert_zero: bool,
) {
    let _span = info_span!("gkr_metal_check").entered();
    let cpu = super::fractional_sumcheck_gkr::fractional_sumcheck_cpu::<SC, TS>(
        &mut cpu_ts,
        evals,
        assert_zero,
    );
    let ((m, m_xi), (c, c_xi)) = match (metal, &cpu) {
        (Ok(m), Ok(c)) => (m, c),
        (Err(_), Err(_)) => {
            info!("gkr_metal_check: both failed the same way");
            return;
        }
        _ => panic!("gkr_metal_check: only one of Metal and CPU failed"),
    };
    assert!(
        m.fractional_sum == c.fractional_sum,
        "gkr_metal_check: fractional_sum differs"
    );
    assert_eq!(m.claims_per_layer.len(), c.claims_per_layer.len());
    for (layer, (a, b)) in m
        .claims_per_layer
        .iter()
        .zip(&c.claims_per_layer)
        .enumerate()
    {
        assert!(a == b, "gkr_metal_check: claims differ at layer {layer}");
    }
    assert_eq!(m.sumcheck_polys.len(), c.sumcheck_polys.len());
    for (layer, (a, b)) in m.sumcheck_polys.iter().zip(&c.sumcheck_polys).enumerate() {
        assert_eq!(
            a.len(),
            b.len(),
            "gkr_metal_check: round count differs at layer {layer}"
        );
        for (round, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                x == y,
                "gkr_metal_check: layer {layer} round {round} differs"
            );
        }
    }
    assert!(m_xi == c_xi, "gkr_metal_check: xi differs");
    let mut metal_ts = metal_ts.clone();
    assert!(
        metal_ts.sample_ext() == cpu_ts.sample_ext(),
        "gkr_metal_check: transcript state differs"
    );
    info!(
        log_n = log2_strict_usize(evals.len()),
        layers = c.claims_per_layer.len(),
        "gkr_metal_check: Metal matches CPU"
    );
}

fn words<EF: 'static>(value: EF) -> Words {
    debug_assert_eq!(std::mem::size_of::<EF>(), EF_BYTES);
    // SAFETY: EF is Ef4 (checked by the caller): four Montgomery u32 words, repr(transparent).
    unsafe { std::mem::transmute_copy(&value) }
}

/// GPU buffers of one GKR run: a view of the input and pooled buffers.
///
/// The sumcheck rows of a layer need no buffer of their own. Layer `n` reads tree level `n + 1`,
/// and layers run in increasing `n`, so levels `n` and `n - 1` were read by earlier layers and are
/// free. Their sizes, 2^(n+5) and 2^(n+4) bytes, are exactly the first two fold outputs; later
/// folds are smaller and alternate between the two.
struct Buffers<'a> {
    leaves: HostView<'a>,
    tree: PooledBuffer,
    /// The eq tables of all GPU rounds of a layer, see [`split`].
    tables: PooledBuffer,
    partials: PooledBuffer,
}

impl<'a> Buffers<'a> {
    fn new<EF: 'static>(
        ctx: &'static MetalContext,
        plan: &GkrPlan,
        evals: &'a [Frac<EF>],
    ) -> Result<Self, MetalError> {
        let _span = info_span!("gkr_metal_setup").entered();
        injected_failure(FailPoint::GkrSetup)?;
        // SAFETY: EF is Ef4 (checked by `plan`), so `evals` is `plan.input_bytes` bytes of u32
        // words without padding.
        let words = unsafe {
            std::slice::from_raw_parts(evals.as_ptr().cast::<u32>(), plan.input_bytes / 4)
        };
        Ok(Self {
            leaves: ctx.buffer_view(words)?,
            tree: ctx.pooled(plan.tree_bytes)?,
            tables: ctx.pooled(plan.tables_bytes)?,
            partials: ctx.pooled(plan.partials_bytes)?,
        })
    }
}

/// The GKR with large levels and rounds on the GPU. The outer `Result` is a Metal failure (the
/// caller falls back to the CPU); the inner one is the protocol's own result.
#[allow(clippy::type_complexity)]
fn run<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    ctx: &MetalContext,
    bufs: &Buffers<'_>,
    transcript: &mut TS,
    evals: &[Frac<SC::EF>],
    assert_zero: bool,
) -> Result<Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError>, MetalError> {
    let total_rounds = log2_strict_usize(evals.len());
    let min = min_len(ctx);
    let leaves: &MetalBuffer = &bufs.leaves;

    // Build the segment tree bottom-up: large levels on the GPU, the rest on the CPU.
    let tree_span = info_span!("gkr_tree_build_metal").entered();
    let level_offset = |i: usize| (1usize << i) * FRAC_BYTES;
    let mut cpu_from = total_rounds; // the lowest level computed on the GPU
    ctx.run(|batch| {
        for i in (0..total_rounds).rev() {
            let n_parent = 1usize << i;
            if n_parent < min {
                break;
            }
            let child = if i + 1 == total_rounds {
                Arg::Buf(leaves, 0)
            } else {
                Arg::Buf(&bufs.tree, level_offset(i + 1))
            };
            let n = n_parent as u32;
            // SAFETY: level i + 1 has 2^(i+1) fractions and level i has room for 2^i, inside the
            // tree buffer (2^log_n fractions) or the input view.
            unsafe {
                batch.dispatch(
                    "gkr_tree_level",
                    &[
                        child,
                        Arg::Buf(&bufs.tree, level_offset(i)),
                        Arg::Bytes(bytes_of(&n)),
                    ],
                    n_parent,
                )
            };
            cpu_from = i;
        }
    })?;
    let cpu_tree_span = info_span!("gkr_tree_cpu_levels", cpu_from).entered();
    // SAFETY: the GPU work above finished; only this function uses the buffer.
    let tree: &mut [Frac<SC::EF>] = unsafe { bufs.tree.as_mut_slice() };
    for node_idx in (1..(1usize << cpu_from)).rev() {
        let (left, right) = if 2 * node_idx >= (1 << total_rounds) {
            let leaf = 2 * node_idx - (1 << total_rounds);
            (evals[leaf], evals[leaf + 1])
        } else {
            (tree[2 * node_idx], tree[2 * node_idx + 1])
        };
        tree[node_idx] = left + right;
    }
    drop(cpu_tree_span);
    drop(tree_span);
    let tree: &[Frac<SC::EF>] = tree;
    let level = |i: usize| -> &[Frac<SC::EF>] {
        if i == total_rounds {
            evals
        } else {
            &tree[1 << i..2 << i]
        }
    };

    let frac_sum = tree[1];
    if assert_zero {
        if frac_sum.p != SC::EF::ZERO {
            return Ok(Err(LogupZerocheckError::NonZeroRootSum));
        }
    } else {
        transcript.observe_ext(frac_sum.p);
    }
    transcript.observe_ext(frac_sum.q);

    let mut claims_per_layer: Vec<GkrLayerClaims<SC>> = Vec::with_capacity(total_rounds);
    let mut sumcheck_polys = Vec::with_capacity(total_rounds);
    claims_per_layer.push(GkrLayerClaims::<SC> {
        p_xi_0: tree[2].p,
        q_xi_0: tree[2].q,
        p_xi_1: tree[3].p,
        q_xi_1: tree[3].q,
    });
    transcript.observe_ext(claims_per_layer[0].p_xi_0);
    transcript.observe_ext(claims_per_layer[0].q_xi_0);
    transcript.observe_ext(claims_per_layer[0].p_xi_1);
    transcript.observe_ext(claims_per_layer[0].q_xi_1);
    let mu_1 = transcript.sample_ext();
    debug!(gkr_round = 0, mu = %mu_1);
    let mut xi_prev = vec![mu_1];

    let _layers_span = info_span!("gkr_layers_metal").entered();
    // GPU layers reuse consumed tree levels, so `tree` is read only before the first one.
    let mut gpu_started = false;
    // Row and weight storage of the CPU rounds, reused by every layer.
    let mut cpu = CpuScratch::<SC::EF>::default();
    for round in 1..total_rounds {
        let eval_size = 1usize << round;
        let lambda = transcript.sample_ext();
        debug!(gkr_round = round, %lambda);
        // The sumcheck claim of the layer: p + lambda * q at (mu, rho) of the layer above,
        // interpolated from that layer's four claims.
        let claim = {
            let above = &claims_per_layer[round - 1];
            let mu = xi_prev[0];
            let p = above.p_xi_0 + mu * (above.p_xi_1 - above.p_xi_0);
            let q = above.q_xi_0 + mu * (above.q_xi_1 - above.q_xi_0);
            p + lambda * q
        };

        let mut round_polys_eval = Vec::with_capacity(round);
        let mut rho = Vec::with_capacity(round);
        let last_row = if eval_size < 2 * min {
            // Small layer: the flat CPU loop over the rows of the tree level.
            assert!(
                !gpu_started,
                "openvm-metal: small GKR layer after a GPU layer"
            );
            let segment = level(round + 1);
            // SAFETY: Frac is repr(C) with two fields of the same type, so the 2^(round + 1)
            // fractions are 2^round rows of four values.
            let rows = unsafe {
                std::slice::from_raw_parts(segment.as_ptr().cast::<[SC::EF; 4]>(), eval_size)
            };
            cpu.rows.clear();
            cpu.rows.extend_from_slice(rows);
            let mut state = RoundClaim {
                c: claim,
                e: SC::EF::ONE,
            };
            cpu_rounds::<SC, TS>(
                transcript,
                &mut cpu,
                &xi_prev,
                lambda,
                &mut state,
                0,
                true,
                None,
                &mut round_polys_eval,
                &mut rho,
            )?
        } else {
            gpu_started = true;
            gpu_layer::<SC, TS>(
                ctx,
                &bufs,
                if round + 1 == total_rounds {
                    (leaves, 0)
                } else {
                    (&bufs.tree, level_offset(round + 1))
                },
                [level_offset(round), level_offset(round - 1)],
                transcript,
                &xi_prev,
                (lambda, claim),
                round,
                &mut round_polys_eval,
                &mut rho,
                &mut cpu,
            )?
        };
        claims_per_layer.push(GkrLayerClaims::<SC> {
            p_xi_0: last_row[0],
            q_xi_0: last_row[1],
            p_xi_1: last_row[2],
            q_xi_1: last_row[3],
        });
        transcript.observe_ext(claims_per_layer[round].p_xi_0);
        transcript.observe_ext(claims_per_layer[round].q_xi_0);
        transcript.observe_ext(claims_per_layer[round].p_xi_1);
        transcript.observe_ext(claims_per_layer[round].q_xi_1);

        let mu = transcript.sample_ext();
        debug!(gkr_round = round, %mu);
        xi_prev = [vec![mu], rho].concat();
        sumcheck_polys.push(round_polys_eval);
    }

    // Negative control for the checks, only in test builds: OPENVM_METAL_FAULT=1 corrupts one
    // proof value, which the verifier (OPENVM_VERIFY_EACH=1) must then reject.
    #[cfg(feature = "metal-test-hooks")]
    if crate::prover::metal::test_hooks::fault_enabled() {
        if let Some(value) = sumcheck_polys.last_mut().and_then(|p| p.first_mut()) {
            tracing::warn!("openvm-metal: OPENVM_METAL_FAULT corrupts this GKR proof");
            value[0] += SC::EF::ONE;
        }
    }

    Ok(Ok((
        FracSumcheckProof {
            fractional_sum: (frac_sum.p, frac_sum.q),
            claims_per_layer,
            sumcheck_polys,
        },
        xi_prev,
    )))
}

/// `eq(xi, .)` on the hypercube, in the order of `evals_eq_hypercube`: `out[y]` is the product of
/// `eq(xi[i], bit i of y)`. `out` has `2^xi.len()` entries.
fn fill_eq<EF: p3_field::Field>(out: &mut [EF], xi: &[EF]) {
    debug_assert_eq!(out.len(), 1 << xi.len());
    out[0] = EF::ONE;
    for (i, &x) in xi.iter().enumerate() {
        let (los, his) = out[..2 << i].split_at_mut(1 << i);
        for (lo, hi) in los.iter_mut().zip(his) {
            *hi = *lo * x;
            *lo -= *hi;
        }
    }
}

/// Rows and weights of the CPU rounds, reused by every layer.
struct CpuScratch<EF> {
    rows: Vec<[EF; 4]>,
    weights: Vec<EF>,
}

impl<EF> Default for CpuScratch<EF> {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            weights: Vec::new(),
        }
    }
}

/// The sumcheck claim of a layer, divided by `e`. With `xi` the eq point of the layer and `rho`
/// the challenges so far, `e` is the product of `eq(xi_i, rho_i)` over the finished rounds.
struct RoundClaim<EF> {
    c: EF,
    e: EF,
}

/// One sumcheck round on the host. The round polynomial is `s(X) = e * eq(xi, X) * t(X)` with `t`
/// of degree 2, given by `t(1)` and the `X^2` coefficient `t_inf`; `t(0)` follows from the claim
/// `s(0) + s(1)`. Observes `s(1), s(2), s(3)`, samples the challenge and moves the claim to it.
///
/// Fails when `xi = 1` (probability about 2^-124): `t(0)` is then not determined. The caller
/// runs the CPU code from the untouched transcript.
fn host_round<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    claim: &mut RoundClaim<SC::EF>,
    transcript: &mut TS,
    k: usize,
    xi: SC::EF,
    t1: SC::EF,
    t_inf: SC::EF,
    round_polys_eval: &mut Vec<[SC::EF; 3]>,
) -> Result<SC::EF, MetalError> {
    if k == 2 {
        injected_failure(FailPoint::GkrXiOne)?;
    }
    let one = SC::EF::ONE;
    let inv = (one - xi)
        .try_inverse()
        .ok_or_else(|| MetalError("GKR challenge xi is one".into()))?;
    let t0 = (claim.c - xi * t1) * inv;
    let t2 = t1.double() - t0 + t_inf.double();
    let t3 = t1.double() + t1 - t0.double() + (t_inf.double() + t_inf).double();
    let e_xi = claim.e * xi;
    let s = [
        e_xi * t1,
        claim.e * (xi.double() + xi - one) * t2,
        claim.e * (xi.double().double() + xi - one.double()) * t3,
    ];
    for &eval in &s {
        transcript.observe_ext(eval);
    }
    round_polys_eval.push(s);
    let r = transcript.sample_ext();
    claim.c = (t_inf * r + (t1 - t0 - t_inf)) * r + t0;
    let xi_r = xi * r;
    claim.e *= one - xi - r + xi_r.double();
    Ok(r)
}

/// The sumcheck rounds `k0..n` of a layer on the CPU, as a flat loop over the four-wide rows
/// (p0, q0, p1, q1) of `cpu.rows`, folded in place, with no allocation once the scratch is
/// large enough. Column 0 holds `P0 = p0 + lambda * q0`, or `p0` with `raw_p0` (then it is
/// converted first). Returns the single row left, with `p0` in column 0.
#[allow(clippy::too_many_arguments)]
fn cpu_rounds<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    cpu: &mut CpuScratch<SC::EF>,
    xi: &[SC::EF],
    lambda: SC::EF,
    claim: &mut RoundClaim<SC::EF>,
    k0: usize,
    raw_p0: bool,
    pending_fold: Option<SC::EF>,
    round_polys_eval: &mut Vec<[SC::EF; 3]>,
    rho: &mut Vec<SC::EF>,
) -> Result<[SC::EF; 4], MetalError> {
    let n = xi.len();
    let rounds = n - k0;
    let CpuScratch { rows, weights } = cpu;
    debug_assert_eq!(rows.len(), (1 << rounds) << pending_fold.is_some() as usize);
    if raw_p0 {
        for row in rows.iter_mut() {
            row[0] += lambda * row[1];
        }
    }
    // The fold at the challenge of the last round the GPU evaluated.
    if let Some(r) = pending_fold {
        fold_rows(rows, 1 << rounds, r);
    }
    // The weights of round k are eq(xi_{>k}, .) on 2^(n - k - 1) points. Table `s` (for xi_s..)
    // has 2^(n - s) entries at offset 2^(n - s) - 1, and each is made from the next one.
    weights.clear();
    weights.push(SC::EF::ONE);
    for s in (k0 + 1..n).rev() {
        let len = 1usize << (n - s - 1);
        weights.resize(2 * len - 1 + 2 * len, SC::EF::ZERO);
        let (before, after) = weights.split_at_mut(2 * len - 1);
        for (y, &w) in before[len - 1..].iter().enumerate() {
            let hi = w * xi[s];
            after[2 * y + 1] = hi;
            after[2 * y] = w - hi;
        }
    }
    for j in 0..rounds {
        let k = k0 + j;
        let half = 1usize << (rounds - j - 1);
        let w = &weights[half - 1..2 * half - 1];
        let (mut t1, mut t_inf) = (SC::EF::ZERO, SC::EF::ZERO);
        for (pair, &w) in rows.chunks_exact(2).zip(w) {
            let (r0, r1) = (&pair[0], &pair[1]);
            let a = r1[0] * r1[3] + r1[2] * r1[1];
            let b = (r1[0] - r0[0]) * (r1[3] - r0[3]) + (r1[2] - r0[2]) * (r1[1] - r0[1]);
            t1 += w * a;
            t_inf += w * b;
        }
        let r = host_round::<SC, TS>(claim, transcript, k, xi[k], t1, t_inf, round_polys_eval)?;
        rho.push(r);
        fold_rows(rows, half, r);
    }
    let mut last = rows[0];
    last[0] -= lambda * last[1];
    Ok(last)
}

/// Folds the lowest variable of the first `2 * half` rows at `r`, in place: the new rows are the
/// first `half`.
fn fold_rows<EF: Field>(rows: &mut [[EF; 4]], half: usize, r: EF) {
    for y in 0..half {
        let (r0, r1) = (rows[2 * y], rows[2 * y + 1]);
        for c in 0..4 {
            rows[y][c] = r0[c] + (r1[c] - r0[c]) * r;
        }
    }
}

/// `ef_wrap` of gkr.metal: 11 times the last three words of `w`, in those lanes.
fn wrap(w: Words) -> Words {
    let eleven = BabyBear::from_usize(11);
    let times_eleven = |x: u32| {
        // SAFETY: BabyBear is a repr(transparent) Montgomery u32, and the product of two
        // Montgomery words is the Montgomery word of the product.
        unsafe {
            std::mem::transmute::<BabyBear, u32>(std::mem::transmute::<u32, BabyBear>(x) * eleven)
        }
    };
    [
        0,
        times_eleven(w[1]),
        times_eleven(w[2]),
        times_eleven(w[3]),
    ]
}

/// The eq tables of one GPU round, as byte offsets into [`Buffers::tables`].
struct RoundTables {
    lo: usize,
    hi: usize,
    /// log2 of the size of the low table.
    lo_log: usize,
    /// The size of the high table, which is also the number of threadgroups.
    groups: usize,
}

/// One GKR layer whose 2^n rows start at `source` (four-wide rows, as tree levels are stored).
/// Fold outputs go to the tree at the two byte offsets in `scratch` (see [`Buffers`]).
///
/// Round 0 reads the rows as they are. Every later round is computed by the kernel that folds
/// the rows at the previous challenge, and from the first fold on column 0 holds `P0`. Rounds with
/// fewer than `min_len` row pairs run on the CPU.
#[allow(clippy::too_many_arguments)]
fn gpu_layer<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    ctx: &MetalContext,
    bufs: &Buffers<'_>,
    source: (&MetalBuffer, usize),
    scratch: [usize; 2],
    transcript: &mut TS,
    xi: &[SC::EF],
    (lambda, claim): (SC::EF, SC::EF),
    n: usize,
    round_polys_eval: &mut Vec<[SC::EF; 3]>,
    rho: &mut Vec<SC::EF>,
    cpu: &mut CpuScratch<SC::EF>,
) -> Result<[SC::EF; 4], MetalError> {
    let min = min_len(ctx);
    let mut gpu_rounds = 0;
    while gpu_rounds < n && (1usize << (n - gpu_rounds - 1)) >= min {
        gpu_rounds += 1;
    }
    let lambda_words = words(lambda);
    let params = |rho: Words, lo_log: usize, first: bool| RoundParams {
        lambda: lambda_words,
        lambda_w: wrap(lambda_words),
        rho,
        rho_w: wrap(rho),
        lo_log: lo_log as u32,
        first: first as u32,
        _pad: [0; 2],
    };

    // The eq tables of every GPU round. xi is known, so they all are built now.
    let mut tables = Vec::with_capacity(gpu_rounds);
    {
        // SAFETY: no GPU work is pending on this buffer, and it holds the entries of the largest
        // layer (see `plan`), which is at least `tables_len(n)`.
        let entries: &mut [SC::EF] = unsafe { bufs.tables.as_mut_slice() };
        let mut at = 0;
        for k in 0..gpu_rounds {
            let (a, b) = split(n - k - 1);
            assert!(1usize << b <= MAX_GROUPS);
            let lo = at;
            fill_eq(&mut entries[lo..lo + (1 << a)], &xi[k + 1..k + 1 + a]);
            let hi = lo + (1 << a);
            fill_eq(&mut entries[hi..hi + (1 << b)], &xi[k + 1 + a..n]);
            at = hi + (1 << b);
            tables.push(RoundTables {
                lo: lo * EF_BYTES,
                hi: hi * EF_BYTES,
                lo_log: a,
                groups: 1 << b,
            });
        }
    }

    let mut rows: (&MetalBuffer, usize) = source;
    let prm = params([0; 4], tables[0].lo_log, false);
    ctx.run(|batch| {
        let t = &tables[0];
        // SAFETY: `source` holds the 2^n rows of the layer, which the 2^lo_log * groups = 2^(n-1)
        // row pairs cover; each group writes two sums into `partials`, which has room for
        // MAX_GROUPS groups; the tables are inside the tables buffer.
        unsafe {
            batch.dispatch_groups(
                "gkr_round0",
                &[
                    Arg::Buf(rows.0, rows.1),
                    Arg::Buf(&bufs.tables, t.lo),
                    Arg::Buf(&bufs.tables, t.hi),
                    Arg::Buf(&bufs.partials, 0),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                t.groups,
                GROUP_SIZE,
            )
        };
    })?;

    // Each round: sum the partials, sample r, then fold and compute the next round's partials in
    // the same command buffer. The fold after the last GPU round is left to the CPU code.
    let mut state = RoundClaim {
        c: claim,
        e: SC::EF::ONE,
    };
    let mut k = 0;
    let last_r = loop {
        // SAFETY: the GPU work finished.
        let sums = unsafe { &bufs.partials.as_slice::<SC::EF>()[..2 * tables[k].groups] };
        let (mut t1, mut t_inf) = (SC::EF::ZERO, SC::EF::ZERO);
        for group in sums.chunks_exact(2) {
            t1 += group[0];
            t_inf += group[1];
        }
        let r = host_round::<SC, TS>(
            &mut state,
            transcript,
            k,
            xi[k],
            t1,
            t_inf,
            round_polys_eval,
        )?;
        rho.push(r);
        debug!(gkr_round = n, sumcheck_round = k, %r);
        injected_failure(FailPoint::GkrMidway)?;
        if k + 1 == gpu_rounds {
            break r;
        }

        let dst: (&MetalBuffer, usize) = (&bufs.tree, scratch[k % 2]);
        let t = &tables[k + 1];
        let prm = params(words(r), t.lo_log, k == 0);
        ctx.run(|batch| {
            // SAFETY: the source holds 2^(n - k) rows and the 2^(n - k - 1) output rows fit the
            // scratch level that `Buffers` sized for this fold. The next round's
            // 2^lo_log * groups = 2^(n - k - 2) row pairs are the source rows of the fold, four
            // per pair.
            unsafe {
                batch.dispatch_groups(
                    "gkr_fold_round",
                    &[
                        Arg::Buf(rows.0, rows.1),
                        Arg::Buf(dst.0, dst.1),
                        Arg::Buf(&bufs.tables, t.lo),
                        Arg::Buf(&bufs.tables, t.hi),
                        Arg::Buf(&bufs.partials, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    t.groups,
                    GROUP_SIZE,
                )
            };
        })?;
        rows = dst;
        k += 1;
    };

    // Hand the rest of the layer to the CPU code: it folds the rows at the last challenge first.
    let height = 1usize << (n - k);
    // SAFETY: the GPU work finished; the slice is read only, and `rows` holds `height` rows of
    // four values from its offset (EF is Ef4, as in `plan`).
    let row_words = unsafe {
        let all = rows.0.as_slice::<Words>();
        let first = rows.1 / EF_BYTES;
        std::slice::from_raw_parts(all[first..].as_ptr().cast::<[SC::EF; 4]>(), height)
    };
    cpu.rows.clear();
    cpu.rows.extend_from_slice(row_words);
    cpu_rounds::<SC, TS>(
        transcript,
        cpu,
        xi,
        lambda,
        &mut state,
        k + 1,
        k == 0,
        Some(last_r),
        round_polys_eval,
        rho,
    )
}
