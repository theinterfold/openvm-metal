//! openvm-metal: the fractional-sumcheck GKR of [`super::fractional_sumcheck_gkr`] on the GPU.
//!
//! Same protocol, same transcript calls in the same order, same field values: only the large
//! tree levels and the large sumcheck rounds run as Metal kernels. Small levels and rounds run the
//! CPU code. The kernels work on the Montgomery words Plonky3 stores, so results are bit-identical.

use std::{alloc::Layout, any::TypeId, sync::OnceLock};

use openvm_metal_common::{
    bytes_of, Arg, Batch, HostView, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::{debug, info, info_span};

use super::fractional_sumcheck_gkr::{Frac, FracSumcheckProof};
use crate::{
    proof::GkrLayerClaims,
    prover::{
        error::LogupZerocheckError,
        poly::evals_eq_hypercube,
        sumcheck::{fold_mle_evals, sumcheck_round_poly_evals},
        metal::{fallback, injected_failure, FailPoint, Path, GKR_GPU},
        ColMajorMatrix,
    },
    FiatShamirTranscript, StarkProtocolConfig,
};

type Ef4 = BinomialExtensionField<BabyBear, 4>;
type Words = [u32; 4];

const FRAC_BYTES: usize = 32;
const EF_BYTES: usize = 16;
const GROUP_SIZE: usize = 256;
const MAX_GROUPS: usize = 1024;
/// gkr.metal indexes ef4 values with 32-bit integers; the largest index is 2 * len - 1.
const MAX_LEN: usize = 1 << 31;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct EqStep {
    x: Words,
    half_len: u32,
    _pad: [u32; 3],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct RoundParams {
    lambda: Words,
    r: Words,
    half_len: u32,
    _pad: [u32; 3],
}

// SAFETY: only u32 fields, and the sizes below show there is no padding.
unsafe impl Pod for EqStep {}
unsafe impl Pod for RoundParams {}
const _: () = assert!(std::mem::size_of::<EqStep>() == 32);
const _: () = assert!(std::mem::size_of::<RoundParams>() == 48);

/// Byte sizes of one GPU GKR run. [`plan`] makes one only for inputs the kernels handle, with
/// every buffer within the device limit.
struct GkrPlan {
    input_bytes: usize,
    tree_bytes: usize,
    eq_bytes: [usize; 3],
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
        eq_bytes: [len / 2, len / 4, len / 8].map(|n| n * EF_BYTES),
        partials_bytes: 3 * MAX_GROUPS * EF_BYTES,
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
        let simd = ctx.simd_width("gkr_round_partials");
        let group = ctx.max_group_size("gkr_round_partials");
        let ok = simd == 32 && group >= GROUP_SIZE;
        if !ok {
            tracing::warn!(simd, group, "openvm-metal: GKR needs 32-wide SIMD groups; using the CPU");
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
    let buf = match injected_failure(FailPoint::GkrInput).and_then(|()| ctx.pooled(plan.input_bytes))
    {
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
    assert!(m.fractional_sum == c.fractional_sum, "gkr_metal_check: fractional_sum differs");
    assert_eq!(m.claims_per_layer.len(), c.claims_per_layer.len());
    for (layer, (a, b)) in m.claims_per_layer.iter().zip(&c.claims_per_layer).enumerate() {
        assert!(a == b, "gkr_metal_check: claims differ at layer {layer}");
    }
    assert_eq!(m.sumcheck_polys.len(), c.sumcheck_polys.len());
    for (layer, (a, b)) in m.sumcheck_polys.iter().zip(&c.sumcheck_polys).enumerate() {
        assert_eq!(a.len(), b.len(), "gkr_metal_check: round count differs at layer {layer}");
        for (round, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x == y, "gkr_metal_check: layer {layer} round {round} differs");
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

fn from_words<EF: 'static>(value: Words) -> EF {
    // SAFETY: as in `words`.
    unsafe { std::mem::transmute_copy(&value) }
}

fn add_words<EF: PrimeCharacteristicRing + Copy + 'static>(a: Words, b: Words) -> Words {
    words(from_words::<EF>(a) + from_words::<EF>(b))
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
    eq: [PooledBuffer; 3],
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
        let [e0, e1, e2] = plan.eq_bytes;
        Ok(Self {
            leaves: ctx.buffer_view(words)?,
            tree: ctx.pooled(plan.tree_bytes)?,
            eq: [ctx.pooled(e0)?, ctx.pooled(e1)?, ctx.pooled(e2)?],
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
    let min = ctx.min_gpu_len;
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
                    &[child, Arg::Buf(&bufs.tree, level_offset(i)), Arg::Bytes(bytes_of(&n))],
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
    for round in 1..total_rounds {
        let eval_size = 1usize << round;
        let lambda = transcript.sample_ext();
        debug!(gkr_round = round, %lambda);

        let mut round_polys_eval = Vec::with_capacity(round);
        let mut rho = Vec::with_capacity(round);
        let (pq_j_evals, _) = if eval_size < 2 * min {
            // Small layer: the CPU code, verbatim.
            assert!(!gpu_started, "openvm-metal: small GKR layer after a GPU layer");
            let segment = level(round + 1);
            let mut pq = SC::EF::zero_vec(4 * eval_size);
            for x in 0..eval_size {
                pq[x] = segment[2 * x].p;
                pq[eval_size + x] = segment[2 * x].q;
                pq[2 * eval_size + x] = segment[2 * x + 1].p;
                pq[3 * eval_size + x] = segment[2 * x + 1].q;
            }
            cpu_rounds::<SC, TS>(
                transcript,
                ColMajorMatrix::new(pq, 4),
                ColMajorMatrix::new(evals_eq_hypercube(&xi_prev), 1),
                lambda,
                round,
                &mut round_polys_eval,
                &mut rho,
            )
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
                lambda,
                round,
                &mut round_polys_eval,
                &mut rho,
            )?
        };
        claims_per_layer.push(GkrLayerClaims::<SC> {
            p_xi_0: pq_j_evals.column(0)[0],
            q_xi_0: pq_j_evals.column(1)[0],
            p_xi_1: pq_j_evals.column(2)[0],
            q_xi_1: pq_j_evals.column(3)[0],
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

/// The remaining sumcheck rounds of a layer on the CPU, exactly as the reference code runs them.
/// `pq` has the four columns (p0, q0, p1, q1) and `eq` one column, both of height 2^rounds.
fn cpu_rounds<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    mut pq: ColMajorMatrix<SC::EF>,
    mut eq: ColMajorMatrix<SC::EF>,
    lambda: SC::EF,
    rounds: usize,
    round_polys_eval: &mut Vec<[SC::EF; 3]>,
    rho: &mut Vec<SC::EF>,
) -> (ColMajorMatrix<SC::EF>, ColMajorMatrix<SC::EF>) {
    for k in 0..rounds {
        let [s_evals] = sumcheck_round_poly_evals(
            rounds - k,
            3,
            &[eq.as_view(), pq.as_view()],
            |_x, _y, row| {
                let eq_xi = row[0][0];
                let &[p_j0, q_j0, p_j1, q_j1] = row[1].as_slice() else {
                    unreachable!("pq_j_evals always has 4 columns")
                };
                let p_prev = p_j0 * q_j1 + p_j1 * q_j0;
                let q_prev = q_j0 * q_j1;
                [eq_xi * (p_prev + lambda * q_prev)]
            },
        );
        let s_evals: [SC::EF; 3] = s_evals.try_into().unwrap();
        for &eval in &s_evals {
            transcript.observe_ext(eval);
        }
        round_polys_eval.push(s_evals);
        let r = transcript.sample_ext();
        pq = fold_mle_evals(pq, r);
        eq = fold_mle_evals(eq, r);
        rho.push(r);
    }
    (pq, eq)
}

/// The partial sums of one sumcheck round over `half` row pairs starting at `rows`.
fn dispatch_partials<'b>(
    batch: &mut Batch<'_, 'b>,
    partials: &'b MetalBuffer,
    rows: (&'b MetalBuffer, usize),
    eq: &'b MetalBuffer,
    lambda: Words,
    half: usize,
) {
    let prm = RoundParams {
        lambda,
        r: [0; 4],
        half_len: half as u32,
        _pad: [0; 3],
    };
    // SAFETY: `rows` holds 2 * half four-wide rows from its offset and `eq` 2 * half values (see
    // `Buffers`); at most MAX_GROUPS groups write three sums each into `partials`.
    unsafe {
        batch.dispatch_groups(
            "gkr_round_partials",
            &[
                Arg::Buf(rows.0, rows.1),
                Arg::Buf(eq, 0),
                Arg::Buf(partials, 0),
                Arg::Bytes(bytes_of(&prm)),
            ],
            half.div_ceil(GROUP_SIZE).min(MAX_GROUPS),
            GROUP_SIZE,
        )
    };
}

/// One GKR layer whose 2^n rows start at `source` (four-wide rows, as tree levels are stored).
/// Fold outputs go to the tree at the two byte offsets in `scratch` (see [`Buffers`]).
#[allow(clippy::too_many_arguments)]
fn gpu_layer<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    ctx: &MetalContext,
    bufs: &Buffers<'_>,
    source: (&MetalBuffer, usize),
    scratch: [usize; 2],
    transcript: &mut TS,
    xi_prev: &[SC::EF],
    lambda: SC::EF,
    n: usize,
    round_polys_eval: &mut Vec<[SC::EF; 3]>,
    rho: &mut Vec<SC::EF>,
) -> Result<(ColMajorMatrix<SC::EF>, ColMajorMatrix<SC::EF>), MetalError> {
    let min = ctx.min_gpu_len;
    let lambda_words = words(lambda);

    // eq(xi_prev, .) on H_n, built in place by doubling, then the first round's partial sums.
    let mut rows: (&MetalBuffer, usize) = source;
    let mut eq: &MetalBuffer = &bufs.eq[0];
    let mut height = 1usize << n;
    // SAFETY: no GPU work is pending on this buffer.
    unsafe { bufs.eq[0].as_mut_slice::<Words>()[0] = words(SC::EF::ONE) };
    ctx.run(|batch| {
        for (i, &x) in xi_prev.iter().enumerate() {
            let step = EqStep {
                x: words(x),
                half_len: 1 << i,
                _pad: [0; 3],
            };
            // SAFETY: step i writes eq values [2^i, 2^(i+1)); xi_prev has n values, and eq[0]
            // holds 2^(log_n - 1) >= 2^n.
            unsafe {
                batch.dispatch(
                    "gkr_eq_step",
                    &[Arg::Buf(&bufs.eq[0], 0), Arg::Bytes(bytes_of(&step))],
                    1 << i,
                )
            };
        }
        dispatch_partials(batch, &bufs.partials, rows, eq, lambda_words, height / 2);
    })?;

    // Each round: sum the partials, sample r, then fold and (if the next round also runs here)
    // compute its partials in the same command buffer.
    let mut k = 0;
    loop {
        let half = height / 2;
        let groups = half.div_ceil(GROUP_SIZE).min(MAX_GROUPS);
        // SAFETY: the GPU work finished.
        let sums = unsafe { &bufs.partials.as_slice::<Words>()[..3 * groups] };
        let mut s_words = [[0u32; 4]; 3];
        for group in sums.chunks_exact(3) {
            for i in 0..3 {
                s_words[i] = add_words::<SC::EF>(s_words[i], group[i]);
            }
        }
        let s_evals: [SC::EF; 3] = s_words.map(from_words);
        for &eval in &s_evals {
            transcript.observe_ext(eval);
        }
        round_polys_eval.push(s_evals);
        let r = transcript.sample_ext();
        rho.push(r);
        debug!(gkr_round = n, sumcheck_round = k, %r);
        injected_failure(FailPoint::GkrMidway)?;

        let dst_rows: (&MetalBuffer, usize) = (&bufs.tree, scratch[k % 2]);
        let dst_eq: &MetalBuffer = &bufs.eq[1 + k % 2];
        let next = k + 1 < n && half >= 2 * min;
        let prm = RoundParams {
            lambda: lambda_words,
            r: words(r),
            half_len: half as u32,
            _pad: [0; 3],
        };
        ctx.run(|batch| {
            // SAFETY: `half` output rows and eq values fit the scratch level and eq buffer that
            // `Buffers` sized for this fold; the source holds 2 * half of each.
            unsafe {
                batch.dispatch(
                    "gkr_fold",
                    &[
                        Arg::Buf(rows.0, rows.1),
                        Arg::Buf(eq, 0),
                        Arg::Buf(dst_rows.0, dst_rows.1),
                        Arg::Buf(dst_eq, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    half,
                )
            };
            if next {
                dispatch_partials(batch, &bufs.partials, dst_rows, dst_eq, lambda_words, half / 2);
            }
        })?;
        rows = dst_rows;
        eq = dst_eq;
        height = half;
        k += 1;
        if !next {
            break;
        }
    }

    // Hand the rest of the layer to the CPU code.
    // SAFETY: the GPU work finished; the slices are read only.
    let row_words: &[Words] = unsafe {
        let all = rows.0.as_slice::<Words>();
        &all[rows.1 / EF_BYTES..rows.1 / EF_BYTES + 4 * height]
    };
    let eq_words: &[Words] = unsafe { &eq.as_slice::<Words>()[..height] };
    let mut pq = SC::EF::zero_vec(4 * height);
    for x in 0..height {
        for c in 0..4 {
            pq[c * height + x] = from_words(row_words[4 * x + c]);
        }
    }
    let eq_col = eq_words.iter().map(|&w| from_words(w)).collect();
    Ok(cpu_rounds::<SC, TS>(
        transcript,
        ColMajorMatrix::new(pq, 4),
        ColMajorMatrix::new(eq_col, 1),
        lambda,
        n - k,
        round_polys_eval,
        rho,
    ))
}
