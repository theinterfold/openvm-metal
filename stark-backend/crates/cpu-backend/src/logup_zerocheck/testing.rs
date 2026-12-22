//! openvm-metal: test entry points (not part of the prover). They run the MLE rounds of one trace
//! on the CPU (the fused pass and the original code) and on the GPU, and compare every round.

use std::iter;

use itertools::Itertools;
use openvm_stark_backend::{
    air_builders::symbolic::{SymbolicConstraints, SymbolicConstraintsDag},
    prover::metal,
    StarkProtocolConfig,
};
use p3_field::{ExtensionField, PrimeCharacteristicRing, TwoAdicField};
use p3_matrix::dense::RowMajorMatrix;
use p3_util::log2_strict_usize;

use super::{
    eq_tree, fold_ple_evals_rowmajor, fused, ple_weights, program, tree_level, EfMat,
    RowMajorEvalHelper, Sels,
};

/// One trace: the DAG, its public values and the trace parts (the preprocessed trace first if
/// `has_preprocessed`, then the cached mains, the common main last), all of one height.
pub struct RoundsCase<'a, SC: StarkProtocolConfig> {
    pub dag: &'a SymbolicConstraintsDag<SC::F>,
    pub public_values: Vec<SC::F>,
    pub parts: Vec<RowMajorMatrix<SC::F>>,
    pub has_preprocessed: bool,
    pub needs_next: bool,
    pub l_skip: usize,
    /// The sumcheck's degree bound: the evaluations are at `X = 1..=sp_deg`.
    pub sp_deg: usize,
    /// Negative control: the GPU gets a wrong root weight, which the comparison must catch.
    pub corrupt_gpu: bool,
}

/// The proof's challenges: `xi` has at least `l_skip + n` values (`n` = log height - `l_skip`),
/// `r` has `n + 1` (`r[0]` folds the PLE, `r[k]` the MLE round `k`), `eq_3bs` one per interaction.
pub struct RoundsChallenges<EF> {
    pub xi: Vec<EF>,
    pub r: Vec<EF>,
    pub lambda: EF,
    pub beta: EF,
    pub eq_3bs: Vec<EF>,
}

/// How a [`check_gpu_rounds`] run went.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RoundsOutcome {
    /// The fused CPU pass took the trace (it refuses some shapes).
    pub fused: bool,
    /// MLE rounds the GPU evaluated and the comparison covered.
    pub gpu_rounds: usize,
}

/// Runs the PLE fold and every MLE round of the trace and compares, per round, the fused CPU
/// pass, the original CPU code and (when it takes the trace) the GPU: the zerocheck, numerator
/// and denominator evaluations at `X = 1..=sp_deg`. `Err` describes the first difference.
pub fn check_gpu_rounds<SC>(
    case: &RoundsCase<'_, SC>,
    ch: &RoundsChallenges<SC::EF>,
) -> Result<RoundsOutcome, String>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    let l_skip = case.l_skip;
    let sp_deg = case.sp_deg;
    let widths = case.parts.iter().map(|m| m.width).collect_vec();
    let height = case.parts[0].values.len() / case.parts[0].width;
    let log_height = log2_strict_usize(height);
    let n = log_height.saturating_sub(l_skip);
    if ch.r.len() != n + 1 || ch.xi.len() < l_skip + n {
        return Err("challenges: r or xi too short".into());
    }
    let prog = program::compile(
        case.dag,
        &case.public_values,
        &widths,
        case.has_preprocessed,
        case.needs_next,
    )
    .ok_or("the program does not compile")?;
    let symbolic = SymbolicConstraints::from(case.dag);
    let (pre, rest) = if case.has_preprocessed {
        (Some(&case.parts[0]), &case.parts[1..])
    } else {
        (None, &case.parts[..])
    };
    let helper = RowMajorEvalHelper::<SC> {
        constraints_dag: &case.dag.constraints,
        interactions: symbolic.interactions,
        public_values: case.public_values.clone(),
        preprocessed_trace: pre,
        needs_next: case.needs_next,
        constraint_degree: sp_deg as u8,
        program: None,
    };
    let mut views: Vec<(&RowMajorMatrix<SC::F>, bool)> = Vec::new();
    for m in pre.into_iter().chain(rest) {
        views.push((m, false));
        if case.needs_next {
            views.push((m, true));
        }
    }
    let view_widths = views.iter().map(|(m, _)| m.width).collect_vec();

    let lambda_pows = ch
        .lambda
        .powers()
        .take(prog.n_constraints.max(1))
        .collect_vec();
    let max_msg = case
        .dag
        .interactions
        .iter()
        .map(|i| i.message.len())
        .max()
        .unwrap_or(0);
    let beta_pows = ch.beta.powers().take(max_msg + 1).collect_vec();
    let eq_3bs = &ch.eq_3bs;
    let has_logup = !case.dag.interactions.is_empty();

    // CPU state after the PLE fold.
    let weights = ple_weights::<SC::F, SC::EF>(l_skip, ch.r[0]);
    let mut mats = views
        .iter()
        .map(|&(m, rot)| fold_ple_evals_rowmajor(l_skip, m, rot, &weights))
        .collect_vec();
    let mut sels = Sels::fold_ple(l_skip, log_height as isize - l_skip as isize, &weights);
    let tree = eq_tree(&ch.xi[l_skip..l_skip + n]);

    // GPU state.
    let mut gpu_program = fused::gpu_program(
        &prog,
        case.needs_next,
        &view_widths,
        sp_deg,
        &lambda_pows,
        eq_3bs,
        &beta_pows,
    );
    if case.corrupt_gpu {
        if let Some((program, _)) = &mut gpu_program {
            if let Some(w) = program.weights.iter_mut().find_map(|w| w.first_mut()) {
                w[0] += SC::EF::ONE;
            }
        }
    }
    let gpu_info = gpu_program.as_ref().map(|(p, consts)| (p.n_x, *consts));
    let mut trees: Vec<Vec<SC::EF>> = vec![vec![]; n + 1];
    trees[n] = tree.clone();
    let trace = metal::ZcTrace {
        mats: views
            .iter()
            .map(|&(m, rot)| metal::ZcMat {
                values: &m.values,
                width: m.width,
                rot,
            })
            .collect(),
        height,
        program: gpu_program.map(|(p, _)| p),
    };
    let mut gpu = metal::zerocheck_fold_ple(l_skip, &[Some(trace)], &weights, &trees);
    let gpu_eval = gpu.as_ref().is_some_and(|g| g.eval_ready());

    let mut outcome = RoundsOutcome::default();
    for round in 1..=n {
        let log_num_y = n - round;
        let num_y = 1usize << log_num_y;
        let eq_xi = tree_level(&tree, log_num_y);
        let mat_refs = mats.iter().map(EfMat::row_major).collect_vec();
        let fused_evals = fused::mle_trace(
            &prog,
            &mat_refs,
            &sels,
            case.needs_next,
            eq_xi,
            num_y,
            sp_deg,
            &lambda_pows,
            eq_3bs,
            &beta_pows,
        );
        // The original code.
        let sels_matrix = sels.matrix(2 * num_y);
        let parts_vec: Vec<&RowMajorMatrix<SC::EF>> =
            iter::once(&sels_matrix).chain(mats.iter()).collect();
        let [zc] = crate::row_major_ops::sumcheck_round_poly_evals_rm(
            log_num_y + 1,
            sp_deg,
            &parts_vec,
            |_x, y, row_parts| [eq_xi[y] * helper.acc_constraints(row_parts, &lambda_pows)],
        );
        let [numer, denom] = if has_logup {
            crate::row_major_ops::sumcheck_round_poly_evals_rm(
                log_num_y + 1,
                sp_deg,
                &parts_vec,
                |_x, y, row_parts| {
                    helper
                        .acc_interactions(row_parts, &beta_pows, eq_3bs)
                        .map(|v| eq_xi[y] * v)
                },
            )
        } else {
            [vec![], vec![]]
        };
        let original = [zc, numer, denom];
        let names = ["zerocheck", "numerator", "denominator"];
        if let Some(fused_evals) = &fused_evals {
            outcome.fused = true;
            for k in 0..3 {
                if (k == 0 || has_logup) && fused_evals[k] != original[k] {
                    return Err(format!(
                        "round {round}: fused {} differs from the original",
                        names[k]
                    ));
                }
            }
        }
        if gpu_eval {
            let g = gpu.as_mut().unwrap();
            if round > 1 {
                g.defer_fold(ch.r[round - 1]);
            }
            let out = g
                .eval_round(&[[sels.first, sels.last]])
                .map_err(|e| format!("round {round}: the GPU round failed: {e}"))?;
            let sums = out[0]
                .as_ref()
                .ok_or("the GPU did not evaluate the trace")?;
            let (n_x, consts) = gpu_info.unwrap();
            let got = fused::mle_finish::<SC::F, SC::EF>(n_x, sp_deg, consts, |x, k| sums[x][k]);
            for k in 0..3 {
                if (k == 0 || has_logup) && got[k] != original[k] {
                    return Err(format!(
                        "round {round}: GPU {} differs from the original",
                        names[k]
                    ));
                }
            }
            outcome.gpu_rounds += 1;
        }
        // The CPU fold with r[round], for the next round.
        mats = crate::row_major_ops::batch_fold_mle_evals_rm(mats, ch.r[round]);
        sels.fold(ch.r[round]);
    }
    Ok(outcome)
}

/// How a [`check_gpu_round0`] run went.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Round0Outcome {
    /// The fused CPU pass took the trace.
    pub fused: bool,
    /// The GPU took the trace and its polynomials were compared.
    pub gpu: bool,
}

/// Runs round 0 of the trace by the original CPU code, the fused pass and the GPU, and compares
/// the polynomials (`q` of the zerocheck, the LogUp numerator and denominator, before the
/// post-processing). The constraint degree is `case.sp_deg`; `ch.xi` has at least `l_skip + n`
/// values, `ch.eq_3bs` one per interaction.
pub fn check_gpu_round0<SC>(
    case: &RoundsCase<'_, SC>,
    ch: &RoundsChallenges<SC::EF>,
) -> Result<Round0Outcome, String>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    let l_skip = case.l_skip;
    let d = case.sp_deg;
    let widths = case.parts.iter().map(|m| m.width).collect_vec();
    let height = case.parts[0].values.len() / case.parts[0].width;
    let log_height = log2_strict_usize(height);
    let n = log_height.saturating_sub(l_skip);
    if ch.xi.len() < l_skip + n {
        return Err("challenges: xi too short".into());
    }
    let prog = program::compile(
        case.dag,
        &case.public_values,
        &widths,
        case.has_preprocessed,
        case.needs_next,
    )
    .ok_or("the program does not compile")?;
    let symbolic = SymbolicConstraints::from(case.dag);
    let (pre, rest) = if case.has_preprocessed {
        (Some(&case.parts[0]), &case.parts[1..])
    } else {
        (None, &case.parts[..])
    };
    let helper = RowMajorEvalHelper::<SC> {
        constraints_dag: &case.dag.constraints,
        interactions: symbolic.interactions,
        public_values: case.public_values.clone(),
        preprocessed_trace: pre,
        needs_next: case.needs_next,
        constraint_degree: d as u8,
        program: None,
    };
    let mut views: Vec<(&RowMajorMatrix<SC::F>, bool)> = Vec::new();
    for m in pre.into_iter().chain(rest) {
        views.push((m, false));
        if case.needs_next {
            views.push((m, true));
        }
    }
    let lambda_pows = ch
        .lambda
        .powers()
        .take(prog.n_constraints.max(1))
        .collect_vec();
    let max_msg = case
        .dag
        .interactions
        .iter()
        .map(|i| i.message.len())
        .max()
        .unwrap_or(0);
    let beta_pows = ch.beta.powers().take(max_msg + 1).collect_vec();
    let eq_3bs = &ch.eq_3bs;
    let has_logup = !case.dag.interactions.is_empty();
    let tree = eq_tree(&ch.xi[l_skip..l_skip + n]);
    let eq_xi = tree_level(&tree, n);

    // The original code.
    let sels_cm = super::selector_matrix::<SC::F>(l_skip, log_height as isize - l_skip as isize);
    let q = super::sumcheck_uni_round0_zerocheck_packed::<SC>(
        l_skip,
        n,
        d - 1,
        &views,
        &sels_cm,
        &helper,
        eq_xi,
        &lambda_pows,
    );
    let [numer, denom] = if has_logup {
        super::sumcheck_uni_round0_batch::<SC::F, SC::EF, _, 2>(
            l_skip,
            n,
            d,
            &views,
            &sels_cm,
            |_z, x, row_parts| {
                let eq = eq_xi[x];
                let [numer, denom] = helper.acc_interactions(row_parts, &beta_pows, eq_3bs);
                [eq * numer, eq * denom]
            },
        )
    } else {
        [(); 2].map(|_| openvm_stark_backend::poly_common::UnivariatePoly::new(vec![]))
    };
    let original = [q, numer, denom];
    let names = ["zerocheck", "numerator", "denominator"];
    let mut outcome = Round0Outcome::default();

    let parts_refs = case.parts.iter().collect_vec();
    let fused_polys = fused::round0_trace(
        &prog,
        l_skip,
        &parts_refs,
        eq_xi,
        d,
        &lambda_pows,
        eq_3bs,
        &beta_pows,
    );
    if let Some((q, [numer, denom])) = &fused_polys {
        outcome.fused = true;
        let fused = [q, numer, denom];
        for k in 0..3 {
            if fused[k].coeffs() != original[k].coeffs() {
                return Err(format!("fused {} differs from the original", names[k]));
            }
        }
    }

    // The GPU.
    let Some((mut program, finish)) = fused::round0_gpu_program(
        &prog,
        l_skip,
        &widths,
        height,
        d,
        &lambda_pows,
        eq_3bs,
        &beta_pows,
    ) else {
        return Ok(outcome);
    };
    if case.corrupt_gpu {
        let weight = program
            .tapes
            .iter_mut()
            .flatten()
            .flat_map(|t| t.weights.iter_mut())
            .find_map(|w| w.first_mut());
        if let Some(w) = weight {
            w[0] += SC::EF::ONE;
        }
    }
    let trace = metal::Round0Trace {
        parts: case
            .parts
            .iter()
            .map(|m| (m.values.as_slice(), m.width))
            .collect(),
        height,
        eq: eq_xi,
        program,
    };
    let out = metal::zerocheck_round0(&[Some(trace)]);
    let Some(acc) = &out[0] else {
        return Ok(outcome);
    };
    let l = 1usize << l_skip;
    let (q, [numer, denom]) = fused::round0_finish::<SC::F, SC::EF>(
        l_skip,
        d,
        finish.n_zc,
        finish.n_lu,
        finish.has_logup,
        finish.consts,
        |c, z, kind| acc[(c * l + z) * 3 + kind],
    );
    let gpu = [&q, &numer, &denom];
    for k in 0..3 {
        if gpu[k].coeffs() != original[k].coeffs() {
            return Err(format!("GPU {} differs from the original", names[k]));
        }
    }
    outcome.gpu = true;
    Ok(outcome)
}
