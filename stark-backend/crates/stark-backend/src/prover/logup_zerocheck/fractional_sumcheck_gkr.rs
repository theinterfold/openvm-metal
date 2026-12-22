use std::ops::Add;

use p3_field::{Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::{debug, instrument};

use crate::{
    proof::GkrLayerClaims,
    prover::{
        error::LogupZerocheckError,
        poly::evals_eq_hypercube,
        sumcheck::{fold_mle_evals, sumcheck_round_poly_evals},
        ColMajorMatrix,
    },
    FiatShamirTranscript, StarkProtocolConfig,
};

/// openvm-metal: storage for the GKR input layer, `len` fractions that start as
/// `Frac::default()`. With Metal on and a large enough layer, it lives in a pooled GPU buffer: the
/// GPU reads it in place, and its pages stay mapped from one proof to the next. Otherwise it is a
/// plain `Vec`. Run the GKR on it with [`fractional_sumcheck_input`].
pub struct GkrInputEvals<EF> {
    host: Vec<Frac<EF>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    gpu: Option<(openvm_metal_common::PooledBuffer, usize)>,
    /// The GPU buffer could not be had: the GKR on this input stays on the CPU.
    cpu_only: bool,
}

impl<EF: Field> GkrInputEvals<EF> {
    pub fn zeroed(len: usize) -> Self {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        match super::metal_gkr::pooled_input::<EF>(len) {
            super::metal_gkr::PooledInput::Gpu(gpu) => {
                return Self {
                    host: Vec::new(),
                    gpu: Some(gpu),
                    cpu_only: false,
                }
            }
            super::metal_gkr::PooledInput::Failed => {
                return Self {
                    host: vec![Frac::default(); len],
                    gpu: None,
                    cpu_only: true,
                }
            }
            super::metal_gkr::PooledInput::NotForGpu => {}
        }
        Self {
            host: vec![Frac::default(); len],
            #[cfg(all(feature = "metal", target_os = "macos"))]
            gpu: None,
            cpu_only: false,
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<EF> GkrInputEvals<EF> {
    /// A pooled buffer of `len` fractions, every one of them already written (see
    /// `prover::metal::logup_gkr_input`).
    pub(crate) fn from_pooled(buf: openvm_metal_common::PooledBuffer, len: usize) -> Self {
        assert!(buf.len() >= len * std::mem::size_of::<Frac<EF>>());
        Self {
            host: Vec::new(),
            gpu: Some((buf, len)),
            cpu_only: false,
        }
    }
}

/// [`fractional_sumcheck`] on a [`GkrInputEvals`]: the CPU code when its GPU buffer could not be
/// had (memory is short, so the GPU run would fail too), else the usual dispatch.
pub fn fractional_sumcheck_input<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    evals: &GkrInputEvals<SC::EF>,
    assert_zero: bool,
) -> Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError> {
    if evals.cpu_only {
        return fractional_sumcheck_cpu::<SC, TS>(transcript, evals, assert_zero);
    }
    fractional_sumcheck::<SC, TS>(transcript, evals, assert_zero)
}

impl<EF> std::ops::Deref for GkrInputEvals<EF> {
    type Target = [Frac<EF>];
    fn deref(&self) -> &[Frac<EF>] {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some((buf, len)) = &self.gpu {
            // SAFETY: `pooled_input` made `len` initialized fractions there; no GPU work writes it.
            return unsafe { std::slice::from_raw_parts(buf.contents() as *const Frac<EF>, *len) };
        }
        &self.host
    }
}

impl<EF> std::ops::DerefMut for GkrInputEvals<EF> {
    fn deref_mut(&mut self) -> &mut [Frac<EF>] {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some((buf, len)) = &self.gpu {
            // SAFETY: as in `deref`; `&mut self` makes this the only view.
            return unsafe {
                std::slice::from_raw_parts_mut(buf.contents() as *mut Frac<EF>, *len)
            };
        }
        &mut self.host
    }
}

/// Proof for fractional sumcheck protocol
pub struct FracSumcheckProof<SC: StarkProtocolConfig> {
    /// The fractional sum p_0 / q_0
    pub fractional_sum: (SC::EF, SC::EF),
    /// The claims for p_j(0, rho), p_j(1, rho), q_j(0, rho), and q_j(1, rho) for each layer j > 0.
    pub claims_per_layer: Vec<GkrLayerClaims<SC>>,
    /// Sumcheck polynomials for each layer, for each sumcheck round, given by their evaluations on
    /// {1, 2, 3}.
    pub sumcheck_polys: Vec<Vec<[SC::EF; 3]>>,
}

#[derive(Clone, Copy, Debug, Default, derive_new::new)]
#[repr(C)]
pub struct Frac<EF> {
    // PERF[jpw]: in the initial round, we can keep `p` in base field
    pub p: EF,
    pub q: EF,
}

impl<EF: Field> Add<Frac<EF>> for Frac<EF> {
    type Output = Frac<EF>;

    fn add(self, other: Frac<EF>) -> Self::Output {
        Frac {
            p: self.p * other.q + self.q * other.p,
            q: self.q * other.q,
        }
    }
}

/// Runs the fractional sumcheck protocol using GKR layered circuit.
///
/// # Arguments
/// * `transcript` - The Fiat-Shamir transcript
/// * `evals` - list of `(p, q)` pairs of fractions in projective coordinates representing
///   evaluations on the hypercube
/// * `assert_zero` - Whether to assert that the final sum is zero. If `true`, then the transcript
///   will not observe the numerator of the final sum.
///
/// # Returns
/// The fractional sumcheck proof and the final random evaluation vector.
#[instrument(level = "info", skip_all)]
pub fn fractional_sumcheck<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    evals: &[Frac<SC::EF>],
    assert_zero: bool,
) -> Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        // With OPENVM_METAL_CHECK=1, the CPU code reruns on a copy of the transcript as a check.
        let reference = super::metal_gkr::check_enabled().then(|| transcript.clone());
        if let Some(result) =
            super::metal_gkr::try_fractional_sumcheck::<SC, TS>(transcript, evals, assert_zero)
        {
            if let Some(reference) = reference {
                super::metal_gkr::check_against_cpu(
                    &result,
                    transcript,
                    reference,
                    evals,
                    assert_zero,
                );
            }
            return result;
        }
    }
    fractional_sumcheck_cpu::<SC, TS>(transcript, evals, assert_zero)
}

/// The CPU implementation of [`fractional_sumcheck`]. openvm-metal keeps it as the reference.
pub fn fractional_sumcheck_cpu<SC: StarkProtocolConfig, TS: FiatShamirTranscript<SC>>(
    transcript: &mut TS,
    evals: &[Frac<SC::EF>],
    assert_zero: bool,
) -> Result<(FracSumcheckProof<SC>, Vec<SC::EF>), LogupZerocheckError> {
    if evals.is_empty() {
        return Ok((
            FracSumcheckProof {
                fractional_sum: (SC::EF::ZERO, SC::EF::ONE),
                claims_per_layer: vec![],
                sumcheck_polys: vec![],
            },
            vec![],
        ));
    }
    // total_rounds = l_skip + n_logup
    let total_rounds = log2_strict_usize(evals.len());
    // sumcheck polys for layers j=2,...,total_rounds
    let mut sumcheck_polys = Vec::with_capacity(total_rounds);

    // segment tree: layer i=0,...,total_rounds starts at 2^i (index 0 unused)
    tracing::info!(total_rounds, "gkr_size");
    let tree_span = tracing::info_span!("gkr_tree_build").entered();
    let mut tree_evals: Vec<Frac<SC::EF>> = vec![Frac::default(); 2 << total_rounds];
    tree_evals[(1 << total_rounds)..].copy_from_slice(evals);

    for node_idx in (1..(1 << total_rounds)).rev() {
        tree_evals[node_idx] = tree_evals[2 * node_idx] + tree_evals[2 * node_idx + 1];
    }
    drop(tree_span);
    let _layers_span = tracing::info_span!("gkr_layers").entered();
    let frac_sum = tree_evals[1];
    if assert_zero {
        if frac_sum.p != SC::EF::ZERO {
            return Err(LogupZerocheckError::NonZeroRootSum);
        }
    } else {
        transcript.observe_ext(frac_sum.p);
    }
    transcript.observe_ext(frac_sum.q);

    // Index i is for layer i+1
    let mut claims_per_layer: Vec<GkrLayerClaims<SC>> = Vec::with_capacity(total_rounds);

    // Process each GKR round
    // `j = round + 1` goes from `1, ..., total_rounds`
    //
    // Round `j = 1` is special since "sumcheck" is directly checked by verifier
    claims_per_layer.push(GkrLayerClaims::<SC> {
        p_xi_0: tree_evals[2].p,
        q_xi_0: tree_evals[2].q,
        p_xi_1: tree_evals[3].p,
        q_xi_1: tree_evals[3].q,
    });
    transcript.observe_ext(claims_per_layer[0].p_xi_0);
    transcript.observe_ext(claims_per_layer[0].q_xi_0);
    transcript.observe_ext(claims_per_layer[0].p_xi_1);
    transcript.observe_ext(claims_per_layer[0].q_xi_1);
    let mu_1 = transcript.sample_ext();
    debug!(gkr_round = 0, mu = %mu_1);
    // ξ^{(j-1)}
    let mut xi_prev = vec![mu_1];

    // GKR rounds
    for round in 1..total_rounds {
        // Number of hypercube points
        let eval_size = 1 << round;
        // We apply batch sumcheck to the polynomials
        // \eq(ξ^{(j-1)}, Y) (\hat p_j(0, Y) \hat q_j(1, Y) + \hat p_j(1, Y) \hat q_j(0, Y))
        // \eq(ξ^{(j-1)}, Y) (\hat q_j(0, Y) \hat q_j(1, Y))
        // Note: these are polynomials of degree 3 in each Y_i coordinate.

        // Sample λ_j for batching
        let lambda = transcript.sample_ext();
        debug!(gkr_round = round, %lambda);

        // Columns are p_j0, q_j0, p_j1, q_j1
        // PERF: use a view instead of re-allocating memory
        let mut pq_j_evals = SC::EF::zero_vec(4 * eval_size);
        let segment = &tree_evals[2 * eval_size..4 * eval_size];
        for x in 0..eval_size {
            pq_j_evals[x] = segment[2 * x].p;
            pq_j_evals[eval_size + x] = segment[2 * x].q;
            pq_j_evals[2 * eval_size + x] = segment[2 * x + 1].p;
            pq_j_evals[3 * eval_size + x] = segment[2 * x + 1].q;
        }
        let mut pq_j_evals = ColMajorMatrix::new(pq_j_evals, 4);
        let mut eq_xis = ColMajorMatrix::new(evals_eq_hypercube(&xi_prev), 1);

        // Batch sumcheck where the round polynomials are evaluated at {1, 2, 3}
        let (round_polys_eval, rho) = {
            let n = round;
            let mut round_polys_eval = Vec::with_capacity(n);
            let mut r_vec = Vec::with_capacity(n);

            // Sumcheck rounds: apply fraction addition in projective coordinates to MLEs
            for sumcheck_round in 0..n {
                // Evaluate the univariate polynomial at {1, 2, 3}
                // :projective fraction addition is degree 2, and then another +1 for eq
                let [s_evals] = sumcheck_round_poly_evals(
                    n - sumcheck_round,
                    3,
                    &[eq_xis.as_view(), pq_j_evals.as_view()],
                    |_x, _y, row| {
                        let eq_xi = row[0][0];
                        let &[p_j0, q_j0, p_j1, q_j1] = row[1].as_slice() else {
                            unreachable!("pq_j_evals always has 4 columns")
                        };
                        let p_prev = p_j0 * q_j1 + p_j1 * q_j0;
                        let q_prev = q_j0 * q_j1;
                        // batch using lambda
                        [eq_xi * (p_prev + lambda * q_prev)]
                    },
                );
                let s_evals: [SC::EF; 3] = s_evals.try_into().unwrap();
                for &eval in &s_evals {
                    transcript.observe_ext(eval);
                }
                round_polys_eval.push(s_evals);

                let r_round = transcript.sample_ext();
                pq_j_evals = fold_mle_evals(pq_j_evals, r_round);
                eq_xis = fold_mle_evals(eq_xis, r_round);
                r_vec.push(r_round);
                debug!(gkr_round = round, %sumcheck_round, %r_round);
            }
            (round_polys_eval, r_vec)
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

        // Sample μ_j for reduction to single evaluation point
        let mu = transcript.sample_ext();
        debug!(gkr_round = round, %mu);

        // Update ξ^{(j)} = (μ_j, ρ^{(j-1)})
        xi_prev = [vec![mu], rho].concat();

        sumcheck_polys.push(round_polys_eval);
    }

    Ok((
        FracSumcheckProof {
            fractional_sum: (frac_sum.p, frac_sum.q),
            claims_per_layer,
            sumcheck_polys,
        },
        xi_prev,
    ))
}
