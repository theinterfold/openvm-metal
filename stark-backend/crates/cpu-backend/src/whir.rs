//! Optimized WHIR opening prover for the CPU backend.
//!
//! Key optimizations over the shared `prove_whir_opening`:
//! - Uses allocation-free `eval_to_coeff_cpu` for MLE conversion
//! - Parallelized sumcheck inner loop and folding
//! - Fused w_evals accumulation without intermediate vector allocation
//! - Early drop of large intermediate data structures

use itertools::Itertools;
use openvm_stark_backend::{
    hasher::MerkleHasher,
    poly_common::Squarable,
    proof::{MerkleProof, WhirProof},
    prover::{
        error::WhirProverError,
        metal::{whir_start, DigestLayers, WhirState},
        poly::{evals_eq_hypercube, evals_mobius_eq_hypercube, Mle},
        MatrixDimensions,
    },
    FiatShamirTranscript, StarkProtocolConfig, WhirConfig,
};
use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::{BasedVectorSpace, ExtensionField, Field, PrimeCharacteristicRing, TwoAdicField};
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;
use tracing::instrument;

use crate::{
    device::eval_to_coeff_cpu,
    merkle::{
        build_digest_layers, cpu_digest_layers, hash_rows_packed_babybear, hash_rows_with_padding,
        metal_digest_layers, reinterpret_vec, same_layers, CpuMerkleTree,
    },
    pcs_data::StoredMatrix,
    two_adic::DftTwiddles,
};

/// Optimized WHIR opening prover for the CPU backend.
///
/// Same protocol as `prove_whir_opening` in stark-backend, but with:
/// - Allocation-free MLE conversion via `eval_to_coeff_cpu`
/// - Parallelized sumcheck evaluation and folding
/// - Fused w_evals accumulation (no intermediate Vec allocation)
/// - Early memory deallocation
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[instrument(name = "prove_whir_opening_cpu", skip_all)]
pub fn prove_whir_opening_cpu<SC, TS>(
    transcript: &mut TS,
    hasher: &SC::Hasher,
    l_skip: usize,
    log_blowup: usize,
    whir_params: &WhirConfig,
    committed_mats: &[(&StoredMatrix<SC::F>, &CpuMerkleTree<SC::F, SC::Digest>)],
    u: &[SC::EF],
) -> Result<WhirProof<SC>, WhirProverError>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField + Ord,
    SC::EF: TwoAdicField + ExtensionField<SC::F> + Ord,
    TS: FiatShamirTranscript<SC>,
{
    // PoW grinding before μ batching challenge.
    let mu_pow_witness = transcript.grind(whir_params.mu_pow_bits);

    let mu: SC::EF = transcript.sample_ext();
    let total_width: usize = committed_mats.iter().map(|(mat, _)| mat.width()).sum();
    let mu_powers: Vec<SC::EF> = mu.powers().take(total_width).collect_vec();

    let height = committed_mats[0].0.height();
    debug_assert!(committed_mats.iter().all(|(mat, _)| mat.height() == height));
    let mut m = log2_strict_usize(height);

    let k_whir = whir_params.k;
    let num_whir_rounds = whir_params.num_whir_rounds();
    let num_sumcheck_rounds = whir_params.num_sumcheck_rounds();
    let twiddles = DftTwiddles::new(l_skip);

    // openvm-metal: the sumcheck in coefficient/moment form, on the GPU while the state is long
    // enough. `None`: the evaluation form below runs on the CPU (with the batched MLE on the GPU
    // when available).
    let mut cm: Option<CmState<SC::F, SC::EF>> = {
        let mats = committed_mats
            .iter()
            .map(|(mat, _)| (&mat.values[..], mat.width()))
            .collect_vec();
        CmState::start(&mats, &mu_powers, u, l_skip, || {
            f_evals_cpu::<SC>(committed_mats, &mu_powers, &twiddles, m, false)
        })
    };

    // Phases 1 and 2: the batched MLE f = sum_j mu^j * mle_j (openvm-metal: on the GPU when
    // available).
    let (mut f_evals, mut w_evals): (Vec<SC::EF>, Vec<SC::EF>) = if cm.is_some() {
        (vec![], vec![])
    } else {
        (
            metal_f_evals::<SC>(committed_mats, &mu_powers, l_skip, &twiddles).unwrap_or_else(
                || f_evals_cpu::<SC>(committed_mats, &mu_powers, &twiddles, m, true),
            ),
            evals_mobius_eq_hypercube(u),
        )
    };

    let mut whir_sumcheck_polys: Vec<[SC::EF; 2]> = Vec::with_capacity(num_sumcheck_rounds);
    let mut codeword_commits = vec![];
    let mut ood_values = vec![];
    let mut initial_round_opened_rows: Vec<Vec<Vec<Vec<SC::F>>>> =
        vec![vec![]; committed_mats.len()];
    let mut initial_round_merkle_proofs: Vec<Vec<MerkleProof<SC::Digest>>> =
        vec![vec![]; committed_mats.len()];
    let mut codeword_opened_values: Vec<Vec<Vec<SC::EF>>> = Vec::with_capacity(num_whir_rounds - 1);
    let mut codeword_merkle_proofs: Vec<Vec<MerkleProof<SC::Digest>>> =
        Vec::with_capacity(num_whir_rounds - 1);
    let mut folding_pow_witnesses = Vec::with_capacity(num_sumcheck_rounds);
    let mut query_phase_pow_witnesses = Vec::with_capacity(num_whir_rounds);
    let mut rs_tree: Option<CpuMerkleTree<SC::EF, SC::Digest>> = None;
    let mut log_rs_domain_size = m + log_blowup;
    let mut final_poly = None;

    for (whir_round, round_params) in whir_params.rounds.iter().enumerate() {
        let is_last_round = whir_round == num_whir_rounds - 1;

        // Sumcheck rounds with parallelized evaluation and folding
        tracing::info_span!("whir_sumcheck", round = whir_round).in_scope(|| {
            for round in 0..k_whir {
                let s_deg = 2;
                let hypercube_dim = m - round - 1;

                // Parallelized sumcheck evaluation
                let s_evals: Vec<SC::EF> = if let Some(cm) = &cm {
                    cm.round_evals().to_vec()
                } else {
                    debug_assert_eq!(f_evals.len(), 1 << (m - round));
                    (1..=s_deg)
                        .map(|x_idx| {
                            let x: SC::F = SC::F::from_usize(x_idx);
                            (0..(1usize << hypercube_dim))
                                .into_par_iter()
                                .map(|y| {
                                    let f_0 = f_evals[y << 1];
                                    let f_1 = f_evals[(y << 1) + 1];
                                    let f_x = f_0 + (f_1 - f_0) * x;
                                    let w_0 = w_evals[y << 1];
                                    let w_1 = w_evals[(y << 1) + 1];
                                    let w_x = w_0 + (w_1 - w_0) * x;
                                    f_x * w_x
                                })
                                .sum::<SC::EF>()
                        })
                        .collect()
                };

                for &eval in &s_evals {
                    transcript.observe_ext(eval);
                }
                whir_sumcheck_polys.push(s_evals.try_into().unwrap());

                folding_pow_witnesses.push(transcript.grind(whir_params.folding_pow_bits));
                let alpha: SC::EF = transcript.sample_ext();

                if let Some(cm) = &mut cm {
                    cm.fold(alpha, round + 1 < k_whir);
                    continue;
                }
                // Parallelized folding
                let half = f_evals.len() / 2;
                let new_f: Vec<SC::EF> = (0..half)
                    .into_par_iter()
                    .map(|y| {
                        let eval_0 = f_evals[y << 1];
                        let eval_1 = f_evals[(y << 1) + 1];
                        eval_0 + alpha * (eval_1 - eval_0)
                    })
                    .collect();
                let new_w: Vec<SC::EF> = (0..half)
                    .into_par_iter()
                    .map(|y| {
                        let eval_0 = w_evals[y << 1];
                        let eval_1 = w_evals[(y << 1) + 1];
                        eval_0 + alpha * (eval_1 - eval_0)
                    })
                    .collect();
                f_evals = new_f;
                w_evals = new_w;
            }
        });

        // Build g_mle from folded evaluations; in coefficient form they are `g`'s coefficients.
        let g_mle = cm.is_none().then(|| Mle::from_evaluations(&f_evals));
        let g_coeffs: &[SC::EF] = match (&cm, &g_mle) {
            (Some(cm), _) => cm.f(),
            (None, Some(g_mle)) => g_mle.coeffs(),
            (None, None) => unreachable!(),
        };
        let (g_tree, z_0) = if !is_last_round {
            let g_tree =
                tracing::info_span!("whir_dft_merkle", round = whir_round).in_scope(|| {
                    // openvm-metal: the codeword and its tree on the GPU when available.
                    if let Some(tree) =
                        metal_g_tree::<SC>(hasher, g_coeffs, log_rs_domain_size - 1, 1 << k_whir)
                    {
                        return tree;
                    }
                    let dft = Radix2DitParallel::default();
                    let mut g_padded = g_coeffs.to_vec();
                    debug_assert_eq!(g_padded.len(), 1 << (m - k_whir));
                    g_padded.resize(1 << (log_rs_domain_size - 1), SC::EF::ZERO);
                    let g_rs = dft.dft(g_padded);
                    build_ef_merkle_tree_packed::<SC>(hasher, g_rs, 1 << k_whir)
                });
            let g_commit = g_tree.root()?;
            transcript.observe_commit(g_commit);
            codeword_commits.push(g_commit);

            let z_0: SC::EF = transcript.sample_ext();
            debug_assert_eq!(g_coeffs.len(), 1 << (m - k_whir));
            let g_opened_value = eval_coeffs_at_power(g_coeffs, z_0);
            transcript.observe_ext(g_opened_value);
            ood_values.push(g_opened_value);

            (Some(g_tree), Some(z_0))
        } else {
            let coeffs = g_coeffs.to_vec();
            for coeff in &coeffs {
                transcript.observe_ext(*coeff);
            }
            final_poly = Some(coeffs);
            (None, None)
        };

        // Query phase
        let omega: SC::F = SC::F::two_adic_generator(log_rs_domain_size - k_whir);
        let num_queries = round_params.num_queries;
        let mut query_indices = Vec::with_capacity(num_queries);
        query_phase_pow_witnesses.push(transcript.grind(whir_params.query_phase_pow_bits));
        for _ in 0..num_queries {
            let index = transcript.sample_bits(log_rs_domain_size - k_whir);
            query_indices.push(index as usize);
        }
        let mut zs = Vec::with_capacity(num_queries);
        if !is_last_round {
            codeword_opened_values.push(vec![]);
            codeword_merkle_proofs.push(vec![]);
        }
        for (query_idx, index) in query_indices.into_iter().enumerate() {
            let z_i = omega.exp_u64(index as u64);
            zs.push(z_i);

            let depth = log_rs_domain_size.saturating_sub(k_whir);
            if whir_round == 0 {
                #[allow(clippy::needless_range_loop)]
                for com_idx in 0..committed_mats.len() {
                    debug_assert_eq!(initial_round_merkle_proofs[com_idx].len(), query_idx);
                    let tree = &committed_mats[com_idx].1;
                    assert_eq!(tree.backing_matrix().height(), 1 << log_rs_domain_size);
                    let opened_rows = tree.get_opened_rows(index)?;
                    initial_round_opened_rows[com_idx].push(opened_rows);
                    debug_assert_eq!(tree.proof_depth(), depth);
                    let proof = tree.query_merkle_proof(index)?;
                    debug_assert_eq!(proof.len(), depth);
                    initial_round_merkle_proofs[com_idx].push(proof);
                }
            } else {
                let tree: &CpuMerkleTree<SC::EF, SC::Digest> = rs_tree.as_ref().unwrap();
                assert_eq!(tree.backing_matrix().width(), 1);
                let opened_rows = tree
                    .get_opened_rows(index)?
                    .into_iter()
                    .flatten()
                    .collect_vec();
                codeword_opened_values[whir_round - 1].push(opened_rows);
                debug_assert_eq!(tree.proof_depth(), depth);
                let proof = tree.query_merkle_proof(index)?;
                debug_assert_eq!(proof.len(), depth);
                codeword_merkle_proofs[whir_round - 1].push(proof);
            }
        }
        rs_tree = g_tree;

        let gamma: SC::EF = transcript.sample_ext();

        if !is_last_round {
            // Fused w_evals accumulation without intermediate allocation
            tracing::info_span!("whir_w_evals_accum", round = whir_round).in_scope(|| {
                let z_0 = z_0.unwrap();
                if let Some(cm) = &mut cm {
                    cm.accumulate(z_0, gamma, &zs);
                    return;
                }
                // openvm-metal: on the GPU when available; `w_evals` changes only on success.
                let reference =
                    openvm_stark_backend::prover::metal::check_enabled().then(|| w_evals.clone());
                if openvm_stark_backend::prover::metal::whir_w_accumulate(
                    &mut w_evals,
                    z_0,
                    gamma,
                    &zs,
                )
                .is_some()
                {
                    if let Some(mut cpu) = reference {
                        let _span = tracing::info_span!("whir_w_metal_check").entered();
                        w_evals_accumulate_cpu::<SC>(&mut cpu, z_0, gamma, &zs);
                        assert!(cpu == w_evals, "whir_w_metal_check: GPU w_evals differ");
                        tracing::info!(len = cpu.len(), "whir_w_metal_check: Metal matches CPU");
                    }
                    return;
                }
                w_evals_accumulate_cpu::<SC>(&mut w_evals, z_0, gamma, &zs);
            });
        }

        m -= k_whir;
        log_rs_domain_size -= 1;
    }

    Ok(WhirProof::<SC> {
        mu_pow_witness,
        whir_sumcheck_polys,
        codeword_commits,
        ood_values,
        folding_pow_witnesses,
        query_phase_pow_witnesses,
        initial_round_opened_rows,
        initial_round_merkle_proofs,
        codeword_opened_values,
        codeword_merkle_proofs,
        final_poly: final_poly.ok_or(WhirProverError::FinalPolyNone)?,
    })
}

/// The CPU batched MLE: every column through `eval_to_coeff_cpu` and `coeffs_to_evals`, then
/// `f[i] = sum_j mu^j * mle_j[i]`. Without `zeta`, the multilinear coefficients of that `f`.
fn f_evals_cpu<SC>(
    committed_mats: &[(&StoredMatrix<SC::F>, &CpuMerkleTree<SC::F, SC::Digest>)],
    mu_powers: &[SC::EF],
    twiddles: &DftTwiddles<SC::F>,
    m: usize,
    zeta: bool,
) -> Vec<SC::EF>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField,
    SC::EF: ExtensionField<SC::F>,
{
    // Phase 1: MLE conversion using allocation-free eval_to_coeff_cpu
    let mles: Vec<Vec<SC::F>> = tracing::info_span!("whir_mle_conversion").in_scope(|| {
        committed_mats
            .par_iter()
            .flat_map(|(mat, _)| {
                mat.par_columns().map(|col| {
                    let mut x = eval_to_coeff_cpu(col, twiddles);
                    if zeta {
                        Mle::coeffs_to_evals_inplace(&mut x);
                    }
                    x
                })
            })
            .collect()
    });

    // Phase 2: Batch into f_evals, then drop mles to free ~300MB
    tracing::info_span!("whir_f_evals_batch").in_scope(|| {
        (0..1usize << m)
            .into_par_iter()
            .map(|i| {
                mles.iter()
                    .zip(mu_powers.iter())
                    .fold(SC::EF::ZERO, |acc, (mle_j, mu_j)| acc + *mu_j * mle_j[i])
            })
            .collect()
    })
}

/// openvm-metal: the batched MLE on the GPU. `None`: use the CPU code.
fn metal_f_evals<SC>(
    committed_mats: &[(&StoredMatrix<SC::F>, &CpuMerkleTree<SC::F, SC::Digest>)],
    mu_powers: &[SC::EF],
    l_skip: usize,
    twiddles: &DftTwiddles<SC::F>,
) -> Option<Vec<SC::EF>>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField,
    SC::EF: ExtensionField<SC::F>,
{
    let mats = committed_mats
        .iter()
        .map(|(mat, _)| (&mat.values[..], mat.width()))
        .collect_vec();
    let f = tracing::info_span!("whir_mle_conversion").in_scope(|| {
        openvm_stark_backend::prover::metal::whir_batched_mle(&mats, mu_powers, l_skip)
    })?;
    if openvm_stark_backend::prover::metal::check_enabled() {
        let _span = tracing::info_span!("whir_mle_metal_check").entered();
        let m = log2_strict_usize(f.len());
        let cpu = f_evals_cpu::<SC>(committed_mats, mu_powers, twiddles, m, true);
        assert!(cpu == f, "whir_mle_metal_check: GPU batched MLE differs");
        tracing::info!(len = f.len(), "whir_mle_metal_check: Metal matches CPU");
    }
    Some(f)
}

/// openvm-metal: WHIR's `g` codeword (`coeffs` zero-padded to `2^log_rows`, DFT) on the GPU, and
/// its Merkle tree when the GPU has `hasher`'s hash (else the CPU hashes the GPU's codeword).
/// `None`: use the CPU code.
fn metal_g_tree<SC>(
    hasher: &SC::Hasher,
    coeffs: &[SC::EF],
    log_rows: usize,
    rows_per_query: usize,
) -> Option<CpuMerkleTree<SC::EF, SC::Digest>>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField + Ord,
    SC::EF: TwoAdicField + ExtensionField<SC::F> + Ord,
{
    if std::any::TypeId::of::<SC::F>() != std::any::TypeId::of::<BabyBear>() {
        return None;
    }
    let out = openvm_stark_backend::prover::metal::ef4_codeword::<SC::EF, SC::Digest>(
        openvm_stark_backend::prover::metal::gpu_hasher(hasher),
        coeffs,
        log_rows,
        rows_per_query,
    )?;
    let g_rs = out.rows;
    // SAFETY: ef4_codeword returned Some, so SC::EF is BinomialExtensionField<BabyBear, 4>,
    // #[repr(C)] over [BabyBear; 4], so the codeword is 4 BabyBear values per row (and SC::F is
    // BabyBear, since the field of the Merkle hasher's leaves is the GPU hash's).
    let bb_rows: &[SC::F] =
        unsafe { std::slice::from_raw_parts(g_rs.as_ptr().cast::<SC::F>(), g_rs.len() * 4) };
    let layers = match out.layers {
        Some(layers) => layers,
        None => DigestLayers::from_vecs(cpu_digest_layers(
            hasher,
            bb_rows,
            4,
            g_rs.len(),
            rows_per_query,
        )),
    };
    if openvm_stark_backend::prover::metal::check_enabled() {
        let _span = tracing::info_span!("whir_codeword_metal_check").entered();
        let mut cpu = coeffs.to_vec();
        cpu.resize(1 << log_rows, SC::EF::ZERO);
        let cpu = Radix2DitParallel::default().dft(cpu);
        assert!(
            cpu[..] == g_rs[..],
            "whir_codeword_metal_check: GPU codeword differs"
        );
        // SAFETY: as above.
        let cpu_bb: &[SC::F] =
            unsafe { std::slice::from_raw_parts(cpu.as_ptr().cast::<SC::F>(), cpu.len() * 4) };
        let cpu_layers = DigestLayers::from_vecs(cpu_digest_layers(
            hasher,
            cpu_bb,
            4,
            cpu.len(),
            rows_per_query,
        ));
        assert!(
            same_layers(&cpu_layers, &layers),
            "whir_codeword_metal_check: GPU Merkle layers differ"
        );
        tracing::info!(
            rows = cpu.len(),
            "whir_codeword_metal_check: Metal matches CPU"
        );
    }
    let backing_matrix = StoredMatrix::new(g_rs, 1);
    // SAFETY: the layers are the Merkle tree of `g_rs` (OPENVM_METAL_CHECK tests this).
    Some(unsafe { CpuMerkleTree::from_stores(backing_matrix, layers, rows_per_query) })
}

/// `sum_i coeffs[i] z^i`: the value of the multilinear polynomial with these coefficients at
/// `(z, z^2, z^4, ...)`, as `Mle::eval_at_point` computes it in `N log N / 2` products. Chunked
/// Horner needs about `N` products and one parallel pass.
fn eval_coeffs_at_power<EF: Field>(coeffs: &[EF], z: EF) -> EF {
    const LOG_CHUNK: usize = 10;
    let horner = |c: &[EF], x: EF| c.iter().rev().fold(EF::ZERO, |acc, &v| acc * x + v);
    if coeffs.len() <= 1 << LOG_CHUNK {
        return horner(coeffs, z);
    }
    let partial: Vec<EF> = coeffs
        .par_chunks(1 << LOG_CHUNK)
        .map(|chunk| horner(chunk, z))
        .collect();
    horner(&partial, z.exp_power_of_2(LOG_CHUNK))
}

/// Largest `log2(len)` of `w_evals` that [`w_evals_accumulate_small`] handles.
const MAX_LOG_SMALL_W: usize = 16;

/// `prod_j (bit j of x ? z[j] : 1 - z[j])` for every `x < 2^z.len()`, times `scale`.
fn eq_table<F: Field>(z: &[F], scale: F) -> Vec<F> {
    let mut eq = vec![scale];
    for &zj in z {
        let one_minus = F::ONE - zj;
        let mut next = Vec::with_capacity(eq.len() * 2);
        next.extend(eq.iter().map(|&e| e * one_minus));
        next.extend(eq.iter().map(|&e| e * zj));
        eq = next;
    }
    eq
}

/// [`w_evals_accumulate_cpu`] for short `w_evals` (`2^dim` values, `dim <= MAX_LOG_SMALL_W`) in
/// one parallel loop over rows. With `i = a + 2^lo b`, `eq(z, i) = eq_lo(z)[a] eq_hi(z)[b]`, so
/// each point needs two tables of `2^(dim / 2)` values instead of a pass over all of `w_evals`.
fn w_evals_accumulate_small<F, EF>(w_evals: &mut [EF], z_0: EF, gamma: EF, zs: &[F])
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    let dim = log2_strict_usize(w_evals.len());
    debug_assert!(dim <= MAX_LOG_SMALL_W);
    let lo_bits = dim / 2;
    let n_lo = 1usize << lo_bits;
    let z0_pows: Vec<EF> = z_0.exp_powers_of_2().take(dim).collect_vec();
    let lo0 = eq_table(&z0_pows[..lo_bits], gamma);
    let hi0 = eq_table(&z0_pows[lo_bits..], EF::ONE);
    // Per base-field point: gamma^(q + 2) eq_lo[a] and eq_hi[b].
    let (glo, ehi): (Vec<Vec<EF>>, Vec<Vec<F>>) = zs
        .iter()
        .zip(gamma.powers().skip(2))
        .map(|(&z, g)| {
            let pows: Vec<F> = z.exp_powers_of_2().take(dim).collect_vec();
            let lo = eq_table(&pows[..lo_bits], F::ONE);
            let hi = eq_table(&pows[lo_bits..], F::ONE);
            (lo.into_iter().map(|e| g * e).collect_vec(), hi)
        })
        .unzip();
    add_factored(w_evals, n_lo, &lo0, &hi0, &glo, &ehi);
}

/// `w[a + n_lo b] += lo0[a] hi0[b] + sum_q glo[q][a] ehi[q][b]`, in one parallel loop over rows.
fn add_factored<F: Field, EF: ExtensionField<F>>(
    w: &mut [EF],
    n_lo: usize,
    lo0: &[EF],
    hi0: &[EF],
    glo: &[Vec<EF>],
    ehi: &[Vec<F>],
) {
    w.par_chunks_mut(n_lo).enumerate().for_each(|(b, row)| {
        let h0 = hi0[b];
        for (w, &l0) in row.iter_mut().zip(lo0) {
            *w += l0 * h0;
        }
        for (glo_q, ehi_q) in glo.iter().zip(ehi) {
            let h = ehi_q[b];
            for (w, &g) in row.iter_mut().zip(glo_q) {
                *w += g * h;
            }
        }
    });
}

/// The sumcheck state in coefficient/moment form on the host: `f` as multilinear coefficients and
/// `w` as moments `m[T] = sum_{x superset of T} w(x)`. Then `sum_x f(x) w(x) = sum_T f[T] m[T]`,
/// and with the lowest variable first, pairs `(c0, c1)` and `(m0, m1)` give the round polynomial
/// at 1 and 2 as `(c0 + c1) m1` and `(c0 + 2 c1) (3 m1 - m0)`, and the fold at `alpha` as
/// `c0 + alpha c1` and `(1 - alpha) m0 + (2 alpha - 1) m1`. These are the values the evaluation
/// form gives; the GPU keeps the same state (`WhirState`).
struct CmHost<EF> {
    f: Vec<EF>,
    m: Vec<EF>,
}

/// Below this many values the host loops run on one thread.
const SERIAL_LEN: usize = 1 << 12;

impl<EF: Field> CmHost<EF> {
    fn round_evals(&self) -> [EF; 2] {
        let pair = |f: &[EF], m: &[EF]| {
            let f1 = f[0] + f[1];
            let f2 = f1 + f[1];
            let m2 = m[1].double() + m[1] - m[0];
            (f1 * m[1], f2 * m2)
        };
        let add = |a: (EF, EF), b: (EF, EF)| (a.0 + b.0, a.1 + b.1);
        let zero = (EF::ZERO, EF::ZERO);
        let (s1, s2) = if self.f.len() <= SERIAL_LEN {
            (self.f.chunks_exact(2).zip(self.m.chunks_exact(2)))
                .map(|(f, m)| pair(f, m))
                .fold(zero, add)
        } else {
            (self.f.par_chunks_exact(2).zip(self.m.par_chunks_exact(2)))
                .map(|(f, m)| pair(f, m))
                .reduce(|| zero, add)
        };
        [s1, s2]
    }

    fn fold(&mut self, alpha: EF) {
        let beta0 = EF::ONE - alpha;
        let beta1 = alpha.double() - EF::ONE;
        let fold_f = |c: &[EF]| c[0] + alpha * c[1];
        let fold_m = |m: &[EF]| beta0 * m[0] + beta1 * m[1];
        if self.f.len() <= SERIAL_LEN {
            self.f = self.f.chunks_exact(2).map(fold_f).collect();
            self.m = self.m.chunks_exact(2).map(fold_m).collect();
        } else {
            self.f = self.f.par_chunks_exact(2).map(fold_f).collect();
            self.m = self.m.par_chunks_exact(2).map(fold_m).collect();
        }
    }

    /// `m[T] += gamma z_0^T + sum_q gamma^(q + 2) zs[q]^T`, with `T` read as a number: the moments
    /// of `gamma eq(z_0, .) + sum_q gamma^(q + 2) eq(zs[q], .)`.
    fn accumulate<F: Field>(&mut self, z_0: EF, gamma: EF, zs: &[F])
    where
        EF: ExtensionField<F>,
    {
        let dim = log2_strict_usize(self.m.len());
        let lo_bits = dim / 2;
        let (n_lo, n_hi) = (1usize << lo_bits, 1usize << (dim - lo_bits));
        let lo0 = z_0.powers().take(n_lo).map(|p| p * gamma).collect_vec();
        let hi0 = z_0
            .exp_power_of_2(lo_bits)
            .powers()
            .take(n_hi)
            .collect_vec();
        let (glo, ehi): (Vec<Vec<EF>>, Vec<Vec<F>>) = zs
            .iter()
            .zip(gamma.powers().skip(2))
            .map(|(&z, g)| {
                let lo = z.powers().take(n_lo).map(|p| g * p).collect_vec();
                let hi = z.exp_power_of_2(lo_bits).powers().take(n_hi).collect_vec();
                (lo, hi)
            })
            .unzip();
        add_factored(&mut self.m, n_lo, &lo0, &hi0, &glo, &ehi);
    }
}

/// The sumcheck state of the resident path: on the GPU while it is long enough, then on the host.
struct CmState<F: Field + 'static, EF: ExtensionField<F>> {
    inner: Option<Cm<F, EF>>,
    /// `OPENVM_METAL_CHECK=1`: the same state kept on the host, compared after every step.
    shadow: Option<CmHost<EF>>,
}

enum Cm<F: Field + 'static, EF: ExtensionField<F>> {
    Gpu(WhirState<F, EF>),
    Host(CmHost<EF>),
}

impl<F: TwoAdicField, EF: ExtensionField<F>> CmState<F, EF> {
    /// The state after the batched MLE on the GPU, or `None` (the evaluation-form code runs).
    fn start(
        mats: &[(&[F], usize)],
        mu_powers: &[EF],
        u: &[EF],
        l_skip: usize,
        reference: impl FnOnce() -> Vec<EF>,
    ) -> Option<Self> {
        let state = whir_start(mats, mu_powers, u, l_skip)?;
        let shadow = openvm_stark_backend::prover::metal::check_enabled().then(|| {
            let _span = tracing::info_span!("whir_state_metal_check").entered();
            let shadow = CmHost {
                f: reference(),
                m: evals_eq_hypercube(u),
            };
            assert!(
                state.f() == shadow.f && state.m() == shadow.m,
                "whir_state_metal_check: GPU initial state differs"
            );
            shadow
        });
        Some(Self {
            inner: Some(Cm::Gpu(state)),
            shadow,
        })
    }

    fn f(&self) -> &[EF] {
        match self.inner.as_ref().unwrap() {
            Cm::Gpu(s) => s.f(),
            Cm::Host(h) => &h.f,
        }
    }

    fn m(&self) -> &[EF] {
        match self.inner.as_ref().unwrap() {
            Cm::Gpu(s) => s.m(),
            Cm::Host(h) => &h.m,
        }
    }

    fn round_evals(&self) -> [EF; 2] {
        let evals = match self.inner.as_ref().unwrap() {
            Cm::Gpu(s) => s.round_evals(),
            Cm::Host(h) => h.round_evals(),
        };
        if let Some(shadow) = &self.shadow {
            assert!(
                shadow.round_evals() == evals,
                "whir_state_metal_check: GPU round polynomial differs"
            );
        }
        evals
    }

    /// Folds at `alpha`; `next`: the next sumcheck round is of the same state (no `w` update in
    /// between), so the GPU may compute its partial sums now.
    fn fold(&mut self, alpha: EF, next: bool) {
        self.inner = Some(match self.inner.take().unwrap() {
            Cm::Gpu(mut s) => {
                if s.fold(alpha, next) {
                    Cm::Gpu(s)
                } else {
                    let (f, m) = s.into_host();
                    let mut h = CmHost { f, m };
                    h.fold(alpha);
                    Cm::Host(h)
                }
            }
            Cm::Host(mut h) => {
                h.fold(alpha);
                Cm::Host(h)
            }
        });
        self.check_shadow(|shadow| shadow.fold(alpha), "fold");
    }

    fn accumulate(&mut self, z_0: EF, gamma: EF, zs: &[F]) {
        self.inner = Some(match self.inner.take().unwrap() {
            Cm::Gpu(mut s) => {
                if s.accumulate(z_0, gamma, zs) {
                    Cm::Gpu(s)
                } else {
                    let (f, m) = s.into_host();
                    let mut h = CmHost { f, m };
                    h.accumulate(z_0, gamma, zs);
                    Cm::Host(h)
                }
            }
            Cm::Host(mut h) => {
                h.accumulate(z_0, gamma, zs);
                Cm::Host(h)
            }
        });
        self.check_shadow(|shadow| shadow.accumulate(z_0, gamma, zs), "moments");
    }

    /// Applies a step to the shadow state and compares it with the state.
    fn check_shadow(&mut self, step: impl FnOnce(&mut CmHost<EF>), what: &str) {
        let Some(mut shadow) = self.shadow.take() else {
            return;
        };
        step(&mut shadow);
        assert!(
            self.f() == shadow.f && self.m() == shadow.m,
            "whir_state_metal_check: GPU {what} differs"
        );
        tracing::info!(
            len = shadow.f.len(),
            "whir_state_metal_check: {what} matches CPU"
        );
        self.shadow = Some(shadow);
    }
}

/// The CPU `w_evals` update: `w += gamma eq(z_0) + sum_i gamma^(i + 2) eq(zs[i])`.
fn w_evals_accumulate_cpu<SC: StarkProtocolConfig>(
    w_evals: &mut [SC::EF],
    z_0: SC::EF,
    gamma: SC::EF,
    zs: &[SC::F],
) where
    SC::F: TwoAdicField,
    SC::EF: ExtensionField<SC::F>,
{
    if w_evals.len() <= 1 << MAX_LOG_SMALL_W {
        return w_evals_accumulate_small(w_evals, z_0, gamma, zs);
    }
    // z_0 is in extension field — must use EF arithmetic
    w_evals_accumulate_ef::<SC>(w_evals, z_0, gamma);
    // z_i values are in base field — use base field eq + EF accumulate
    for (&z_i, gamma_pow) in zs.iter().zip(gamma.powers().skip(2)) {
        w_evals_accumulate_base::<SC>(w_evals, z_i, gamma_pow);
    }
}

/// w_evals accumulation when z is in the extension field.
/// Computes eq evaluations in EF and accumulates into w_evals.
fn w_evals_accumulate_ef<SC: StarkProtocolConfig>(w_evals: &mut [SC::EF], z: SC::EF, gamma: SC::EF)
where
    SC::EF: ExtensionField<SC::F>,
{
    let dim = log2_strict_usize(w_evals.len());
    let z_pows: Vec<SC::EF> = z.exp_powers_of_2().take(dim).collect_vec();
    let len = w_evals.len();

    let mut eq = SC::EF::zero_vec(len);
    eq[0] = gamma;
    fill_eq_evals(&mut eq, &z_pows);
    w_evals
        .par_iter_mut()
        .zip(eq.par_iter())
        .for_each(|(w, e)| {
            *w += *e;
        });
}

/// Optimized w_evals accumulation when z is in the base field.
/// Computes eq evaluations in base field F (F×F is ~4x cheaper than EF×EF),
/// then multiplies by gamma (EF×F) and accumulates into w_evals.
fn w_evals_accumulate_base<SC: StarkProtocolConfig>(w_evals: &mut [SC::EF], z: SC::F, gamma: SC::EF)
where
    SC::F: TwoAdicField,
    SC::EF: ExtensionField<SC::F>,
{
    let dim = log2_strict_usize(w_evals.len());
    let z_pows: Vec<SC::F> = z.exp_powers_of_2().take(dim).collect_vec();
    let len = w_evals.len();

    // Compute eq evaluations entirely in base field F (cheap F×F multiplies)
    let mut eq = SC::F::zero_vec(len);
    eq[0] = SC::F::ONE;
    fill_eq_evals(&mut eq, &z_pows);
    // Accumulate: w_evals[i] += gamma * eq[i]  (EF × F, not EF × EF)
    w_evals
        .par_iter_mut()
        .zip(eq.par_iter())
        .for_each(|(w, e)| {
            *w += gamma * *e;
        });
}

fn fill_eq_evals<F: TwoAdicField>(eq: &mut [F], z_pows: &[F]) {
    for (j, &z_j) in z_pows.iter().enumerate() {
        let one_minus_z = F::ONE - z_j;
        let step = 1usize << j;
        let span = step << 1;
        let active_len = 2usize << j;
        if active_len >= 1024 {
            eq[..active_len]
                .par_chunks_exact_mut(span)
                .for_each(|chunk| {
                    let (lo_half, hi_half) = chunk.split_at_mut(step);
                    for (lo, hi) in lo_half.iter_mut().zip(hi_half.iter_mut()) {
                        let prev = *lo;
                        *hi = prev * z_j;
                        *lo = prev * one_minus_z;
                    }
                });
        } else {
            for i in (0..active_len).step_by(span) {
                for k in 0..step {
                    let prev = eq[i + k];
                    eq[i + k] = prev * one_minus_z;
                    eq[i + k + step] = prev * z_j;
                }
            }
        }
    }
}

/// Build a Merkle tree from extension field codeword values using packed SIMD hashing.
fn build_ef_merkle_tree_packed<SC>(
    hasher: &SC::Hasher,
    g_rs: Vec<SC::EF>,
    rows_per_query: usize,
) -> CpuMerkleTree<SC::EF, SC::Digest>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField + Ord,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    use std::any::TypeId;

    let height = g_rs.len();
    let num_leaves = height.next_power_of_two();
    let ef_width = SC::D_EF;

    // openvm-metal: leaf hashes and layers on the GPU when available, for BabyBear's degree-4
    // extension only: its elements are four contiguous BabyBear values without padding.
    let metal_layers = (TypeId::of::<SC::F>() == TypeId::of::<BabyBear>()
        && TypeId::of::<SC::EF>()
            == TypeId::of::<p3_field::extension::BinomialExtensionField<BabyBear, 4>>())
    .then(|| {
        // The width is the concrete degree 4, not the overridable SC::D_EF.
        const EF4_WIDTH: usize = 4;
        // SAFETY: SC::F is BabyBear and SC::EF is BinomialExtensionField<BabyBear, 4>,
        // #[repr(C)] over [BabyBear; 4], so g_rs is height * 4 BabyBear values.
        let base_vals: &[SC::F] = unsafe {
            std::slice::from_raw_parts(g_rs.as_ptr().cast::<SC::F>(), height * EF4_WIDTH)
        };
        tracing::info_span!("merkle_tree")
            .in_scope(|| metal_digest_layers(hasher, base_vals, EF4_WIDTH, height, rows_per_query))
    })
    .flatten();
    if let Some(layers) = metal_layers {
        let backing_matrix = p3_matrix::dense::RowMajorMatrix::new(g_rs, 1);
        // SAFETY: the GPU layers equal the CPU layers (OPENVM_METAL_CHECK tests this).
        return unsafe { CpuMerkleTree::from_raw_parts(backing_matrix, layers, rows_per_query) };
    }

    // Phase 1: Leaf hashing — packed SIMD for BabyBear, allocation-free fallback otherwise.
    let row_hashes: Vec<SC::Digest> = tracing::info_span!("merkle_tree").in_scope(|| {
        if TypeId::of::<SC::F>() == TypeId::of::<BabyBear>()
            && TypeId::of::<SC::Digest>() == TypeId::of::<[BabyBear; 8]>()
        {
            // SAFETY: BinomialExtensionField<BabyBear, 4> is #[repr(C)] with value: [BabyBear; 4],
            // so the memory layout is contiguous BabyBear values.
            let bb_vals: &[BabyBear] = unsafe {
                std::slice::from_raw_parts(g_rs.as_ptr().cast::<BabyBear>(), height * ef_width)
            };
            let bb_digests = hash_rows_packed_babybear(bb_vals, ef_width, height, num_leaves);
            // SAFETY: TypeId checks guarantee SC::Digest = [BabyBear; 8].
            unsafe { reinterpret_vec(bb_digests) }
        } else {
            let zero_row = vec![SC::F::ZERO; ef_width];
            hash_rows_with_padding(
                num_leaves,
                height,
                |r| hasher.hash_slice(g_rs[r].as_basis_coefficients_slice()),
                || hasher.hash_slice(&zero_row),
            )
        }
    });

    // Phase 2: Build Merkle digest layers using shared helper.
    let layers = build_digest_layers::<SC::F, SC::Hasher>(row_hashes, rows_per_query, hasher);

    let backing_matrix = p3_matrix::dense::RowMajorMatrix::new(g_rs, 1);
    // SAFETY: layers were just computed as correct Merkle hashes over backing_matrix.
    unsafe { CpuMerkleTree::from_raw_parts(backing_matrix, layers, rows_per_query) }
}

#[cfg(test)]
mod tests {
    use p3_field::extension::BinomialExtensionField;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::*;

    type EF = BinomialExtensionField<BabyBear, 4>;

    fn rand_f(rng: &mut StdRng) -> BabyBear {
        BabyBear::from_u64(rng.random())
    }

    fn rand_ef(rng: &mut StdRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rand_f(rng))
    }

    #[test]
    fn coeffs_at_power_matches_mle_evaluation() {
        let mut rng = StdRng::seed_from_u64(1);
        for log_n in [0, 1, 4, 10, 11, 14] {
            let coeffs: Vec<EF> = (0..1usize << log_n).map(|_| rand_ef(&mut rng)).collect();
            let z = rand_ef(&mut rng);
            let point: Vec<EF> = z.exp_powers_of_2().take(log_n).collect();
            // The multilinear form: coeffs[i] times the product of point[j] over the set bits j.
            let expected = coeffs.iter().enumerate().fold(EF::ZERO, |acc, (i, &c)| {
                acc + (0..log_n)
                    .filter(|j| (i >> j) & 1 == 1)
                    .fold(c, |t, j| t * point[j])
            });
            assert_eq!(eval_coeffs_at_power(&coeffs, z), expected, "log_n {log_n}");
        }
    }

    #[test]
    fn small_w_update_matches_eq_products() {
        let mut rng = StdRng::seed_from_u64(2);
        for dim in 0..=MAX_LOG_SMALL_W {
            for points in [0, 1, 7, 81] {
                let len = 1usize << dim;
                let mut w: Vec<EF> = (0..len).map(|_| rand_ef(&mut rng)).collect();
                let z_0 = rand_ef(&mut rng);
                let gamma = rand_ef(&mut rng);
                let zs: Vec<BabyBear> = (0..points).map(|_| rand_f(&mut rng)).collect();
                let mut expected = w.clone();
                // eq(z, i) = prod_j (bit j of i ? z^(2^j) : 1 - z^(2^j)), term by term.
                for (i, e) in expected.iter_mut().enumerate() {
                    let eq = |z: EF| {
                        z.exp_powers_of_2()
                            .take(dim)
                            .enumerate()
                            .fold(EF::ONE, |acc, (j, p)| {
                                acc * if (i >> j) & 1 == 1 { p } else { EF::ONE - p }
                            })
                    };
                    *e += gamma * eq(z_0);
                    for (&z, g) in zs.iter().zip(gamma.powers().skip(2)) {
                        *e += g * eq(EF::from(z));
                    }
                }
                w_evals_accumulate_small(&mut w, z_0, gamma, &zs);
                assert_eq!(w, expected, "dim {dim}, points {points}");
            }
        }
    }
}
