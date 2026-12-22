//! The batched stacked reduction of the CPU backend (with its GPU passes) against the original
//! algorithm, at every call of the trait the driver makes: `s_0`, each round's values, and the
//! final openings. Random layouts with traces below `l_skip`, rotations on and off, several
//! commitments, and partially filled last columns. Its own binary: `OPENVM_METAL_CHECK=1` is read
//! once per process, and makes the prover compare each GPU pass with its CPU code.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    p3_field::{BasedVectorSpace, PrimeCharacteristicRing},
    prover::{
        metal::{stats, test_hooks::set_fail_point, FailPoint},
        stacked_pcs::stacked_commit,
        stacked_reduction::{StackedReductionCpu, StackedReductionProver},
        ColMajorMatrix, ReferenceDevice,
    },
    test_utils::test_system_params_small,
    StarkProtocolConfig,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::BabyBearPoseidon2Config,
    openvm_cpu_backend::{
        merkle::CpuMerkleTree, stacked_reduction::StackedReductionCpuNew, CpuDevice,
    },
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type F = BabyBear;
type SC = BabyBearPoseidon2Config;
type EF = <SC as StarkProtocolConfig>::EF;

fn random_ef(rng: &mut StdRng) -> EF {
    EF::from_basis_coefficients_fn(|_| rng.random::<F>())
}

/// One commitment: matrices as `(log_height, width, needs rotation)`, in any order.
type Commit = Vec<(usize, usize, bool)>;

/// Runs both algorithms side by side and compares every output. Returns the GPU passes and the
/// Metal failures of the new one.
fn run(l_skip: usize, n_stack: usize, commits: &[Commit], seed: u64) -> (u64, u64) {
    let _guard = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    let mut rng = StdRng::seed_from_u64(seed);
    let params = test_system_params_small(l_skip, n_stack, 2);
    let config = SC::default_from_params(params);
    let reference_device = ReferenceDevice::new(config.clone());
    let cpu_device = CpuDevice::new(config.clone());

    let mut ref_data = Vec::new();
    let mut cpu_data = Vec::new();
    let mut need_rot = Vec::new();
    for commit in commits {
        let mut mats: Vec<(usize, usize, bool)> = commit.clone();
        mats.sort_by(|a, b| b.0.cmp(&a.0));
        let traces: Vec<ColMajorMatrix<F>> = mats
            .iter()
            .map(|&(log_height, width, _)| {
                let height = 1usize << log_height;
                ColMajorMatrix::new((0..height * width).map(|_| rng.random()).collect(), width)
            })
            .collect();
        let refs: Vec<&ColMajorMatrix<F>> = traces.iter().collect();
        let (digest, data) =
            stacked_commit(config.hasher(), l_skip, n_stack, 1, 2, &refs).expect("the layout fits");
        // The reduction reads the layout and the matrix only.
        // SAFETY: a one-leaf tree; nothing here reads it.
        let tree = unsafe {
            CpuMerkleTree::from_raw_parts(
                openvm_stark_backend::p3_matrix::dense::RowMajorMatrix::new(vec![F::ZERO], 1),
                vec![vec![digest]],
                1,
            )
        };
        cpu_data.push(
            openvm_stark_sdk::openvm_cpu_backend::pcs_data::CpuStackedPcsData::new(
                data.layout.clone(),
                data.matrix.clone().into(),
                tree,
            ),
        );
        ref_data.push(data);
        need_rot.push(mats.iter().map(|m| m.2).collect::<Vec<_>>());
    }

    let r: Vec<EF> = (0..=n_stack).map(|_| random_ef(&mut rng)).collect();
    let lambda = random_ef(&mut rng);
    let before = stats();
    let mut expected = StackedReductionCpu::new(
        &reference_device,
        ref_data.iter().collect(),
        need_rot.clone(),
        &r,
        lambda,
    );
    let mut actual =
        StackedReductionCpuNew::new(&cpu_device, cpu_data.iter().collect(), need_rot, &r, lambda);

    let (s_0, s_0_new) = (
        expected.batch_sumcheck_uni_round0_poly(),
        actual.batch_sumcheck_uni_round0_poly(),
    );
    assert_eq!(s_0.coeffs(), s_0_new.coeffs(), "s_0");
    let mut u_prev = random_ef(&mut rng);
    expected.fold_ple_evals(u_prev);
    actual.fold_ple_evals(u_prev);
    for round in 1..=n_stack {
        let (e, a) = (
            expected.batch_sumcheck_poly_eval(round, u_prev),
            actual.batch_sumcheck_poly_eval(round, u_prev),
        );
        assert_eq!(e, a, "round {round} values");
        u_prev = random_ef(&mut rng);
        expected.fold_mle_evals(round, u_prev);
        actual.fold_mle_evals(round, u_prev);
    }
    assert_eq!(
        expected.into_stacked_openings(),
        actual.into_stacked_openings(),
        "stacking openings"
    );
    let after = stats();
    (
        after.stacked_gpu - before.stacked_gpu,
        after.stacked_fallback - before.stacked_fallback,
    )
}

/// [`run`] with no Metal failure allowed; returns the GPU passes.
fn check(l_skip: usize, n_stack: usize, commits: &[Commit], seed: u64) -> u64 {
    let (passes, fallbacks) = run(l_skip, n_stack, commits, seed);
    assert_eq!(fallbacks, 0, "Metal failures");
    passes
}

/// A random commitment: `count` matrices of random heights up to the stacked height.
fn random_commit(rng: &mut StdRng, l_skip: usize, n_stack: usize, count: usize) -> Commit {
    (0..count)
        .map(|_| {
            let log_height = rng.random_range(0..=l_skip + n_stack);
            (log_height, rng.random_range(1..=3), rng.random())
        })
        .collect()
}

#[test]
fn matches_the_original_on_random_layouts() {
    let mut rng = StdRng::seed_from_u64(1);
    for (l_skip, n_stack) in [
        (4, 8),
        (4, 5),
        (3, 6),
        (2, 7),
        (5, 4),
        (1, 6),
        (4, 1),
        (4, 0),
    ] {
        for case in 0..3 {
            let commits: Vec<Commit> = (0..1 + case)
                .map(|_| {
                    let count = rng.random_range(1..8);
                    random_commit(&mut rng, l_skip, n_stack, count)
                })
                .collect();
            check(
                l_skip,
                n_stack,
                &commits,
                100 * l_skip as u64 + 10 * n_stack as u64 + case,
            );
        }
    }
}

#[test]
fn matches_with_and_without_rotations_and_short_traces() {
    // Only traces below l_skip, then only rotations, then none.
    check(
        4,
        6,
        &[vec![(0, 2, false), (2, 1, true), (3, 3, false)]],
        11,
    );
    check(4, 6, &[vec![(10, 2, true), (6, 1, true), (4, 1, true)]], 12);
    check(
        4,
        6,
        &[vec![(10, 2, false), (6, 1, false), (3, 1, false)]],
        13,
    );
    // Heights that fill whole columns and a last column that does not.
    check(4, 5, &[vec![(9, 3, true), (8, 1, false), (5, 2, true)]], 14);
    check(2, 6, &[vec![(8, 2, true), (7, 3, false), (1, 4, true)]], 15);
}

#[test]
fn several_commitments_share_heights() {
    // The same heights in different commitments (the preprocessed and cached parts of AIRs), and
    // a commitment too small for the GPU beside large ones.
    let commits = vec![
        vec![(11, 3, true), (8, 2, true), (4, 2, false), (2, 1, true)],
        vec![(8, 1, true)],
        vec![(11, 1, false), (8, 1, false), (3, 1, true)],
        vec![(4, 1, true)],
    ];
    check(4, 8, &commits, 21);
    check(3, 9, &commits, 22);
}

#[test]
fn large_matrices_take_the_gpu_passes() {
    let commits = vec![vec![
        (13, 40, true),
        (12, 3, true),
        (10, 5, false),
        (7, 4, true),
        (5, 6, true),
        (3, 2, false),
    ]];
    for (l_skip, n_stack) in [(4, 9), (3, 10), (5, 8)] {
        let passes = check(l_skip, n_stack, &commits, 30 + l_skip as u64);
        // Round 0, the height groups, and the trace values of at least one height.
        assert!(passes >= 3, "{passes} GPU passes, l_skip {l_skip}");
    }
}

#[test]
fn long_vectors_take_the_parallel_loops() {
    // 2^19 blocks: the folds and round sums split into tasks.
    let commits = vec![vec![(23, 1, true), (20, 1, false), (8, 1, true)]];
    let passes = check(4, 19, &commits, 50);
    assert!(passes >= 3, "{passes} GPU passes");
}

#[test]
fn a_failing_gpu_pass_falls_back_to_the_cpu() {
    let commits = vec![vec![(12, 70, true), (9, 3, true), (3, 1, true)]];
    // Every pass fails after the GPU work, so each runs again on the CPU; the outputs still match.
    set_fail_point(FailPoint::Stacked);
    let result = std::panic::catch_unwind(|| run(4, 8, &commits, 40));
    set_fail_point(FailPoint::None);
    let (passes, fallbacks) = result.expect("the CPU result is the original's");
    assert_eq!(passes, 0);
    assert!(fallbacks >= 3, "{fallbacks} fallbacks");
}
