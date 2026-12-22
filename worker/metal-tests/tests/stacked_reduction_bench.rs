//! Times the stacked reduction of the CPU backend on a segment-sized stacked matrix: `2^24` rows,
//! about 32 columns, ~900 trace columns of mixed heights. Ignored by default (it allocates 2 GiB);
//! run with `-- --ignored --nocapture`. `RUST_LOG=openvm_metal_common=debug` prints the GPU time
//! of each pass, `OPENVM_METAL=0` times the CPU code, and the printed digest of the outputs must
//! be the same across builds.
#![cfg(target_os = "macos")]

use std::{
    hash::{Hash, Hasher},
    time::Instant,
};

use openvm_stark_backend::{
    p3_field::{BasedVectorSpace, PrimeCharacteristicRing},
    p3_maybe_rayon::prelude::*,
    prover::{
        stacked_pcs::StackedLayout, stacked_reduction::StackedReductionProver, ColMajorMatrix,
    },
    test_utils::test_system_params_small,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::BabyBearPoseidon2Config,
    openvm_cpu_backend::{
        merkle::CpuMerkleTree, pcs_data::CpuStackedPcsData,
        stacked_reduction::StackedReductionCpuNew, CpuDevice,
    },
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type F = BabyBear;
type SC = BabyBearPoseidon2Config;
type EF = <SC as openvm_stark_backend::StarkProtocolConfig>::EF;

fn random_ef(rng: &mut StdRng) -> EF {
    EF::from_basis_coefficients_fn(|_| rng.random::<F>())
}

#[test]
#[ignore]
fn segment_sized_stacked_reduction() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();
    let (l_skip, n_stack) = (4usize, 20usize);
    let height = 1usize << (l_skip + n_stack);
    // (log_height, width): ~900 columns, about 2^29 cells.
    let mut mats: Vec<(usize, usize)> = vec![
        (24, 2),
        (23, 6),
        (22, 24),
        (21, 40),
        (20, 60),
        (19, 100),
        (18, 160),
        (17, 160),
        (16, 120),
        (14, 120),
        (12, 60),
        (10, 30),
        (6, 20),
        (3, 10),
        (0, 4),
    ];
    mats.sort_by(|a, b| b.0.cmp(&a.0));
    let layout = StackedLayout::new(
        l_skip,
        l_skip + n_stack,
        mats.iter().map(|&(h, w)| (w, h)).collect(),
    )
    .unwrap();
    let columns: usize = mats.iter().map(|m| m.1).sum();
    let width = layout.width();
    eprintln!("{columns} trace columns, stacked matrix {height} x {width}");

    // Random values in the slices, zero elsewhere, as a commit leaves them.
    let mut values = vec![F::ZERO; height * width];
    values
        .par_chunks_mut(height)
        .enumerate()
        .for_each(|(col, column)| {
            let mut rng = StdRng::seed_from_u64(col as u64);
            for (_, _, s) in layout.sorted_cols.iter().filter(|c| c.2.col_idx == col) {
                for v in &mut column[s.row_idx..s.row_idx + s.len(l_skip)] {
                    *v = rng.random();
                }
            }
        });
    let matrix = ColMajorMatrix::new(values, width);
    let params = test_system_params_small(l_skip, n_stack, 4);
    let config = SC::default_from_params(params);
    let device = CpuDevice::new(config);
    // SAFETY: a one-leaf tree; the reduction does not read it.
    let tree = unsafe {
        CpuMerkleTree::from_raw_parts(
            openvm_stark_backend::p3_matrix::dense::RowMajorMatrix::new(vec![F::ZERO], 1),
            vec![vec![[F::ZERO; 8]]],
            1,
        )
    };
    let data = CpuStackedPcsData::new(layout, matrix.into(), tree);

    let mut rng = StdRng::seed_from_u64(99);
    let need_rot: Vec<bool> = (0..mats.len()).map(|i| i % 2 == 0).collect();
    let r: Vec<EF> = (0..=n_stack).map(|_| random_ef(&mut rng)).collect();
    let lambda = random_ef(&mut rng);
    let us: Vec<EF> = (0..=n_stack).map(|_| random_ef(&mut rng)).collect();

    for run in 0..3 {
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        let mut spans = Vec::new();
        let mut timed = |name: &'static str, f: &mut dyn FnMut()| {
            let start = Instant::now();
            f();
            spans.push((name, start.elapsed().as_secs_f64() * 1e3));
        };
        let total = Instant::now();
        let mut prover = None;
        timed("new", &mut || {
            prover = Some(StackedReductionCpuNew::<SC>::new(
                &device,
                vec![&data],
                vec![need_rot.clone()],
                &r,
                lambda,
            ));
        });
        let mut prover = prover.unwrap();
        let mut s_0 = None;
        timed("round0", &mut || {
            s_0 = Some(prover.batch_sumcheck_uni_round0_poly());
        });
        format!("{:?}", s_0.unwrap().coeffs()).hash(&mut digest);
        timed("fold_ple", &mut || prover.fold_ple_evals(us[0]));
        let (mut eval_ms, mut fold_ms) = (0.0, 0.0);
        for round in 1..=n_stack {
            let start = Instant::now();
            let evals = prover.batch_sumcheck_poly_eval(round, us[round - 1]);
            eval_ms += start.elapsed().as_secs_f64() * 1e3;
            format!("{evals:?}").hash(&mut digest);
            let start = Instant::now();
            prover.fold_mle_evals(round, us[round]);
            let this_fold = start.elapsed().as_secs_f64() * 1e3;
            fold_ms += this_fold;
            if std::env::var_os("STACKED_BENCH_ROUNDS").is_some() {
                eprintln!("    round {round}: fold_mle {this_fold:.1} ms");
            }
        }
        spans.push(("round_eval (all rounds)", eval_ms));
        spans.push(("fold_mle (all rounds)", fold_ms));
        format!("{:?}", prover.into_stacked_openings()).hash(&mut digest);
        eprintln!(
            "run {run}: total {:.0} ms, digest {:016x}",
            total.elapsed().as_secs_f64() * 1e3,
            digest.finish()
        );
        for (name, ms) in spans {
            eprintln!("  {name:>24}: {ms:8.1} ms");
        }
    }
}
