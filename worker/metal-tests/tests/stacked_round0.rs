//! The linear round 0 of the stacked reduction against the original loop it replaces, on random
//! windows: lifted (one block), rotated, without rotations, with blocks narrower than the packed
//! width, several work items per column, and a shape the stacked layout never gives.

use openvm_stark_backend::p3_field::{Field, PrimeCharacteristicRing};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::EF,
    openvm_cpu_backend::stacked_round0::{window_evals, window_evals_reference},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type F = BabyBear;

/// `rot`: per column, whether it has a rotation lambda.
fn check(l_skip: usize, n_lift: usize, rot: &[bool], col_len: Option<usize>, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_skip = 1usize << l_skip;
    let len = col_len.unwrap_or(n_skip << n_lift);
    let cols: Vec<Vec<F>> = rot
        .iter()
        .map(|_| (0..len).map(|_| rng.random()).collect())
        .collect();
    let q_cols: Vec<&[F]> = cols.iter().map(Vec::as_slice).collect();
    let eq_rs: Vec<EF> = (0..1 << n_lift).map(|_| rng.random()).collect();
    let lambda_eqs: Vec<EF> = rot.iter().map(|_| rng.random()).collect();
    let lambda_rots: Vec<Option<EF>> = rot.iter().map(|&r| r.then(|| rng.random())).collect();
    let pre_z: Vec<(EF, EF, EF)> = (0..2 * n_skip)
        .map(|_| (rng.random(), rng.random(), rng.random()))
        .collect();
    let g = F::GENERATOR;
    let shifts = [g, g * g];
    let args = (l_skip, &q_cols[..], &eq_rs[..], &lambda_eqs[..], &lambda_rots[..], &pre_z[..]);
    let new = window_evals(args.0, args.1, args.2, args.3, args.4, args.5, &shifts);
    let old = window_evals_reference(args.0, args.1, args.2, args.3, args.4, args.5, &shifts);
    assert_eq!(new.len(), 2 * n_skip);
    assert!(
        new == old,
        "l_skip {l_skip}, n_lift {n_lift}, rot {rot:?}, col_len {col_len:?}"
    );
    if rot.iter().all(|r| !r) {
        assert!(new.iter().all(|v| v[1] == EF::ZERO));
    }
}

#[test]
fn linear_round0_matches_the_original_loop() {
    // Lifted: a column shorter than 2^l_skip is stacked as one block.
    check(4, 0, &[true, false, true], None, 1);
    check(4, 6, &[true, false, true, true, false], None, 2);
    check(4, 5, &[false, false, false, false], None, 3);
    check(2, 3, &[true, true, true], None, 4);
    // Blocks of 2 values: the unpacked path.
    check(1, 4, &[true, false], None, 5);
    check(0, 3, &[true], None, 6);
    // 4096 blocks of 16 values: several work items per column.
    check(4, 12, &[true, false], None, 7);
    check(5, 2, &[false, true], None, 8);
    // Not the stacked shape: the original loop runs.
    check(4, 3, &[true, false], Some(48), 9);
}
