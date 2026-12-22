//! openvm-metal: the GPU WHIR steps (batched MLE conversion, `w_evals` update) must equal
//! independent CPU references bit for bit, and must really run on the GPU.
#![cfg(target_os = "macos")]

mod common;

use common::setup;
use openvm_stark_backend::{
    p3_field::{extension::BinomialExtensionField, BasedVectorSpace, PrimeCharacteristicRing},
    p3_maybe_rayon::prelude::*,
    prover::{
        metal::{stats, whir_batched_mle, whir_w_accumulate},
        poly::{eval_to_coeff_rs_message, Mle},
        ColMajorMatrix, MatrixDimensions,
    },
};
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rand::{rngs::StdRng, Rng, SeedableRng};

type EF = BinomialExtensionField<BabyBear, 4>;

/// Runs `f` and asserts it made one GPU WHIR step and no Metal fallback.
fn on_gpu<T>(what: &str, f: impl FnOnce() -> Option<T>) -> T {
    let before = stats();
    let out = f().unwrap_or_else(|| panic!("the GPU path declined: {what}"));
    let after = stats();
    assert_eq!(after.whir_gpu - before.whir_gpu, 1, "GPU WHIR runs, {what}");
    assert_eq!(
        after.whir_fallback, before.whir_fallback,
        "WHIR fallbacks, {what}"
    );
    out
}

fn random_ef(rng: &mut StdRng) -> EF {
    EF::from_basis_coefficients_fn(|_| rng.random::<BabyBear>())
}

#[test]
fn batched_mle_matches_reference() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(20);
    // (log height, matrix widths, l_skip)
    for (log_h, widths, l_skip) in [
        (6, vec![1], 2),
        (10, vec![3, 2], 4),
        (14, vec![9, 1, 4], 4),
        (12, vec![2], 0),
        (11, vec![5], 5),
        (16, vec![8, 3], 4),
    ] {
        let what = format!("log_h {log_h}, widths {widths:?}, l_skip {l_skip}");
        let height = 1usize << log_h;
        let mats: Vec<ColMajorMatrix<BabyBear>> = widths
            .iter()
            .map(|&w| ColMajorMatrix::new((0..height * w).map(|_| rng.random()).collect(), w))
            .collect();
        let mu = random_ef(&mut rng);
        let mu_powers: Vec<EF> = mu.powers().take(widths.iter().sum()).collect();
        let refs: Vec<(&[BabyBear], usize)> =
            mats.iter().map(|m| (&m.values[..], m.width())).collect();
        let gpu = on_gpu(&what, || whir_batched_mle(&refs, &mu_powers, l_skip));

        // Each column through the reference maps, then the mu-weighted sum.
        let mut expected = vec![EF::ZERO; height];
        let columns = mats.iter().flat_map(|m| m.values.chunks_exact(height));
        for (col, &mu_j) in columns.zip(&mu_powers) {
            let mut mle = eval_to_coeff_rs_message(l_skip, col);
            Mle::coeffs_to_evals_inplace(&mut mle);
            for (e, &v) in expected.iter_mut().zip(&mle) {
                *e += mu_j * v;
            }
        }
        assert!(gpu == expected, "batched MLE, {what}");
    }
}

/// `prod_j (bit j of i ? z^(2^j) : 1 - z^(2^j))`, written out per index.
fn eq_at<F: PrimeCharacteristicRing + Copy>(z: F, i: usize, dim: usize) -> F {
    let mut zj = z;
    let mut acc = F::ONE;
    for j in 0..dim {
        acc *= if (i >> j) & 1 == 1 { zj } else { F::ONE - zj };
        zj = zj.square();
    }
    acc
}

#[test]
fn w_accumulate_matches_reference() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(21);
    // (dimension, base points): none, one, and counts below, at and above the 16-point step and
    // its multiples.
    for (dim, count) in [
        (10, 0),
        (10, 1),
        (10, 15),
        (11, 16),
        (11, 17),
        (11, 33),
        (13, 64),
        (16, 100),
    ] {
        let what = format!("dim {dim}, {count} points");
        let len = 1usize << dim;
        let w: Vec<EF> = (0..len).map(|_| random_ef(&mut rng)).collect();
        let z0 = random_ef(&mut rng);
        let gamma = random_ef(&mut rng);
        // Includes 0, 1 and a repeated point.
        let zs: Vec<BabyBear> = (0..count)
            .map(|q| match q {
                0 => BabyBear::ZERO,
                1 => BabyBear::ONE,
                3 => BabyBear::new(12345),
                2 | 4 => BabyBear::new(12345),
                _ => rng.random(),
            })
            .collect();
        let mut gpu = w.clone();
        on_gpu(&what, || whir_w_accumulate(&mut gpu, z0, gamma, &zs));

        let gammas: Vec<EF> = gamma.powers().skip(2).take(count).collect();
        let expected: Vec<EF> = (0..len)
            .into_par_iter()
            .map(|i| {
                let base: EF = zs
                    .iter()
                    .zip(&gammas)
                    .map(|(&z, &g)| g * eq_at(z, i, dim))
                    .sum();
                w[i] + gamma * eq_at(z0, i, dim) + base
            })
            .collect();
        assert!(gpu == expected, "w_evals, {what}");
    }
}

/// Shapes the GPU must refuse (the CPU code then runs), without panicking or counting a fallback.
#[test]
fn batched_mle_refuses_bad_shapes() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(22);
    let height = 1usize << 10;
    let mat = ColMajorMatrix::new((0..height * 2).map(|_| rng.random()).collect(), 2);
    let mu_powers: Vec<EF> = random_ef(&mut rng).powers().take(2).collect();
    let before = stats();
    // A chunk size the shader does not take, up to one that would overflow `1 << l_skip`.
    for l_skip in [6, 63, 64, usize::MAX] {
        assert!(
            whir_batched_mle(&[(&mat.values[..], 2)], &mu_powers, l_skip).is_none(),
            "l_skip {l_skip}"
        );
    }
    // One mu power per column.
    assert!(whir_batched_mle(&[(&mat.values[..], 2)], &mu_powers[..1], 4).is_none());
    // `values` no longer matches the dimensions.
    let mut longer = mat.values.clone();
    longer.push(BabyBear::ONE);
    assert!(whir_batched_mle(&[(&longer[..], 2)], &mu_powers, 4).is_none());
    let mut shorter = mat.values.clone();
    shorter.pop();
    assert!(whir_batched_mle(&[(&shorter[..], 2)], &mu_powers, 4).is_none());
    let after = stats();
    assert_eq!(after.whir_gpu, before.whir_gpu);
    assert_eq!(after.whir_fallback, before.whir_fallback);
}
