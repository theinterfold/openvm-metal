//! openvm-metal: the GPU RS encoding (trace commit) and WHIR `g` codewords must equal independent
//! CPU references bit for bit, with their Merkle trees, and must really run on the GPU.
#![cfg(target_os = "macos")]

mod common;

use common::{reference_layers, setup};
use openvm_stark_backend::{
    p3_field::{
        extension::BinomialExtensionField, BasedVectorSpace, PrimeCharacteristicRing, TwoAdicField,
    },
    p3_maybe_rayon::prelude::*,
    prover::{
        metal::{ef4_codeword, rs_commit, stats, DigestLayers, GpuHasher, PcsStore},
        stacked_pcs::rs_code_matrix,
        ColMajorMatrix,
    },
};
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rand::{rngs::StdRng, Rng, SeedableRng};

type EF = BinomialExtensionField<BabyBear, 4>;

/// `rs_commit` with the BabyBear hash.
fn commit(
    evals: &[BabyBear],
    height: usize,
    width: usize,
    l_skip: usize,
    log_blowup: usize,
    rpq: usize,
) -> Option<(PcsStore<BabyBear>, DigestLayers<common::Digest>)> {
    rs_commit::<BabyBear, common::Digest>(
        Some(GpuHasher::baby_bear()),
        evals,
        height,
        width,
        l_skip,
        log_blowup,
        rpq,
    )
    .map(|c| (c.rows, c.layers.expect("the GPU built the tree")))
}

/// Runs `f` and asserts it made one GPU NTT with its tree, and no Metal fallback.
fn on_gpu<T>(what: &str, f: impl FnOnce() -> Option<T>) -> T {
    let before = stats();
    let out = f().unwrap_or_else(|| panic!("the GPU path declined: {what}"));
    let after = stats();
    assert_eq!(after.ntt_gpu - before.ntt_gpu, 1, "GPU NTT runs, {what}");
    assert_eq!(after.merkle_gpu - before.merkle_gpu, 1, "GPU trees, {what}");
    assert_eq!(
        after.ntt_fallback, before.ntt_fallback,
        "NTT fallbacks, {what}"
    );
    assert_eq!(
        after.merkle_fallback, before.merkle_fallback,
        "tree fallbacks, {what}"
    );
    out
}

/// Random field values with the extremes 0, 1 and p - 1 at the start.
fn values(rng: &mut StdRng, len: usize) -> Vec<BabyBear> {
    let edges = [BabyBear::ZERO, BabyBear::ONE, -BabyBear::ONE];
    (0..len)
        .map(|i| edges.get(i).copied().unwrap_or_else(|| rng.random()))
        .collect()
}

#[test]
fn rs_commit_matches_reference() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(10);
    // (log height, width, l_skip, log blowup, rows per query). Heights up to 2^8 take one pass,
    // 2^9..2^16 two, more three; widths above 16 (times the blowup) use several column slices.
    for (log_h, width, l_skip, log_blowup, rpq) in [
        (6, 1, 2, 1, 1),
        (8, 9, 4, 1, 16),
        (9, 8, 4, 1, 16),
        (12, 3, 4, 2, 4),
        (13, 41, 4, 1, 16),
        (17, 9, 4, 1, 16),
        (10, 5, 0, 1, 2),
        (11, 7, 5, 1, 8),
        (7, 2, 3, 3, 1),
    ] {
        let what = format!("log_h {log_h}, width {width}, l_skip {l_skip}, blowup 2^{log_blowup}");
        let height = 1usize << log_h;
        let evals = values(&mut rng, height * width);
        let (rows, layers) = on_gpu(&what, || {
            commit(&evals, height, width, l_skip, log_blowup, rpq)
        });

        // The reference encodes column by column (column-major); the GPU returns rows.
        let cpu = rs_code_matrix(l_skip, log_blowup, &ColMajorMatrix::new(evals, width)).unwrap();
        let codeword_height = height << log_blowup;
        let expected: Vec<BabyBear> = (0..codeword_height * width)
            .map(|i| cpu.values[(i % width) * codeword_height + i / width])
            .collect();
        assert!(rows[..] == expected[..], "codeword, {what}");
        let reference = reference_layers(&expected, width, codeword_height, rpq);
        assert!(layers.to_vecs() == reference, "Merkle layers, {what}");
    }
}

/// Columns made only of 0, 1 and p - 1 (constant and alternating): every butterfly and PLE sum
/// then sits on a modular boundary.
#[test]
fn rs_commit_edge_columns() {
    let _guard = setup();
    let edges = [BabyBear::ZERO, BabyBear::ONE, -BabyBear::ONE];
    for (log_h, l_skip, log_blowup) in [(9, 4, 1), (12, 4, 2), (7, 3, 1), (10, 5, 1)] {
        let what = format!("log_h {log_h}, l_skip {l_skip}, blowup 2^{log_blowup}");
        let (height, width) = (1usize << log_h, 6usize);
        // Column-major: constants 0, 1 and p - 1, then alternations of 1 and p - 1.
        let evals: Vec<BabyBear> = (0..width * height)
            .map(|i| {
                let (col, row) = (i / height, i % height);
                match col {
                    0..=2 => edges[col],
                    3 => edges[1 + row % 2],
                    4 => edges[1 + (row / 4) % 2],
                    _ => edges[(row * 7 + 1) % 3],
                }
            })
            .collect();
        let (rows, layers) = on_gpu(&what, || {
            commit(&evals, height, width, l_skip, log_blowup, 4)
        });
        let cpu = rs_code_matrix(l_skip, log_blowup, &ColMajorMatrix::new(evals, width)).unwrap();
        let codeword_height = height << log_blowup;
        let expected: Vec<BabyBear> = (0..codeword_height * width)
            .map(|i| cpu.values[(i % width) * codeword_height + i / width])
            .collect();
        assert!(rows[..] == expected[..], "codeword, {what}");
        assert!(
            layers.to_vecs() == reference_layers(&expected, width, codeword_height, 4),
            "Merkle layers, {what}"
        );
    }
}

#[test]
fn ef4_codeword_matches_naive_dft() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(11);
    // (log coefficients, log rows, rows per query): padding factors 1 to 2^11.
    for (log_n, log_rows, rpq) in [
        (1, 6, 1),
        (4, 8, 16),
        (6, 6, 2),
        (8, 12, 16),
        (9, 13, 16),
        (10, 14, 16),
        (12, 14, 4),
        (5, 16, 16),
    ] {
        let what = format!("{} coefficients, {} rows", 1 << log_n, 1 << log_rows);
        let coeffs: Vec<EF> = (0..1usize << log_n)
            .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<BabyBear>()))
            .collect();
        let (vals, layers) = on_gpu(&what, || {
            ef4_codeword::<EF, common::Digest>(Some(GpuHasher::baby_bear()), &coeffs, log_rows, rpq)
                .map(|c| (c.rows, c.layers.expect("the GPU built the tree")))
        });

        // Plain evaluation of the polynomial at every power of the extension's generator.
        let g = EF::two_adic_generator(log_rows);
        let points: Vec<EF> = g.powers().take(1 << log_rows).collect();
        let expected: Vec<EF> = points
            .par_iter()
            .map(|&x| coeffs.iter().rev().fold(EF::ZERO, |acc, &c| acc * x + c))
            .collect();
        assert!(vals[..] == expected[..], "codeword, {what}");
        let base: Vec<BabyBear> = expected
            .iter()
            .flat_map(|v| v.as_basis_coefficients_slice().to_vec())
            .collect();
        let reference = reference_layers(&base, 4, 1 << log_rows, rpq);
        assert!(layers.to_vecs() == reference, "Merkle layers, {what}");
    }
}

/// Blowups past the largest codeword (2^27 rows) are refused before any shift, without panicking.
#[test]
fn rs_commit_refuses_huge_blowups() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(12);
    let (height, width) = (1usize << 8, 3);
    let evals = values(&mut rng, height * width);
    let before = stats();
    for log_blowup in [20, 28, 64, 1 << 32, usize::MAX] {
        assert!(
            commit(&evals, height, width, 4, log_blowup, 1).is_none(),
            "log_blowup {log_blowup}"
        );
    }
    let after = stats();
    assert_eq!(after.ntt_gpu, before.ntt_gpu);
    assert_eq!(after.ntt_fallback, before.ntt_fallback);
}
