//! openvm-metal: wall time of the GPU RS encoding, WHIR codeword, MLE conversion and `w_evals`
//! steps at E3-3 sizes (bench; run with --ignored --nocapture). `RUST_LOG` picks the GPU timings
//! shown (default: the Metal module at debug level); `BENCH_ONLY` picks the cases.
#![cfg(target_os = "macos")]

use std::time::Instant;

use openvm_stark_backend::{
    p3_field::{extension::BinomialExtensionField, BasedVectorSpace, PrimeCharacteristicRing},
    p3_maybe_rayon::prelude::*,
    prover::{
        metal::{ef4_codeword, rs_commit, stats, whir_batched_mle, whir_w_accumulate, GpuHasher},
        ColMajorMatrix, MatrixDimensions,
    },
};
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rand::{rngs::StdRng, Rng, SeedableRng};

type EF = BinomialExtensionField<BabyBear, 4>;

const RUNS: usize = 3;

fn base(len: usize, seed: u64) -> Vec<BabyBear> {
    (0..len)
        .into_par_iter()
        .chunks(1 << 16)
        .enumerate()
        .flat_map_iter(|(i, c)| {
            let mut rng = StdRng::seed_from_u64(seed ^ i as u64);
            c.into_iter().map(move |_| rng.random::<BabyBear>())
        })
        .collect()
}

/// `BENCH_ONLY=text` runs only the cases whose name contains `text`.
fn time<T>(what: &str, mut f: impl FnMut() -> Option<T>) {
    if std::env::var("BENCH_ONLY").is_ok_and(|only| !what.contains(&only)) {
        return;
    }
    let mut walls = Vec::new();
    for _ in 0..RUNS {
        let t = Instant::now();
        let out = f().unwrap_or_else(|| panic!("the GPU path declined: {what}"));
        walls.push(t.elapsed().as_secs_f64() * 1e3);
        drop(out);
    }
    walls.sort_by(f64::total_cmp);
    println!(
        "{what}: min {:.1} ms, median {:.1} ms",
        walls[0],
        walls[RUNS / 2]
    );
}

#[test]
#[ignore = "bench"]
fn ntt_whir_bench() {
    let filter = std::env::var("RUST_LOG")
        .unwrap_or_else(|_| "openvm_stark_backend::prover::metal=debug".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .init();

    // Trace commits: stacked height 2^24, widths 8 and 9 (leaves: 2^23 x 41), blowup 2.
    for (log_h, width) in [(24, 9), (24, 8), (23, 41), (20, 9)] {
        let height = 1usize << log_h;
        let evals = base(height * width, log_h as u64);
        time(&format!("rs_commit 2^{log_h} x {width}"), || {
            rs_commit::<BabyBear, [BabyBear; 8]>(
                Some(GpuHasher::BabyBear),
                &evals,
                height,
                width,
                4,
                1,
                16,
            )
        });
    }

    // WHIR g codewords: 2^20 -> 2^24, 2^16 -> 2^23, 2^12 -> 2^22 extension values.
    for (log_n, log_rows) in [(20, 24), (16, 23), (12, 22)] {
        let coeffs: Vec<EF> = base(4 << log_n, 100 + log_n as u64)
            .chunks_exact(4)
            .map(|c| EF::from_basis_coefficients_slice(c).unwrap())
            .collect();
        time(&format!("ef4_codeword 2^{log_n} -> 2^{log_rows}"), || {
            ef4_codeword::<EF, [BabyBear; 8]>(Some(GpuHasher::BabyBear), &coeffs, log_rows, 16)
        });
    }

    // MLE conversion of the stacked matrix (2^24 x 9, as two matrices).
    let height = 1usize << 24;
    let mats = [
        ColMajorMatrix::new(base(height * 8, 200), 8),
        ColMajorMatrix::new(base(height, 201), 1),
    ];
    let refs: Vec<_> = mats.iter().map(|m| (&m.values[..], m.width())).collect();
    let mut rng = StdRng::seed_from_u64(7);
    let mu: EF = rng.random();
    let mu_powers: Vec<EF> = mu.powers().take(9).collect();
    time("whir_batched_mle 2^24 x 9", || {
        whir_batched_mle(&refs, &mu_powers, 4)
    });
    drop(mats);

    // w_evals: round 0 (2^20, ~240 points), then smaller rounds.
    for (dim, points) in [(20, 240), (16, 120)] {
        let w: Vec<EF> = (0..1usize << dim).map(|_| rng.random()).collect();
        let (z0, gamma): (EF, EF) = (rng.random(), rng.random());
        let zs: Vec<BabyBear> = (0..points).map(|_| rng.random()).collect();
        time(
            &format!("whir_w_accumulate 2^{dim}, {points} points"),
            || {
                let mut out = w.clone();
                whir_w_accumulate(&mut out, z0, gamma, &zs)
            },
        );
    }
    println!("{:?}", stats());
}
