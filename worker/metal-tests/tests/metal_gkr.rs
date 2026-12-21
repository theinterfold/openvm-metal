//! openvm-metal: the Metal GKR must produce exactly the CPU proof and transcript, and must really
//! run on the GPU. The GPU-run counters are per process, so the tests take a lock.
#![cfg(target_os = "macos")]

use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    prover::{
        fractional_sumcheck_gkr::{
            fractional_sumcheck, fractional_sumcheck_cpu, Frac, GkrInputEvals,
        },
        metal::stats,
    },
    transcript::TranscriptHistory,
    FiatShamirTranscript,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

type SC = BabyBearPoseidon2Config;

fn random_fracs(log_n: usize, seed: u64) -> Vec<Frac<EF>> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..1usize << log_n)
        .map(|_| Frac {
            p: rng.random(),
            q: rng.random(),
        })
        .collect()
}

/// Serializes the tests: they read process-wide counters.
static COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn setup() -> std::sync::MutexGuard<'static, ()> {
    let guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    // Small enough that every size below exercises GPU levels, GPU rounds and the CPU tail.
    if std::env::var_os("OPENVM_METAL_MIN_LEN").is_none() {
        std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    }
    guard
}

/// Every value the transcript observed or sampled, and which were samples.
fn same_transcript(cpu: DuplexSpongeRecorder, gpu: DuplexSpongeRecorder, what: &str) {
    let (cpu, gpu) = (cpu.into_log(), gpu.into_log());
    assert_eq!(cpu.values(), gpu.values(), "transcript values, {what}");
    assert_eq!(cpu.samples(), gpu.samples(), "transcript sample flags, {what}");
}

/// Runs `f` and asserts it made `runs` GPU GKR runs and no Metal fallback.
fn on_gpu<T>(runs: u64, what: &str, f: impl FnOnce() -> T) -> T {
    let before = stats();
    let out = f();
    let after = stats();
    assert_eq!(after.gkr_gpu - before.gkr_gpu, runs, "GPU GKR runs, {what}");
    assert_eq!(after.gkr_fallback, before.gkr_fallback, "Metal fallbacks, {what}");
    out
}

fn check(log_n: usize, seed: u64) {
    let _lock = setup();
    let fracs = random_fracs(log_n, seed);

    let mut cpu_ts = default_duplex_sponge_recorder();
    let cpu = fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &fracs, false).unwrap();
    let cpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut cpu_ts);

    // A plain Vec (copied to the GPU), then the pooled input twice: the second run gets buffers
    // that still hold the first run's data.
    for mode in ["vec", "pooled", "pooled-reused"] {
        let mut gpu_ts = default_duplex_sponge_recorder();
        let what = format!("log_n {log_n}, {mode}");
        let gpu = on_gpu(1, &what, || {
            if mode == "vec" {
                fractional_sumcheck::<SC, _>(&mut gpu_ts, &fracs, false).unwrap()
            } else {
                let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
                input.copy_from_slice(&fracs);
                fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, false).unwrap()
            }
        });
        let gpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut gpu_ts);
        compare(&cpu, &gpu, cpu_next, gpu_next, &what);
        same_transcript(cpu_ts.clone(), gpu_ts, &what);
    }
}

type Out = (
    openvm_stark_backend::prover::fractional_sumcheck_gkr::FracSumcheckProof<SC>,
    Vec<EF>,
);

fn compare(cpu: &Out, gpu: &Out, cpu_next: EF, gpu_next: EF, what: &str) {
    let ((cpu_proof, cpu_xi), (gpu_proof, gpu_xi)) = (cpu, gpu);
    assert_eq!(cpu_proof.fractional_sum, gpu_proof.fractional_sum, "root sum, {what}");
    assert_eq!(cpu_proof.claims_per_layer.len(), gpu_proof.claims_per_layer.len());
    for (layer, (c, g)) in cpu_proof
        .claims_per_layer
        .iter()
        .zip(&gpu_proof.claims_per_layer)
        .enumerate()
    {
        assert_eq!(
            (c.p_xi_0, c.q_xi_0, c.p_xi_1, c.q_xi_1),
            (g.p_xi_0, g.q_xi_0, g.p_xi_1, g.q_xi_1),
            "claims of layer {layer}, {what}"
        );
        if layer > 0 {
            assert_eq!(cpu_proof.sumcheck_polys[layer - 1], gpu_proof.sumcheck_polys[layer - 1],
                "layer {layer} sumcheck, {what}");
        }
    }
    assert_eq!(cpu_xi, gpu_xi, "xi, {what}");
    assert_eq!(cpu_next, gpu_next, "transcript state, {what}");
}

#[test]
fn metal_gkr_matches_cpu() {
    for log_n in [8, 9, 10, 12, 14, 16] {
        check(log_n, 7 + log_n as u64);
    }
}

/// The prover's own input shape: a pooled input written only in its first `real` slots, the
/// rest left as `Frac::default()`, then `alpha` added to every denominator; numerators cancel in
/// pairs, so the root sum is zero and `assert_zero` holds. Sizes alternate so pooled buffers come
/// back holding other runs' data. The CPU side gets an input built separately.
#[test]
fn metal_gkr_zero_root_with_padding() {
    let _lock = setup();
    for (round, (log_n, real)) in [(12, 3000), (10, 700), (12, 1000), (10, 1024), (12, 2)]
        .into_iter()
        .enumerate()
    {
        let mut rng = StdRng::seed_from_u64(500 + round as u64);
        let alpha: EF = rng.random();
        let pairs: Vec<(EF, EF)> = (0..real / 2).map(|_| (rng.random(), rng.random())).collect();

        let mut expected = vec![Frac { p: EF::ZERO, q: EF::ZERO }; 1 << log_n];
        for (pair, &(p, q)) in expected.chunks_exact_mut(2).zip(&pairs) {
            pair[0] = Frac { p, q: q + alpha };
            pair[1] = Frac { p: -p, q: q + alpha };
        }
        for frac in &mut expected[real..] {
            frac.q = alpha;
        }

        let mut input = GkrInputEvals::<EF>::zeroed(1 << log_n);
        assert!(
            input.iter().all(|f| f.p == EF::ZERO && f.q == EF::ZERO),
            "a new input is all zero, round {round}"
        );
        for (pair, &(p, q)) in input[..real].chunks_exact_mut(2).zip(&pairs) {
            pair[0] = Frac { p, q };
            pair[1] = Frac { p: -p, q };
        }
        input.iter_mut().for_each(|frac| frac.q += alpha);
        assert!(
            input.iter().zip(&expected).all(|(a, b)| a.p == b.p && a.q == b.q),
            "pooled input equals the separately built one, round {round}"
        );

        let mut cpu_ts = default_duplex_sponge_recorder();
        let cpu = fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &expected, true).unwrap();
        let cpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut cpu_ts);
        assert_eq!(cpu.0.fractional_sum.0, EF::ZERO);

        let what = format!("zero root, log_n {log_n}, {real} real");
        let mut gpu_ts = default_duplex_sponge_recorder();
        let gpu = on_gpu(1, &what, || {
            fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, true).unwrap()
        });
        let gpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut gpu_ts);
        compare(&cpu, &gpu, cpu_next, gpu_next, &what);
        same_transcript(cpu_ts, gpu_ts, &what);
    }
}

/// A nonzero root with `assert_zero` must fail the same way on both paths.
#[test]
fn metal_gkr_nonzero_root_is_rejected() {
    let _lock = setup();
    let fracs = random_fracs(10, 42);
    let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
    input.copy_from_slice(&fracs);
    let mut cpu_ts = default_duplex_sponge();
    assert!(fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &fracs, true).is_err());
    let mut gpu_ts = default_duplex_sponge();
    let gpu = on_gpu(1, "nonzero root", || fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, true));
    assert!(gpu.is_err());
}

#[test]
#[ignore]
fn metal_gkr_matches_cpu_large() {
    let sizes: Vec<usize> = std::env::var("GKR_SIZES")
        .unwrap_or("20,24".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    for log_n in sizes {
        let t = std::time::Instant::now();
        check(log_n, 99 + log_n as u64);
        eprintln!("log_n {log_n}: ok in {:.1} s", t.elapsed().as_secs_f64());
    }
}
