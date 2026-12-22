//! openvm-metal: the WHIR opening with its sumcheck state on the GPU (coefficient/moment form,
//! rounds and folds in pooled buffers, tails on the host) must give the CPU's proof byte for byte
//! on a fixed transcript, also when a GPU step fails midway and the host takes over. The tests set
//! `RAYON_NUM_THREADS=1`: the PoW witness search takes any valid witness on several threads.
#![cfg(target_os = "macos")]

mod common;

use common::setup;
use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    p3_matrix::dense::RowMajorMatrix,
    prover::{
        metal::{stats, test_hooks::set_fail_point, FailPoint},
        TraceCommitter,
    },
    FiatShamirTranscript, StarkEngine, StarkProtocolConfig, SystemParams,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::*,
    openvm_cpu_backend::{whir::prove_whir_opening_cpu, CpuDevice},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type SC = BabyBearPoseidon2Config;

/// Proves the opening of two commitments at a random point with the given failure injected, and
/// returns the proof and the transcript's next challenge.
fn prove(
    fail: FailPoint,
    log_h: usize,
    seed: u64,
) -> (openvm_stark_backend::proof::WhirProof<SC>, EF) {
    let mut rng = StdRng::seed_from_u64(seed);
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(log_h));
    let device = CpuDevice::new(engine.config().clone());
    let params = engine.config().params();
    let commit = |rng: &mut StdRng, shapes: &[(usize, usize)]| {
        let traces: Vec<RowMajorMatrix<BabyBear>> = shapes
            .iter()
            .map(|&(lh, w)| RowMajorMatrix::new((0..w << lh).map(|_| rng.random()).collect(), w))
            .collect();
        let refs: Vec<_> = traces.iter().collect();
        device.commit(&refs).unwrap()
    };
    let (_, a) = commit(&mut rng, &[(log_h, 9), (log_h - 2, 5), (3, 4)]);
    let (_, b) = commit(&mut rng, &[(log_h - 1, 3)]);
    let u: Vec<EF> = (0..params.l_skip + params.n_stack)
        .map(|_| rng.random())
        .collect();
    let mats = [(&a.matrix, &a.tree), (&b.matrix, &b.tree)];

    let mut ts = default_duplex_sponge();
    FiatShamirTranscript::<SC>::observe(&mut ts, BabyBear::from_u32(seed as u32));
    set_fail_point(fail);
    let proof = prove_whir_opening_cpu::<SC, _>(
        &mut ts,
        engine.config().hasher(),
        params.l_skip,
        params.log_blowup,
        &params.whir,
        &mats,
        &u,
    )
    .unwrap();
    set_fail_point(FailPoint::None);
    (proof, FiatShamirTranscript::<SC>::sample_ext(&mut ts))
}

#[test]
fn resident_whir_equals_the_cpu_proof() {
    std::env::set_var("RAYON_NUM_THREADS", "1");
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    let _guard = setup();
    for (log_h, seed) in [(8, 1), (12, 2), (16, 3), (18, 4)] {
        // The reference: no GPU for the sumcheck state (the batched MLE fails first).
        let reference = prove(FailPoint::WhirMle, log_h, seed);

        let before = stats();
        let gpu = prove(FailPoint::None, log_h, seed);
        let after = stats();
        assert!(
            after.whir_gpu - before.whir_gpu >= 1,
            "log_h {log_h}: {before:?} -> {after:?}"
        );
        assert_eq!(after.whir_fallback, before.whir_fallback, "log_h {log_h}");
        assert!(gpu == reference, "GPU proof, log_h {log_h}");

        // A fold that fails after the GPU wrote it, then every later step on the host.
        let before = stats();
        let folded = prove(FailPoint::WhirFold, log_h, seed);
        assert!(
            stats().whir_fallback > before.whir_fallback,
            "log_h {log_h}: no fold fallback"
        );
        assert!(folded == reference, "fold failure, log_h {log_h}");

        // The `w` update fails: the moments go to the host mid-proof.
        let before = stats();
        let w_failed = prove(FailPoint::WhirW, log_h, seed);
        // (The GPU takes a `w` update from 2^10 values on: the first round's has 2^(log_h - 4).)
        if log_h >= 16 {
            assert!(
                stats().whir_fallback > before.whir_fallback,
                "log_h {log_h}: no w fallback"
            );
        }
        assert!(w_failed == reference, "w failure, log_h {log_h}");
    }
}

/// The resident `f` starts its pooled buffer, so the codeword NTT reads it without a copy.
#[test]
fn resident_f_is_bound_without_a_copy() {
    std::env::set_var("RAYON_NUM_THREADS", "1");
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(9);
    let (height, width) = (1usize << 12, 3);
    let values: Vec<BabyBear> = (0..height * width).map(|_| rng.random()).collect();
    let mu: Vec<EF> = (0..width).map(|_| rng.random()).collect();
    let u: Vec<EF> = (0..12).map(|_| rng.random()).collect();
    let mut state = openvm_stark_backend::prover::metal::whir_start::<BabyBear, EF>(
        &[(&values[..], width)],
        &mu,
        &u,
        4,
    )
    .expect("Metal is on");
    assert_eq!(state.len(), height);
    assert!(state.fold(rng.random(), true));
    let ctx = openvm_metal_common::context().unwrap();
    let f = state.f();
    // SAFETY: EF is four BabyBear words.
    let words = unsafe { std::slice::from_raw_parts(f.as_ptr().cast::<u32>(), f.len() * 4) };
    assert!(!ctx.buffer_view(words).unwrap().is_copy());
}

/// A fold or a moments update that fails after the GPU wrote leaves the round's sums as they were.
#[test]
fn a_failed_step_keeps_the_partial_sums() {
    std::env::set_var("RAYON_NUM_THREADS", "1");
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(10);
    let (height, width) = (1usize << 12, 3);
    let values: Vec<BabyBear> = (0..height * width).map(|_| rng.random()).collect();
    let mu: Vec<EF> = (0..width).map(|_| rng.random()).collect();
    let u: Vec<EF> = (0..12).map(|_| rng.random()).collect();
    let mut state = openvm_stark_backend::prover::metal::whir_start::<BabyBear, EF>(
        &[(&values[..], width)],
        &mu,
        &u,
        4,
    )
    .expect("Metal is on");
    let sums = state.round_evals();
    let (alpha, z0, gamma): (EF, EF, EF) = (rng.random(), rng.random(), rng.random());
    let zs: Vec<BabyBear> = (0..5).map(|_| rng.random()).collect();

    set_fail_point(FailPoint::WhirFold);
    assert!(!state.fold(alpha, true));
    assert!(state.round_evals() == sums, "after a failed fold");
    set_fail_point(FailPoint::WhirW);
    assert!(!state.accumulate(z0, gamma, &zs));
    assert!(state.round_evals() == sums, "after a failed update");
    set_fail_point(FailPoint::None);

    assert!(state.accumulate(z0, gamma, &zs));
    assert!(state.round_evals() != sums);
}
