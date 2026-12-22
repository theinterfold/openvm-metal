//! openvm-metal: the GPU proof-of-work search must return the smallest witness the transcript
//! accepts, for every transcript state it can start from, and fall back cleanly.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    p3_maybe_rayon::prelude::*,
    prover::metal::{grind_babybear, stats, test_hooks::set_fail_point, FailPoint},
    FiatShamirTranscript,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::{
        default_duplex_sponge, default_duplex_sponge_recorder, BabyBearPoseidon2Config,
        CpuTranscript,
    },
    p3_baby_bear::{default_babybear_poseidon2_16, BabyBear},
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type SC = BabyBearPoseidon2Config;
type F = BabyBear;

fn setup() -> std::sync::MutexGuard<'static, ()> {
    // Read once, before the first grind: let every bit count reach the GPU.
    std::env::set_var("OPENVM_METAL_GRIND_MIN_BITS", "1");
    common::setup()
}

/// The smallest accepted witness by a CPU scan, in parallel, for a transcript at this state.
fn smallest<T: FiatShamirTranscript<SC>>(t: &T, bits: usize) -> u64 {
    // Witnesses are found within a few multiples of 2^bits; scan in growing windows.
    let mut lo = 0u64;
    let mut len = 1u64 << bits.max(8);
    loop {
        let hit = (lo..lo + len)
            .into_par_iter()
            .filter(|&x| t.clone().check_witness(bits, F::from_u64(x)))
            .min();
        if let Some(h) = hit {
            return h;
        }
        lo += len;
        len *= 2;
    }
}

fn observe_prefix<T: FiatShamirTranscript<SC>>(t: &mut T, rng: &mut StdRng, observed: usize) {
    for _ in 0..observed {
        t.observe(rng.random());
    }
}

/// Transcripts at every absorb slot, with and without leftover samples.
fn for_each_state<T: FiatShamirTranscript<SC>>(
    make: impl Fn() -> T,
    mut f: impl FnMut(&str, &mut T),
) {
    let mut rng = StdRng::seed_from_u64(5);
    for observed in [0usize, 1, 3, 7, 8, 9, 15, 16, 20] {
        let mut t = make();
        observe_prefix(&mut t, &mut rng, observed);
        f(&format!("{observed} observed"), &mut t);
        let mut t = make();
        observe_prefix(&mut t, &mut rng, observed);
        let _: F = t.sample();
        observe_prefix(&mut t, &mut rng, observed % 5);
        f(
            &format!("{observed} observed, sampled, {} more", observed % 5),
            &mut t,
        );
    }
}

fn grind_all_bits<T: FiatShamirTranscript<SC>>(make: impl Fn() -> T + Copy, max_bits: usize) {
    for_each_state(make, |what, t| {
        let (state, slot) = t.pow_sponge_input().expect("a BabyBear Poseidon2 sponge");
        for bits in 1..=max_bits {
            let witness = grind_babybear(&state, slot, bits).expect("the GPU searches it");
            let w = openvm_stark_backend::p3_field::PrimeField64::as_canonical_u64(&witness);
            assert!(
                t.clone().check_witness(bits, witness),
                "{what}, {bits} bits: witness {w} rejected"
            );
            if bits <= 16 {
                assert_eq!(
                    w,
                    smallest(t, bits),
                    "{what}, {bits} bits: not the smallest"
                );
            } else {
                // Nothing smaller is accepted.
                assert!(
                    (0..w)
                        .into_par_iter()
                        .all(|x| !t.clone().check_witness(bits, F::from_u64(x))),
                    "{what}, {bits} bits: a smaller witness exists"
                );
            }
        }
    });
}

#[test]
fn gpu_witness_is_the_smallest_for_every_state() {
    let _guard = setup();
    let before = stats().grind_gpu;
    grind_all_bits(default_duplex_sponge, 20);
    grind_all_bits(|| CpuTranscript::from(default_babybear_poseidon2_16()), 20);
    assert!(stats().grind_gpu > before);
}

#[test]
fn transcript_grind_matches_check_witness() {
    let _guard = setup();
    for bits in [0usize, 1, 5, 12, 18] {
        for_each_state(default_duplex_sponge, |what, t| {
            let before = t.clone();
            let witness = FiatShamirTranscript::<SC>::grind(t, bits);
            let mut verifier = before;
            assert!(
                FiatShamirTranscript::<SC>::check_witness(&mut verifier, bits, witness),
                "{what}, {bits} bits"
            );
            // The prover's transcript is where the verifier's is after the check.
            assert_eq!(
                FiatShamirTranscript::<SC>::sample(t),
                FiatShamirTranscript::<SC>::sample(&mut verifier),
                "{what}, {bits} bits"
            );
        });
        for_each_state(default_duplex_sponge_recorder, |what, t| {
            let before = t.clone();
            let witness = FiatShamirTranscript::<SC>::grind(t, bits);
            let mut verifier = before;
            assert!(
                FiatShamirTranscript::<SC>::check_witness(&mut verifier, bits, witness),
                "{what}, {bits} bits"
            );
            assert_eq!(
                FiatShamirTranscript::<SC>::sample(t),
                FiatShamirTranscript::<SC>::sample(&mut verifier),
                "{what}, {bits} bits"
            );
        });
        for_each_state(
            || CpuTranscript::from(default_babybear_poseidon2_16()),
            |what, t| {
                let before = t.clone();
                let witness = FiatShamirTranscript::<SC>::grind(t, bits);
                let mut verifier = before;
                assert!(
                    FiatShamirTranscript::<SC>::check_witness(&mut verifier, bits, witness),
                    "{what}, {bits} bits"
                );
                assert_eq!(
                    FiatShamirTranscript::<SC>::sample(t),
                    FiatShamirTranscript::<SC>::sample(&mut verifier),
                    "{what}, {bits} bits"
                );
            },
        );
    }
}

#[test]
fn failed_search_falls_back_to_a_valid_witness() {
    let _guard = setup();
    let before = stats();
    set_fail_point(FailPoint::Grind);
    let mut t = default_duplex_sponge();
    let mut verifier = t.clone();
    let witness = FiatShamirTranscript::<SC>::grind(&mut t, 10);
    set_fail_point(FailPoint::None);
    assert!(FiatShamirTranscript::<SC>::check_witness(
        &mut verifier,
        10,
        witness
    ));
    let after = stats();
    assert_eq!(after.grind_fallback, before.grind_fallback + 1);
    assert_eq!(after.grind_gpu, before.grind_gpu);
}

/// Wall time of the GPU search and of Plonky3's SIMD CPU grind per bit count (bench; run with
/// --ignored --nocapture). `GRIND_RUNS` sets the runs per row (default 9).
#[test]
#[ignore = "bench"]
fn grind_bench() {
    use openvm_stark_backend::p3_challenger::{CanObserve, DuplexChallenger, GrindingChallenger};

    let _guard = setup();
    let runs: usize = std::env::var("GRIND_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    let mut rng = StdRng::seed_from_u64(9);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Warm up the pipelines and the pool.
    let state = [BabyBear::new(3); 16];
    let _ = grind_babybear(&state, 2, 12);
    for bits in 8..=22usize {
        let (mut gpu, mut cpu) = (Vec::new(), Vec::new());
        for _ in 0..runs {
            let mut chal =
                DuplexChallenger::<BabyBear, _, 16, 8>::new(default_babybear_poseidon2_16());
            for _ in 0..rng.random_range(0..8usize) {
                chal.observe(rng.random::<BabyBear>());
            }
            let (state, slot) = {
                let mut s = chal.sponge_state;
                let k = chal.input_buffer.len();
                s[..k].copy_from_slice(&chal.input_buffer);
                (s, k)
            };
            let t = std::time::Instant::now();
            let w = grind_babybear(&state, slot, bits).expect("the GPU searches it");
            gpu.push(t.elapsed().as_secs_f64() * 1e3);
            let t = std::time::Instant::now();
            let mut verifier = chal.clone();
            let cw = chal.grind(bits);
            cpu.push(t.elapsed().as_secs_f64() * 1e3);
            assert!(verifier.check_witness(bits, cw));
            let _ = w;
        }
        println!(
            "bits {bits:2}: gpu median {:7.2} ms, cpu median {:7.2} ms",
            median(gpu),
            median(cpu)
        );
    }
}
