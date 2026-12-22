//! Bench (ignored): one proof with the BN254 Poseidon2 config (the root proof's digests), made of
//! LogUp traces whose stacked matrix is `2^(l_skip + BN_N_STACK)` rows. Parameters are the root
//! parameters with `n_stack = BN_N_STACK` (default 18, the root's). Prints each proof's wall time;
//! the span times come from the tracing output
//! (`RUST_LOG=openvm_stark_backend=info,openvm_cpu_backend=info`).
#![cfg(target_os = "macos")]

mod common;

use std::time::Instant;

use openvm_stark_backend::{
    test_utils::TestFixture, StarkEngine, SystemParams, WhirProximityStrategy,
};
use openvm_stark_sdk::config::{
    baby_bear_bn254_poseidon2::BabyBearBn254Poseidon2CpuEngine, params_with_100_bits_security,
};

fn env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// The root parameters with a chosen `n_stack`.
fn params(n_stack: usize) -> SystemParams {
    params_with_100_bits_security(
        4,
        2,
        n_stack,
        18,
        15,
        15,
        WhirProximityStrategy::ListDecoding { m: 1 },
        4,
        15,
        4,
    )
}

#[test]
#[ignore = "bench"]
fn bn254_proof_bench() {
    let _guard = common::setup();
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "openvm_stark_backend=info".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .init();
    let n_stack = env("BN_N_STACK", 18);
    let reps = env("BN_REPS", 2);
    let engine: BabyBearBn254Poseidon2CpuEngine = StarkEngine::new(params(n_stack));
    // 66 * 2^top cells in a stacked matrix of 2^(top + 3) rows: nine stacked columns.
    let top = n_stack - 1;
    let fixture = common::LogupFixture {
        logup: vec![(40, top), (24, top - 1), (24, top - 1)],
        self_interaction: vec![(8, top - 2)],
        seed: 5,
    };
    let (pk, vk) = fixture.keygen(&engine);
    for rep in 0..reps {
        let before = openvm_stark_backend::prover::metal::stats();
        let start = Instant::now();
        let proof = fixture.prove(&engine, &pk);
        let took = start.elapsed();
        engine.verify(&vk, &proof).expect("the proof verifies");
        println!(
            "proof {rep}: {:.2} s (+ verify), stats {:?}",
            took.as_secs_f64(),
            delta(before)
        );
    }
}

fn delta(before: openvm_stark_backend::prover::metal::MetalStats) -> String {
    let a = openvm_stark_backend::prover::metal::stats();
    format!(
        "ntt {}/{} merkle {}/{} whir {}/{} stacked {}/{} zerocheck {}/{} grind {}/{} gkr {}/{} gkr_input {}/{}",
        a.ntt_gpu - before.ntt_gpu, a.ntt_fallback - before.ntt_fallback,
        a.merkle_gpu - before.merkle_gpu, a.merkle_fallback - before.merkle_fallback,
        a.whir_gpu - before.whir_gpu, a.whir_fallback - before.whir_fallback,
        a.stacked_gpu - before.stacked_gpu, a.stacked_fallback - before.stacked_fallback,
        a.zerocheck_gpu - before.zerocheck_gpu, a.zerocheck_fallback - before.zerocheck_fallback,
        a.grind_gpu - before.grind_gpu, a.grind_fallback - before.grind_fallback,
        a.gkr_gpu - before.gkr_gpu, a.gkr_fallback - before.gkr_fallback,
        a.gkr_input_gpu - before.gkr_input_gpu, a.gkr_input_fallback - before.gkr_input_fallback,
    )
}

/// Bench (ignored): GPU BN254 Merkle trees over `2^BN_LOG_H` rows of `width` values: the wall
/// time of each tree (the GPU time of its command buffer is the `metal_run` debug event, so run
/// with `RUST_LOG=openvm_metal_common=debug`). A row of up to 16 values is one width-3 permutation
/// and each tree node one width-2 permutation.
#[test]
#[ignore = "bench"]
fn bn254_merkle_bench() {
    use openvm_stark_backend::{
        prover::metal::{gpu_hasher, merkle_layers},
        StarkProtocolConfig,
    };
    use openvm_stark_sdk::{
        config::baby_bear_bn254_poseidon2::{BabyBearBn254Poseidon2Config, Digest},
        p3_baby_bear::BabyBear,
    };
    use rand::{rngs::StdRng, Rng, SeedableRng};

    let _guard = common::setup();
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "openvm_metal_common=debug".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .init();
    let log_h = env("BN_LOG_H", 22);
    let reps = env("BN_REPS", 3);
    let config = BabyBearBn254Poseidon2Config::default_from_params(params(18));
    let gpu = gpu_hasher(config.hasher()).expect("the config declares its constants");
    let mut rng = StdRng::seed_from_u64(1);
    for width in [9usize, 16, 18, 32] {
        let height = 1usize << log_h;
        let vals: Vec<BabyBear> = (0..width * height).map(|_| rng.random()).collect();
        for rep in 0..reps {
            let start = Instant::now();
            let layers = merkle_layers::<BabyBear, Digest>(gpu, &vals, width, height, 1)
                .expect("Metal is on");
            println!(
                "2^{log_h} x {width}, tree {rep}: {:.1} ms ({} layers)",
                start.elapsed().as_secs_f64() * 1e3,
                layers.len()
            );
        }
    }
}
