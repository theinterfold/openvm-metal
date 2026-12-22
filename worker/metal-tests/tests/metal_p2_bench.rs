//! openvm-metal: GPU Poseidon2 throughput (bench; run with --ignored --nocapture). The GPU time of
//! every command buffer is the `metal_run` debug event, so run with
//! `RUST_LOG=openvm_metal_common=debug`.
#![cfg(target_os = "macos")]

use std::time::Instant;

use openvm_stark_backend::prover::metal::{merkle_layers, poseidon2_permute, GpuHasher};
use openvm_stark_sdk::p3_baby_bear::BabyBear;
use rand::{rngs::StdRng, Rng, SeedableRng};

#[test]
#[ignore = "bench"]
fn poseidon2_bench() {
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "openvm_metal_common=debug".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .init();
    let runs: usize = std::env::var("BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let mut rng = StdRng::seed_from_u64(7);

    let n = 1usize << 23;
    let mut states: Vec<[BabyBear; 16]> = (0..n)
        .map(|_| std::array::from_fn(|_| rng.random()))
        .collect();
    for _ in 0..runs {
        let t = Instant::now();
        poseidon2_permute(&mut states).expect("Metal is on");
        println!(
            "permute 2^23 states: wall {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    if let Some(ctx) = openvm_metal_common::context() {
        for k in ["p2_permute_test", "p2_hash_rows", "p2_compress_layer"] {
            println!("{k}: max group {}", ctx.max_group_size(k));
        }
    }

    // The commit shape: 2^21 rows of 32 values (4 permutations per leaf) and the tree above.
    for width in [32usize, 8] {
        let height = 1usize << 21;
        let vals: Vec<BabyBear> = (0..width * height).map(|_| rng.random()).collect();
        for _ in 0..runs {
            let t = Instant::now();
            let layers = merkle_layers::<BabyBear, [BabyBear; 8]>(
                GpuHasher::BabyBear,
                &vals,
                width,
                height,
                1,
            )
            .expect("Metal is on");
            println!(
                "merkle 2^21 x {width}: wall {:.1} ms ({} layers)",
                t.elapsed().as_secs_f64() * 1e3,
                layers.len()
            );
        }
    }
}
