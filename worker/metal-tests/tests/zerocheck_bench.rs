//! openvm-metal: time of the batch-constraint stage (`prove_zerocheck_and_logup`) on one
//! synthetic trace of `2^LOG_HEIGHT x 41` with a LoadStore-sized DAG (25 degree-3 constraints, 17
//! interactions of 9 fields), by span: GKR, round 0, PLE fold, MLE rounds. Bench: run with
//! `--ignored --nocapture`; `OPENVM_METAL_ZEROCHECK=0` keeps the folds and rounds on the CPU.
//! `LOG_HEIGHT` (default 20), `RUNS` (default 3) and `RUST_LOG` (default: the Metal runs at debug
//! level) are read from the environment.
#![cfg(target_os = "macos")]

mod common;

use std::{collections::HashMap, sync::Mutex, time::Instant};

use openvm_stark_backend::{
    interaction::InteractionBuilder,
    p3_air::{Air, BaseAir, BaseAirWithPublicValues},
    p3_field::PrimeCharacteristicRing,
    p3_matrix::{dense::RowMajorMatrix, Matrix},
    prover::{
        AirProvingContext, ColMajorMatrix, CpuColMajorBackend, DeviceDataTransporter,
        ProvingContext,
    },
    test_utils::{test_system_params_small, TestFixture},
    AirRef, PartitionedBaseAir, StarkEngine,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine},
    openvm_cpu_backend::logup_zerocheck::prove_zerocheck_and_logup,
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, Layer};

const WIDTH: usize = 41;

type Engine = BabyBearPoseidon2CpuEngine;

/// A LoadStore-sized AIR: random-looking degree-3 constraints and degree-1 interactions over 41
/// columns, with no rotation.
struct BenchAir;

impl<F> BaseAir<F> for BenchAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<F> BaseAirWithPublicValues<F> for BenchAir {}
impl<F> PartitionedBaseAir<F> for BenchAir {}

impl<AB: InteractionBuilder> Air<AB> for BenchAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0).expect("one row");
        let x: Vec<AB::Expr> = (*local).iter().map(|&v| v.into()).collect();
        let c = |n: u32| AB::Expr::from_u32(n);
        let ix = |k: usize, m: usize| (k * 7 + m * 13 + k * k) % WIDTH;
        for k in 0..25 {
            let e = x[ix(k, 1)].clone() * x[ix(k, 2)].clone() * x[ix(k, 3)].clone()
                + x[ix(k, 4)].clone() * c(k as u32 + 3)
                - x[ix(k, 5)].clone();
            builder.assert_zero(e);
        }
        // Sent and received on the same row, so that the LogUp sum is zero; the 17th has count 0.
        for j in 0..17 {
            let base = j % 8;
            let message: Vec<AB::Expr> = (0..9)
                .map(|m| {
                    if m % 3 == 0 {
                        x[ix(base + 30, m)].clone()
                    } else {
                        x[ix(base + 30, m)].clone() + x[ix(base + 31, m)].clone()
                    }
                })
                .collect();
            let count = match j {
                0..8 => x[ix(base + 50, 0)].clone(),
                8..16 => -x[ix(base + 50, 0)].clone(),
                _ => AB::Expr::ZERO,
            };
            builder.push_interaction((base % 8) as u16, message, count, 1);
        }
    }
}

struct BenchFixture {
    log_height: usize,
}

impl TestFixture<BabyBearPoseidon2Config> for BenchFixture {
    fn airs(&self) -> Vec<AirRef<BabyBearPoseidon2Config>> {
        vec![Arc::new(BenchAir)]
    }

    fn generate_proving_ctx(&self) -> ProvingContext<CpuColMajorBackend<BabyBearPoseidon2Config>> {
        let mut rng = StdRng::seed_from_u64(1);
        let values = (0..WIDTH << self.log_height)
            .map(|_| BabyBear::from_u32(rng.random_range(0..1 << 30)))
            .collect();
        let trace = RowMajorMatrix::new(values, WIDTH);
        ProvingContext {
            per_trace: vec![(
                0,
                AirProvingContext::simple_no_pis(ColMajorMatrix::from_row_major(&trace)),
            )],
        }
    }
}

/// Wall time of every closed span, by name.
#[derive(Default)]
struct Spans(Mutex<HashMap<String, Vec<f64>>>);

struct Started(Instant);

struct Collect(Arc<Spans>);

impl<S> Layer<S> for Collect
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_new_span(
        &self,
        _attrs: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        ctx.span(id)
            .unwrap()
            .extensions_mut()
            .insert(Started(Instant::now()));
    }

    fn on_close(&self, id: tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        let span = ctx.span(&id).unwrap();
        let ms = span
            .extensions()
            .get::<Started>()
            .map(|s| s.0.elapsed().as_secs_f64() * 1e3);
        if let Some(ms) = ms {
            self.0
                 .0
                .lock()
                .unwrap()
                .entry(span.name().to_string())
                .or_default()
                .push(ms);
        }
    }
}

#[test]
#[ignore = "bench"]
fn zerocheck_stage_bench() {
    let _lock = common::setup();
    let log_height: usize = std::env::var("LOG_HEIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let runs: usize = std::env::var("RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let spans: Arc<Spans> = Arc::default();
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "openvm_metal_common=debug".into());
    tracing_subscriber::registry()
        .with(Collect(spans.clone()).with_filter(tracing_subscriber::filter::LevelFilter::INFO))
        .with(
            tracing_subscriber::fmt::layer()
                .with_filter(tracing_subscriber::EnvFilter::new(filter)),
        )
        .init();

    let l_skip = 4;
    let mut params = test_system_params_small(l_skip, log_height - l_skip, 4);
    params.max_constraint_degree = 3;
    let engine = Engine::new(params);
    let fx = BenchFixture { log_height };
    let (pk, _vk) = fx.keygen(&engine);
    let dag = &pk.per_air[0].vk.symbolic_constraints;
    println!(
        "dag nodes {}, constraints {}, interactions {}",
        dag.constraints.nodes.len(),
        dag.constraints.constraint_idx.len(),
        dag.interactions.len()
    );
    let ctx = fx.generate_proving_ctx();
    let device = engine.device();
    let d_pk = device.transport_pk_to_device(&pk);
    let d_ctx = device.transport_proving_ctx_to_device(&ctx);
    drop(ctx);
    for run in 0..runs {
        spans.0.lock().unwrap().clear();
        let mut transcript = engine.initial_transcript();
        let start = Instant::now();
        prove_zerocheck_and_logup::<BabyBearPoseidon2Config, _>(&mut transcript, &d_pk, &d_ctx)
            .expect("the stage runs");
        let wall = start.elapsed().as_secs_f64() * 1e3;
        let spans = spans.0.lock().unwrap();
        let get = |name: &str| spans.get(name).map_or(f64::NAN, |v| v.iter().sum());
        println!(
            "run {run}: stage {wall:.1} ms | gkr {:.1} | round0 {:.1} | fold_ple {:.1} | mle_rounds {:.1}",
            get("prove_zerocheck_and_logup"),
            get("zerocheck_round0_polys"),
            get("zerocheck_fold_ple"),
            get("prover.batch_constraints.mle_rounds"),
        );
    }
    println!("{:?}", openvm_stark_backend::prover::metal::stats());
}
