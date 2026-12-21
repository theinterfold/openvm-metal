//! openvm-metal: rough timing of the fused zerocheck/LogUp pass against the original code. The
//! span tree after each proof shows `zerocheck_round0_polys` and
//! `prover.batch_constraints.mle_rounds`:
//!
//! ```text
//! cargo test --release -p openvm-cpu-backend --test logup_zerocheck_timing -- --ignored --nocapture
//! ```

use std::{sync::Arc, time::Instant};

use openvm_cpu_backend::logup_zerocheck::fused::set_reference_only;
use openvm_stark_backend::{
    p3_air::{Air, AirBuilder, BaseAir, BaseAirWithPublicValues},
    prover::{AirProvingContext, DeviceDataTransporter, ProvingContext},
    test_utils::{MixtureFixture, TestFixture},
    PartitionedBaseAir, StarkEngine,
};
use openvm_stark_sdk::{
    config::{app_params_with_100_bits_security, baby_bear_poseidon2::BabyBearPoseidon2CpuEngine},
    utils::setup_tracing,
};
use p3_field::Field;
use p3_keccak_air::KeccakAir;
use rand::{rngs::StdRng, Rng, SeedableRng};

struct Keccak(KeccakAir);

impl<F> BaseAir<F> for Keccak {
    fn width(&self) -> usize {
        BaseAir::<F>::width(&self.0)
    }
}
impl<F: Field> BaseAirWithPublicValues<F> for Keccak {}
impl<F: Field> PartitionedBaseAir<F> for Keccak {}
impl<AB: AirBuilder> Air<AB> for Keccak {
    fn eval(&self, builder: &mut AB) {
        self.0.eval(builder);
    }
}

#[test]
#[ignore]
fn fused_against_original_timing() {
    setup_tracing();
    let engine: BabyBearPoseidon2CpuEngine =
        StarkEngine::new(app_params_with_100_bits_security(21));

    // Zerocheck only: a large constraint DAG.
    let (pk, vk) = engine.keygen(&[Arc::new(Keccak(KeccakAir {}))]);
    let d_pk = engine.device().transport_pk_to_device(&pk);
    let mut rng = StdRng::seed_from_u64(42);
    let inputs = (0..1 << 10).map(|_| rng.random()).collect();
    let trace =
        p3_keccak_air::generate_trace_rows::<openvm_stark_sdk::p3_baby_bear::BabyBear>(inputs, 0);
    for reference in [false, true, false, true] {
        set_reference_only(reference);
        let ctx = ProvingContext::new(vec![(0, AirProvingContext::simple_no_pis(trace.clone()))]);
        let start = Instant::now();
        let proof = engine.prove(&d_pk, ctx).unwrap();
        println!("keccakf reference_only={reference}: {:?}", start.elapsed());
        engine.verify(&vk, &proof).unwrap();
    }

    // Interactions, rotations, cached and preprocessed parts.
    let fx = MixtureFixture::standard(17, engine.config().clone());
    let (pk, vk) = fx.keygen(&engine);
    for reference in [false, true, false, true] {
        set_reference_only(reference);
        let start = Instant::now();
        let proof = fx.prove(&engine, &pk);
        println!("mixture reference_only={reference}: {:?}", start.elapsed());
        engine.verify(&vk, &proof).unwrap();
    }
    set_reference_only(false);
}
