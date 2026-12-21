use itertools::{izip, Itertools};
use p3_field::PrimeCharacteristicRing;
use p3_util::log2_strict_usize;
use tracing::{info, info_span, instrument};

#[cfg(feature = "metrics")]
use crate::prover::metrics::trace_metrics;
use crate::{
    proof::{BatchConstraintProof, GkrProof, Proof, StackingProof, TraceVData, WhirProof},
    FiatShamirTranscript, StarkProtocolConfig,
};

mod cpu_backend;
pub mod error;
mod hal;
mod logup_zerocheck;
mod matrix;
/// openvm-metal: GPU entry points for the CPU backend. Each returns `None` when Metal is off,
/// unavailable, or the input is too small, and the caller then runs its CPU code.
pub mod metal;
pub mod metrics;
pub mod poly;
pub mod stacked_pcs;
pub mod stacked_reduction;
pub mod sumcheck;
mod types;
pub mod whir;

pub use cpu_backend::*;
pub use error::*;
pub use hal::*;
pub use logup_zerocheck::*;
pub use matrix::*;
pub use types::*;

/// Trait for STARK/SNARK proving at the highest abstraction level.
pub trait Prover {
    type ProvingKeyView<'a>
    where
        Self: 'a;
    type ProvingContext<'a>
    where
        Self: 'a;
    type Proof;
    type Error;

    /// The prover should own the challenger, whose state mutates during proving.
    fn prove<'a>(
        &'a mut self,
        pk: Self::ProvingKeyView<'a>,
        ctx: Self::ProvingContext<'a>,
    ) -> Result<Self::Proof, Self::Error>;
}

pub struct Coordinator<SC: StarkProtocolConfig, PB: ProverBackend, PD, TS> {
    pub backend: PB,
    pub device: PD,
    pub(crate) transcript: TS,
    _sc: std::marker::PhantomData<SC>,
}

impl<SC: StarkProtocolConfig, PB: ProverBackend, PD, TS> Coordinator<SC, PB, PD, TS> {
    pub fn new(backend: PB, device: PD, transcript: TS) -> Self {
        Self {
            backend,
            device,
            transcript,
            _sc: std::marker::PhantomData,
        }
    }
}

impl<SC, PB, PD, TS> Prover for Coordinator<SC, PB, PD, TS>
where
    SC: StarkProtocolConfig,
    PB: ProverBackend<Val = SC::F, Challenge = SC::EF, Commitment = SC::Digest>,
    PD: ProverDevice<PB, TS>,
    PD::Artifacts: Into<PD::OpeningPoints>,
    PD::PartialProof: Into<(GkrProof<SC>, BatchConstraintProof<SC>)>,
    PD::OpeningProof: Into<(StackingProof<SC>, WhirProof<SC>)>,
    TS: FiatShamirTranscript<SC>,
{
    type Proof = Proof<SC>;
    type Error = <PD as ProverDevice<PB, TS>>::Error;
    type ProvingKeyView<'a>
        = &'a DeviceMultiStarkProvingKey<PB>
    where
        Self: 'a;

    type ProvingContext<'a>
        = ProvingContext<PB>
    where
        Self: 'a;

    /// Specialized prove for InteractiveAirs.
    /// Handles trace generation of the permutation traces.
    /// Assumes the main traces have been generated and committed already.
    ///
    /// The [DeviceMultiStarkProvingKey] should already be filtered to only include the relevant
    /// AIR's proving keys.
    #[instrument(
        name = "stark_prove_excluding_trace",
        level = "info",
        skip_all,
        fields(phase = "prover")
    )]
    fn prove<'a>(
        &'a mut self,
        mpk: &'a DeviceMultiStarkProvingKey<PB>,
        unsorted_ctx: ProvingContext<PB>,
    ) -> Result<Self::Proof, Self::Error> {
        // openvm-metal: OPENVM_VERIFY_EACH=1 verifies every proof right after it is made.
        let verify_from = std::env::var_os("OPENVM_VERIFY_EACH")
            .is_some_and(|v| v == "1")
            .then(|| self.transcript.clone());
        let transcript = &mut self.transcript;
        transcript.observe_commit(mpk.vk_pre_hash);

        let ctx = unsorted_ctx.into_sorted();
        // `ctx` should NOT be permuted anymore: the ordering by `trace_idx` is now fixed.

        let num_airs_present = ctx.per_trace.len();
        info!(num_airs_present);

        let _main_commit_span = info_span!("prover.main_trace_commit", phase = "prover").entered();
        let (common_main_commit, common_main_pcs_data) = {
            let traces = ctx
                .common_main_traces()
                .map(|(_, trace)| trace)
                .collect_vec();
            self.device.commit(&traces)?
        };

        let mut trace_vdata: Vec<Option<TraceVData<SC>>> = vec![None; mpk.per_air.len()];
        let mut public_values: Vec<Vec<SC::F>> = vec![Vec::new(); mpk.per_air.len()];

        // Hypercube dimension per trace (present AIR)
        for (air_id, trace_ctx) in &ctx.per_trace {
            let trace_height = trace_ctx.common_main.height();
            let log_height = log2_strict_usize(trace_height);

            trace_vdata[*air_id] = Some(TraceVData::<SC> {
                log_height,
                cached_commitments: trace_ctx
                    .cached_mains
                    .iter()
                    .map(|cd| cd.commitment)
                    .collect(),
            });
            public_values[*air_id] = trace_ctx.public_values.clone();
        }
        #[cfg(feature = "metrics")]
        trace_metrics::<SC, _>(mpk, &trace_vdata).emit();

        // Only observe commits for present AIRs.
        // Commitments order:
        // - 1 commitment of all common main traces
        // - for each air:
        //   - preprocessed commit if present
        //   - for each cached main trace
        //     - 1 commitment
        transcript.observe_commit(common_main_commit);
        drop(_main_commit_span);

        for (trace_vdata, pvs, pk) in izip!(&trace_vdata, &public_values, &mpk.per_air) {
            if !pk.vk.is_required {
                transcript.observe(SC::F::from_bool(trace_vdata.is_some()));
            }
            if let Some(trace_vdata) = trace_vdata {
                if let Some(cd) = &pk.preprocessed_data {
                    transcript.observe_commit(cd.commitment);
                } else {
                    transcript.observe(SC::F::from_usize(trace_vdata.log_height));
                }
                for commit in &trace_vdata.cached_commitments {
                    transcript.observe_commit(*commit);
                }
            }
            for pv in pvs {
                transcript.observe(*pv);
            }
        }

        let (constraints_proof, r) =
            self.device
                .prove_rap_constraints(transcript, mpk, &ctx, &common_main_pcs_data)?;

        let opening_proof =
            self.device
                .prove_openings(transcript, mpk, ctx, common_main_pcs_data, r.into())?;

        let (gkr_proof, batch_constraint_proof) = constraints_proof.into();
        let (stacking_proof, whir_proof) = opening_proof.into();

        let proof = Proof::<SC> {
            public_values,
            trace_vdata,
            common_main_commit,
            gkr_proof,
            batch_constraint_proof,
            stacking_proof,
            whir_proof,
        };
        // openvm-metal: log a digest of each proof so builds can be compared byte for byte.
        if std::env::var_os("OPENVM_PROOF_HASH").is_some() {
            use std::hash::Hasher;
            let bytes = postcard::to_allocvec(&proof).expect("proof serializes");
            let mut hasher = std::hash::DefaultHasher::new();
            hasher.write(&bytes);
            info!(proof_hash = %format!("{:016x}", hasher.finish()), proof_bytes = bytes.len(), "proof_digest");
            let part = |value: &dyn erased_part::Part| -> String {
                let mut hasher = std::hash::DefaultHasher::new();
                hasher.write(&value.bytes());
                format!("{:08x}", hasher.finish() >> 32)
            };
            info!(
                public_values = %part(&proof.public_values),
                trace_vdata = %part(&proof.trace_vdata),
                common_main_commit = %part(&proof.common_main_commit),
                gkr = %part(&proof.gkr_proof),
                batch_constraint = %part(&proof.batch_constraint_proof),
                stacking = %part(&proof.stacking_proof),
                whir = %part(&proof.whir_proof),
                "proof_parts"
            );
        }
        if let Some(mut verify_ts) = verify_from {
            // A requested check that cannot run must not look like a passed one.
            let config = self
                .device
                .protocol_config()
                .and_then(|c| c.downcast_ref::<SC>())
                .expect("OPENVM_VERIFY_EACH=1, but this device cannot give its protocol config");
            let _span = info_span!("verify_each").entered();
            let mvk = mpk.get_vk::<SC>();
            match crate::verifier::verify(config, &mvk, &proof, &mut verify_ts) {
                Ok(()) => info!("proof_verified ok"),
                Err(e) => panic!("openvm-metal: proof does not verify: {e:?}"),
            }
        }
        Ok(proof)
    }
}

/// openvm-metal: serializes a proof part for the `proof_parts` digest log.
mod erased_part {
    pub trait Part {
        fn bytes(&self) -> Vec<u8>;
    }
    impl<T: serde::Serialize> Part for T {
        fn bytes(&self) -> Vec<u8> {
            postcard::to_allocvec(self).expect("proof part serializes")
        }
    }
}
