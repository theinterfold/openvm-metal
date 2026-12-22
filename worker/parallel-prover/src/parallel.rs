//! Benchmark variant: the same proof as `sdk.app_prover(exe).prove(input)` followed by
//! `sdk.agg_prover().prove_vm(..)`, with segment proving and the leaf aggregation layer spread
//! over `workers` threads.
//!
//! Application: one producer runs metered execution, then per segment preflight + trace
//! generation in order (as `VirtualMachine::prove_continuations` does); workers each own an engine
//! and device key and run `engine.prove`. User public values are computed as in
//! `prove_continuations`. Aggregation: the leaf layer's chunks are independent, so they are proved
//! in parallel; the internal layers follow `AggProver::prove_vm` exactly.
use std::sync::{mpsc, Arc, Mutex};

use eyre::{eyre, Result, WrapErr};
use openvm_circuit::{
    arch::{
        execution_mode::Segment, hasher::poseidon2::vm_poseidon2_hasher, instructions::exe::VmExe,
        ContinuationVmProof, PreflightExecutionOutput, VmInstance,
    },
    system::memory::merkle::public_values::UserPublicValuesProof,
};
use openvm_continuations::{circuit::inner::ProofsType, prover::ChildVkKind};
use openvm_sdk::{
    prover::{
        vm::{new_local_prover, types::VmProvingKey},
        AggProver, InternalLayerMetadata,
    },
    DefaultStarkEngine, StdIn, F, SC,
};
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder};
use openvm_stark_backend::{
    proof::Proof,
    prover::{DeviceDataTransporter, ProvingContext},
    StarkEngine,
};
use openvm_verify_stark_host::VmStarkProof;

// The scheduler drives the CPU prover (with Metal when OPENVM_METAL=1); a CUDA build would need the
// SDK's GPU builder and aggregation engine. Use the Interfold worker for CUDA.
#[cfg(feature = "cuda")]
compile_error!("worker/parallel-prover supports the CPU/Metal backend only");

type Engine = DefaultStarkEngine;
type Ctx = ProvingContext<<Engine as StarkEngine>::PB>;
/// The engine `AggProver` uses on a CPU build (sdk/src/prover/agg.rs).
type AggEngine = openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine;

pub fn prove_app_parallel(
    vm_pk: &VmProvingKey<SdkVmConfig>,
    exe: VmExe<F>,
    input: StdIn<F>,
    workers: usize,
) -> Result<ContinuationVmProof<SC>> {
    let workers = workers.max(1);
    let mut instance: VmInstance<Engine, SdkVmCpuBuilder> =
        new_local_prover(SdkVmCpuBuilder, vm_pk, Arc::new(exe))?;
    instance.reset_state(input.clone());
    let exe = instance.exe().clone();
    let mut state = instance.state_mut().take();
    let vm = &mut instance.vm;
    let metered_ctx = vm.build_metered_ctx(&exe);
    let metered_interpreter = vm.metered_interpreter(&exe)?;
    let (segments, _) = metered_interpreter.execute_metered(input, metered_ctx)?;
    let num_segments = segments.len();
    eprintln!("OpenVM: {num_segments} segments, {workers} proving workers");

    // At most `workers` traces wait in memory; proofs come back unbounded.
    let (tx, rx) = mpsc::sync_channel::<(usize, Ctx)>(workers);
    let rx = Arc::new(Mutex::new(rx));
    let (rtx, rrx) = mpsc::channel::<std::result::Result<(usize, Proof<SC>), String>>();

    let mut proofs: Vec<Option<Proof<SC>>> = (0..num_segments).map(|_| None).collect();
    std::thread::scope(|scope| -> Result<()> {
        // Only workers hold the receiver, so `send` fails once every worker has exited.
        let shared_rx = rx;
        for _ in 0..workers {
            let rx = Arc::clone(&shared_rx);
            let rtx = rtx.clone();
            scope.spawn(move || {
                let engine = Engine::new(vm_pk.get_params());
                let d_pk = engine.device().transport_pk_to_device(&*vm_pk.vm_pk);
                loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok((idx, ctx)) = job else { break };
                    let out = engine
                        .prove(&d_pk, ctx)
                        .map(|p| (idx, p))
                        .map_err(|e| e.to_string());
                    if rtx.send(out).is_err() {
                        break;
                    }
                }
            });
        }
        drop(shared_rx);
        drop(rtx);
        for (
            idx,
            Segment {
                num_insns,
                trace_heights,
                ..
            },
        ) in segments.into_iter().enumerate()
        {
            let from_state = state.take().expect("VmState missing for segment");
            vm.transport_init_memory_to_device(&from_state.memory);
            let PreflightExecutionOutput {
                system_records,
                record_arenas,
                to_state,
            } = vm.execute_preflight(
                &mut instance.interpreter,
                from_state,
                Some(num_insns),
                &trace_heights,
            )?;
            state = Some(to_state);
            let ctx = vm.generate_proving_ctx(system_records, record_arenas)?;
            tx.send((idx, ctx)).wrap_err("send segment to a worker")?;
        }
        drop(tx);
        for _ in 0..num_segments {
            let (idx, proof) = rrx
                .recv()
                .map_err(|_| eyre!("worker channel closed early"))?
                .map_err(|e| eyre!("segment proof failed: {e}"))?;
            proofs[idx] = Some(proof);
        }
        Ok(())
    })?;

    let final_memory = &state.as_ref().expect("final VmState").memory.memory;
    let top_tree = vm.memory_top_tree().expect("memory top tree").to_vec();
    let system = vm.config().as_ref();
    let user_public_values = UserPublicValuesProof::compute(
        system.memory_config.memory_dimensions(),
        system.num_public_values,
        &vm_poseidon2_hasher(),
        final_memory,
        &top_tree,
    );
    Ok(ContinuationVmProof {
        per_segment: proofs
            .into_iter()
            .map(|p| p.expect("every segment proved"))
            .collect(),
        user_public_values,
    })
}

/// `AggProver::prove_vm` with the leaf layer proved by `workers` threads.
pub fn prove_vm_parallel_leaves(
    agg: &AggProver,
    continuation_proof: ContinuationVmProof<SC>,
    workers: usize,
) -> Result<(VmStarkProof, InternalLayerMetadata)> {
    let chunks: Vec<&[Proof<SC>]> = continuation_proof
        .per_segment
        .chunks(agg.agg_tree_config.num_children_leaf)
        .collect();
    let workers = workers.max(1).min(chunks.len());
    let mut leaf_proofs: Vec<Option<Proof<SC>>> = (0..chunks.len()).map(|_| None).collect();
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let chunks = &chunks;
                scope.spawn(move || {
                    (w..chunks.len())
                        .step_by(workers)
                        .map(|i| {
                            agg.leaf_prover
                                .agg_prove_no_def::<AggEngine>(chunks[i], ChildVkKind::App)
                                .map(|p| (i, p))
                        })
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        for h in handles {
            for (i, p) in h.join().map_err(|_| eyre!("leaf worker panicked"))?? {
                leaf_proofs[i] = Some(p);
            }
        }
        Ok(())
    })?;
    let leaf_proofs: Vec<Proof<SC>> = leaf_proofs
        .into_iter()
        .map(|p| p.expect("leaf proved"))
        .collect();

    // From here on, as `AggProver::prove_vm`.
    let mut internal_node_idx = -1i64;
    let mut internal_proofs = leaf_proofs
        .chunks(agg.agg_tree_config.num_children_internal)
        .map(|proofs| {
            internal_node_idx += 1;
            agg.internal_for_leaf_prover
                .agg_prove_no_def::<AggEngine>(proofs, ChildVkKind::Standard)
        })
        .collect::<Result<Vec<_>>>()?;
    internal_proofs = internal_proofs
        .chunks(agg.agg_tree_config.num_children_internal)
        .map(|proofs| {
            internal_node_idx += 1;
            agg.internal_recursive_prover
                .agg_prove_no_def::<AggEngine>(proofs, ChildVkKind::Standard)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut internal_recursive_layer = 1u32;
    while internal_proofs.len() > 1 {
        internal_proofs = internal_proofs
            .chunks(agg.agg_tree_config.num_children_internal)
            .map(|proofs| {
                internal_node_idx += 1;
                agg.internal_recursive_prover
                    .agg_prove_no_def::<AggEngine>(proofs, ChildVkKind::RecursiveSelf)
            })
            .collect::<Result<Vec<_>>>()?;
        internal_recursive_layer += 1;
    }
    Ok((
        VmStarkProof {
            inner: internal_proofs.pop().unwrap(),
            user_pvs_proof: continuation_proof.user_public_values,
            deferral_merkle_proofs: None,
        },
        InternalLayerMetadata {
            internal_recursive_layer,
            internal_node_idx: internal_node_idx as u32,
            proofs_type: ProofsType::Vm,
        },
    ))
}
