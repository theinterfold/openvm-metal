//! A fibonacci-guest segment through the CPU builder and the Metal builder: the same trace
//! matrices and the same commitments, and proofs that verify.

use std::sync::Arc;

use openvm_circuit::arch::{
    instructions::exe::VmExe, MatrixRecordArena, PreflightExecutionOutput, Streams, VirtualMachine,
    VmBuilder, VmInstance,
};
use openvm_cpu_backend::CpuBackend;
use openvm_metal_tracegen::{stats, SdkVmMetalBuilder};
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder, TranspilerConfig};
use openvm_stark_backend::{
    keygen::types::MultiStarkProvingKey, p3_field::PrimeCharacteristicRing, p3_matrix::Matrix,
    prover::ProvingContext, StarkEngine,
};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security,
    baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine, F},
    DEFAULT_APP_L_SKIP,
};
use openvm_transpiler::{elf::Elf, FromElf};

type Engine = BabyBearPoseidon2CpuEngine;
type SC = BabyBearPoseidon2Config;

const FIB_ELF: &[u8] = include_bytes!("../../fixtures/fibonacci.elf");
/// Guest memory is 2^29 bytes.
const MEM_SIZE: u32 = 1 << 29;

fn input(n: u64) -> Streams<F> {
    let bytes = n.to_le_bytes();
    Streams::new(vec![bytes
        .iter()
        .map(|b| F::from_u8(*b))
        .collect::<Vec<F>>()])
}

struct Segmented<VB: VmBuilder<Engine>> {
    instance: VmInstance<Engine, VB>,
    pk: MultiStarkProvingKey<SC>,
}

fn setup<VB>(builder: VB) -> Segmented<VB>
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig>,
{
    let config = SdkVmConfig::riscv32();
    let elf = Elf::decode(FIB_ELF, MEM_SIZE).unwrap();
    let exe = Arc::new(VmExe::from_elf(elf, config.transpiler()).unwrap());
    let engine = Engine::new(app_params_with_100_bits_security(DEFAULT_APP_L_SKIP + 19));
    let (vm, pk) = VirtualMachine::new_with_keygen(engine, builder, config).unwrap();
    let cached = vm.commit_program_on_device(&exe.program);
    let instance = VmInstance::new(vm, exe, cached).unwrap();
    Segmented { instance, pk }
}

type Ctx = ProvingContext<CpuBackend<SC>>;

/// Sorts the rows of the Poseidon2 periphery trace. Its CPU chip lists them in the order of a
/// concurrent hash map, which changes from run to run. The AIR constrains each row on its own, so any
/// order is a valid trace, but the traces and commitments of two runs are only equal in a fixed one.
fn sort_poseidon2_rows(ctx: &mut Ctx, names: &[String]) {
    let mut sorted = 0;
    for (air, trace) in &mut ctx.per_trace {
        if !names[*air].starts_with("Poseidon2PeripheryAir") {
            continue;
        }
        let main = &mut trace.common_main;
        let mut rows: Vec<Vec<F>> = main.values.chunks(main.width).map(<[F]>::to_vec).collect();
        rows.sort_unstable();
        main.values = rows.concat();
        sorted += 1;
    }
    assert_eq!(sorted, 1, "one Poseidon2 periphery trace");
}

/// Every segment's proving context, in order, and the proofs of the contexts.
fn contexts<VB>(run: &mut Segmented<VB>, n: u64) -> (Vec<Ctx>, Vec<serde_json::Value>)
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig, RecordArena = MatrixRecordArena<F>>,
{
    let instance = &mut run.instance;
    instance.reset_state(input(n));
    let exe = instance.exe().clone();
    let vm = &mut instance.vm;
    let metered_ctx = vm.build_metered_ctx(&exe);
    let interpreter = vm.metered_interpreter(&exe).unwrap();
    let (segments, _) = interpreter.execute_metered(input(n), metered_ctx).unwrap();
    let mut state = instance.state_mut().take();
    let vm = &mut instance.vm;
    let names: Vec<String> = run
        .pk
        .per_air
        .iter()
        .map(|pk| pk.air_name.clone())
        .collect();
    let mut ctxs = vec![];
    let mut proofs = vec![];
    for segment in segments {
        let from_state = state.take().unwrap();
        vm.transport_init_memory_to_device(&from_state.memory);
        let PreflightExecutionOutput {
            system_records,
            record_arenas,
            to_state,
        } = vm
            .execute_preflight(
                &mut instance.interpreter,
                from_state,
                Some(segment.num_insns),
                &segment.trace_heights,
            )
            .unwrap();
        state = Some(to_state);
        let mut ctx = vm
            .generate_proving_ctx(system_records, record_arenas)
            .unwrap();
        sort_poseidon2_rows(&mut ctx, &names);
        let copy = ProvingContext::new(
            ctx.per_trace
                .iter()
                .map(|(i, c)| {
                    (
                        *i,
                        openvm_stark_backend::prover::AirProvingContext {
                            cached_mains: c.cached_mains.clone(),
                            common_main: c.common_main.clone(),
                            public_values: c.public_values.clone(),
                        },
                    )
                })
                .collect(),
        );
        let proof = vm.engine.prove(vm.pk(), ctx).unwrap();
        vm.engine.verify(&run.pk.get_vk(), &proof).unwrap();
        proofs.push(serde_json::to_value(&proof).unwrap());
        ctxs.push(copy);
    }
    (ctxs, proofs)
}

fn check(n: u64) {
    std::env::set_var("OPENVM_METAL_MIN_LEN", "1");
    let mut cpu = setup(SdkVmCpuBuilder);
    let (cpu_ctxs, cpu_proofs) = contexts(&mut cpu, n);
    let before = stats();
    let mut metal = setup(SdkVmMetalBuilder);
    let (metal_ctxs, metal_proofs) = contexts(&mut metal, n);
    let after = stats();
    assert!(
        after.gpu_chips > before.gpu_chips,
        "the Metal builder should fill some traces on the GPU"
    );
    assert_eq!(after.fallbacks, before.fallbacks);

    assert_eq!(cpu_ctxs.len(), metal_ctxs.len());
    for (cpu_ctx, metal_ctx) in cpu_ctxs.iter().zip(&metal_ctxs) {
        assert_eq!(cpu_ctx.per_trace.len(), metal_ctx.per_trace.len());
        for ((i, a), (j, b)) in cpu_ctx.per_trace.iter().zip(&metal_ctx.per_trace) {
            assert_eq!(i, j);
            assert_eq!(a.public_values, b.public_values, "AIR {i}: public values");
            assert_eq!(a.common_main.height(), b.common_main.height(), "AIR {i}");
            assert!(
                a.common_main.values == b.common_main.values,
                "AIR {i}: the traces differ"
            );
        }
    }
    // Equal traces give equal commitments. The rest of a proof is not byte-deterministic even
    // between two runs of the CPU builder (the proof-of-work witnesses are found in parallel), so
    // it is checked by verifying: `contexts` verified every proof.
    assert_eq!(cpu_proofs.len(), metal_proofs.len());
    for (a, b) in cpu_proofs.iter().zip(&metal_proofs) {
        for key in ["common_main_commit", "trace_vdata", "public_values"] {
            assert!(a[key] == b[key], "the proofs differ in {key}");
        }
    }
    println!(
        "{} segment(s) identical; GPU chips {}, of which staged {}",
        cpu_ctxs.len(),
        after.gpu_chips - before.gpu_chips,
        after.staged_chips - before.staged_chips
    );
}

#[test]
fn small_segment() {
    check(1_000);
}

#[test]
fn larger_segment() {
    check(60_000);
}
