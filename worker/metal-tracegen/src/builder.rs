//! The SDK's VM builder with Metal trace generation for the rv32im extensions.

use openvm_algebra_circuit::AlgebraCpuProverExt;
use openvm_bigint_circuit::Int256CpuProverExt;
use openvm_circuit::{
    arch::{
        AirInventory, ChipInventoryError, MatrixRecordArena, VmBuilder, VmChipComplex,
        VmProverExtension,
    },
    system::{SystemChipInventory, SystemCpuBuilder},
};
use openvm_cpu_backend::{CpuBackend, CpuDevice};
use openvm_deferral_circuit::DeferralCpuProverExt;
use openvm_ecc_circuit::EccCpuProverExt;
use openvm_keccak256_circuit::Keccak256CpuProverExt;
use openvm_pairing_circuit::PairingProverExt;
use openvm_sdk_config::SdkVmConfig;
use openvm_sha2_circuit::Sha2CpuProverExt;
use openvm_stark_backend::{EngineDeviceCtx, StarkEngine};
use openvm_stark_sdk::config::baby_bear_poseidon2::{BabyBearPoseidon2Config, F};

use crate::Rv32ImMetalProverExt;

type SC = BabyBearPoseidon2Config;

/// [`SdkVmCpuBuilder`](openvm_sdk_config::SdkVmCpuBuilder) whose rv32im chips fill their traces on
/// the GPU. It builds the same AIRs in the same order, so keys and proofs are the CPU builder's.
#[derive(Copy, Clone, Default)]
pub struct SdkVmMetalBuilder;

impl<E> VmBuilder<E> for SdkVmMetalBuilder
where
    E: StarkEngine<SC = SC, PB = CpuBackend<SC>, PD = CpuDevice<SC>>,
{
    type VmConfig = SdkVmConfig;
    type SystemChipInventory = SystemChipInventory<SC>;
    type RecordArena = MatrixRecordArena<F>;

    fn create_chip_complex(
        &self,
        config: &SdkVmConfig,
        circuit: AirInventory<SC>,
        device_ctx: &EngineDeviceCtx<E>,
    ) -> Result<
        VmChipComplex<SC, Self::RecordArena, E::PB, Self::SystemChipInventory>,
        ChipInventoryError,
    > {
        let config = config.to_inner();
        let mut chip_complex = VmBuilder::<E>::create_chip_complex(
            &SystemCpuBuilder,
            &config.system,
            circuit,
            device_ctx,
        )?;
        let inventory = &mut chip_complex.inventory;
        // The order of the extensions is the CPU builder's: it is the order of the AIRs.
        if let Some(rv32i) = &config.rv32i {
            VmProverExtension::<E, _, _>::extend_prover(&Rv32ImMetalProverExt, rv32i, inventory)?;
        }
        if let Some(io) = &config.io {
            VmProverExtension::<E, _, _>::extend_prover(&Rv32ImMetalProverExt, io, inventory)?;
        }
        if let Some(keccak) = &config.keccak {
            VmProverExtension::<E, _, _>::extend_prover(&Keccak256CpuProverExt, keccak, inventory)?;
        }
        if let Some(sha2) = &config.sha2 {
            VmProverExtension::<E, _, _>::extend_prover(&Sha2CpuProverExt, sha2, inventory)?;
        }
        if let Some(rv32m) = &config.rv32m {
            VmProverExtension::<E, _, _>::extend_prover(&Rv32ImMetalProverExt, rv32m, inventory)?;
        }
        if let Some(bigint) = &config.bigint {
            VmProverExtension::<E, _, _>::extend_prover(&Int256CpuProverExt, bigint, inventory)?;
        }
        if let Some(modular) = &config.modular {
            VmProverExtension::<E, _, _>::extend_prover(&AlgebraCpuProverExt, modular, inventory)?;
        }
        if let Some(fp2) = &config.fp2 {
            VmProverExtension::<E, _, _>::extend_prover(&AlgebraCpuProverExt, fp2, inventory)?;
        }
        if let Some(pairing) = &config.pairing {
            VmProverExtension::<E, _, _>::extend_prover(&PairingProverExt, pairing, inventory)?;
        }
        if let Some(ecc) = &config.ecc {
            VmProverExtension::<E, _, _>::extend_prover(&EccCpuProverExt, ecc, inventory)?;
        }
        if let Some(deferral) = &config.deferral {
            VmProverExtension::<E, _, _>::extend_prover(
                &DeferralCpuProverExt,
                deferral,
                inventory,
            )?;
        }
        Ok(chip_complex)
    }
}
