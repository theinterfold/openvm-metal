//! The rv32im prover extension with GPU trace generation for the eight busiest AIRs.
//!
//! Each `extend_prover` follows the CPU extension (`Rv32ImCpuProverExt`) chip by chip. The chips
//! that have a kernel are wrapped in a [`MetalChip`]; the others are the CPU chips.

use std::sync::Arc;

use openvm_circuit::{
    arch::{
        AdapterTraceFiller, ChipInventory, ChipInventoryError, RowMajorMatrixArena,
        VmProverExtension,
    },
    system::memory::SharedMemoryHelper,
};
use openvm_circuit_primitives::{
    bitwise_op_lookup::{
        BitwiseOperationLookupAir, BitwiseOperationLookupChip, SharedBitwiseOperationLookupChip,
    },
    range_tuple::{RangeTupleCheckerAir, RangeTupleCheckerChip, SharedRangeTupleCheckerChip},
};
use openvm_cpu_backend::{CpuBackend, CpuDevice};
use openvm_instructions::{program::DEFAULT_PC_STEP, LocalOpcode};
use openvm_rv32im_circuit::{adapters::*, *};
use openvm_rv32im_transpiler::{
    BaseAluOpcode, BranchEqualOpcode, BranchLessThanOpcode, DivRemOpcode, LessThanOpcode,
    MulOpcode, Rv32LoadStoreOpcode, ShiftOpcode,
};
use openvm_stark_backend::StarkEngine;
use openvm_stark_sdk::config::baby_bear_poseidon2::{BabyBearPoseidon2Config, F};

use crate::chip::{KernelSpec, Lookups, MetalChip};

type SC = BabyBearPoseidon2Config;

/// Prover extension of the rv32im extensions: [`Rv32ImCpuProverExt`] with the chips of the AIRs
/// base ALU, less than, shift, load/store, branch equal, branch less than, multiplication and
/// multiplication high on the GPU.
pub struct Rv32ImMetalProverExt;

/// Columns of the adapters, from the adapter fillers.
const ALU_ADAPTER: usize = <Rv32BaseAluAdapterFiller<8> as AdapterTraceFiller<F>>::WIDTH;
const LOADSTORE_ADAPTER: usize = <Rv32LoadStoreAdapterFiller as AdapterTraceFiller<F>>::WIDTH;
const BRANCH_ADAPTER: usize = <Rv32BranchAdapterFiller as AdapterTraceFiller<F>>::WIDTH;
const MULT_ADAPTER: usize = <Rv32MultAdapterFiller as AdapterTraceFiller<F>>::WIDTH;

fn spec(
    kernel: &'static str,
    adapter_words: usize,
    core_record_bytes: usize,
    width: usize,
    param: u32,
    timestamp_max_bits: usize,
    lookups: Lookups,
) -> KernelSpec {
    KernelSpec {
        kernel,
        adapter_words,
        record_words: adapter_words + core_record_bytes.div_ceil(4),
        width,
        param,
        timestamp_max_bits: timestamp_max_bits as u32,
        lookups,
    }
}

impl<E, RA> VmProverExtension<E, RA, Rv32I> for Rv32ImMetalProverExt
where
    E: StarkEngine<SC = SC, PB = CpuBackend<SC>, PD = CpuDevice<SC>>,
    RA: RowMajorMatrixArena<F>,
{
    fn extend_prover(
        &self,
        _: &Rv32I,
        inventory: &mut ChipInventory<SC, RA, CpuBackend<SC>>,
    ) -> Result<(), ChipInventoryError> {
        let range_checker = inventory.range_checker()?.clone();
        let timestamp_max_bits = inventory.timestamp_max_bits();
        let pointer_max_bits = inventory.airs().pointer_max_bits();
        let mem_helper = SharedMemoryHelper::new(range_checker.clone(), timestamp_max_bits);

        let bitwise_lu = {
            let existing_chip = inventory
                .find_chip::<SharedBitwiseOperationLookupChip<8>>()
                .next();
            if let Some(chip) = existing_chip {
                chip.clone()
            } else {
                let air: &BitwiseOperationLookupAir<8> = inventory.next_air()?;
                let chip = Arc::new(BitwiseOperationLookupChip::new(air.bus));
                inventory.add_periphery_chip(chip.clone());
                chip
            }
        };
        let lookups = |bitwise: bool| Lookups {
            range_checker: range_checker.clone(),
            bitwise: bitwise.then(|| bitwise_lu.clone()),
            range_tuple: None,
        };

        // These calls to next_air are not strictly necessary to construct the chips, but provide a
        // safeguard to ensure that chip construction matches the circuit definition
        inventory.next_air::<Rv32BaseAluAir>()?;
        let base_alu = Rv32BaseAluChip::new(
            BaseAluFiller::new(
                Rv32BaseAluAdapterFiller::new(bitwise_lu.clone()),
                bitwise_lu.clone(),
                BaseAluOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            base_alu,
            spec(
                "tg_alu",
                ALU_ADAPTER,
                9,
                36,
                0,
                timestamp_max_bits,
                lookups(true),
            ),
        ));

        inventory.next_air::<Rv32LessThanAir>()?;
        let lt = Rv32LessThanChip::new(
            LessThanFiller::new(
                Rv32BaseAluAdapterFiller::new(bitwise_lu.clone()),
                bitwise_lu.clone(),
                LessThanOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            lt,
            spec(
                "tg_lt",
                ALU_ADAPTER,
                9,
                37,
                0,
                timestamp_max_bits,
                lookups(true),
            ),
        ));

        inventory.next_air::<Rv32ShiftAir>()?;
        let shift = Rv32ShiftChip::new(
            ShiftFiller::new(
                Rv32BaseAluAdapterFiller::new(bitwise_lu.clone()),
                bitwise_lu.clone(),
                range_checker.clone(),
                ShiftOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            shift,
            spec(
                "tg_shift",
                ALU_ADAPTER,
                9,
                53,
                0,
                timestamp_max_bits,
                lookups(true),
            ),
        ));

        inventory.next_air::<Rv32LoadStoreAir>()?;
        let load_store_chip = Rv32LoadStoreChip::new(
            LoadStoreFiller::new(
                Rv32LoadStoreAdapterFiller::new(pointer_max_bits, range_checker.clone()),
                Rv32LoadStoreOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            load_store_chip,
            spec(
                "tg_loadstore",
                LOADSTORE_ADAPTER,
                24,
                41,
                pointer_max_bits as u32,
                timestamp_max_bits,
                lookups(false),
            ),
        ));

        inventory.next_air::<Rv32LoadSignExtendAir>()?;
        let load_sign_extend = Rv32LoadSignExtendChip::new(
            LoadSignExtendFiller::new(
                Rv32LoadStoreAdapterFiller::new(pointer_max_bits, range_checker.clone()),
                range_checker.clone(),
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(load_sign_extend);

        inventory.next_air::<Rv32BranchEqualAir>()?;
        let beq = Rv32BranchEqualChip::new(
            BranchEqualFiller::new(
                Rv32BranchAdapterFiller,
                BranchEqualOpcode::CLASS_OFFSET,
                DEFAULT_PC_STEP,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            beq,
            spec(
                "tg_beq",
                BRANCH_ADAPTER,
                13,
                26,
                0,
                timestamp_max_bits,
                lookups(false),
            ),
        ));

        inventory.next_air::<Rv32BranchLessThanAir>()?;
        let blt = Rv32BranchLessThanChip::new(
            BranchLessThanFiller::new(
                Rv32BranchAdapterFiller,
                bitwise_lu.clone(),
                BranchLessThanOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            blt,
            spec(
                "tg_blt",
                BRANCH_ADAPTER,
                13,
                32,
                0,
                timestamp_max_bits,
                lookups(true),
            ),
        ));

        inventory.next_air::<Rv32JalLuiAir>()?;
        let jal_lui = Rv32JalLuiChip::new(
            Rv32JalLuiFiller::new(
                Rv32CondRdWriteAdapterFiller::new(Rv32RdWriteAdapterFiller),
                bitwise_lu.clone(),
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(jal_lui);

        inventory.next_air::<Rv32JalrAir>()?;
        let jalr = Rv32JalrChip::new(
            Rv32JalrFiller::new(
                Rv32JalrAdapterFiller,
                bitwise_lu.clone(),
                range_checker.clone(),
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(jalr);

        inventory.next_air::<Rv32AuipcAir>()?;
        let auipc = Rv32AuipcChip::new(
            Rv32AuipcFiller::new(Rv32RdWriteAdapterFiller, bitwise_lu.clone()),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(auipc);

        Ok(())
    }
}

impl<E, RA> VmProverExtension<E, RA, Rv32M> for Rv32ImMetalProverExt
where
    E: StarkEngine<SC = SC, PB = CpuBackend<SC>, PD = CpuDevice<SC>>,
    RA: RowMajorMatrixArena<F>,
{
    fn extend_prover(
        &self,
        extension: &Rv32M,
        inventory: &mut ChipInventory<SC, RA, CpuBackend<SC>>,
    ) -> Result<(), ChipInventoryError> {
        let range_checker = inventory.range_checker()?.clone();
        let timestamp_max_bits = inventory.timestamp_max_bits();
        let mem_helper = SharedMemoryHelper::new(range_checker.clone(), timestamp_max_bits);

        let bitwise_lu = {
            let existing_chip = inventory
                .find_chip::<SharedBitwiseOperationLookupChip<8>>()
                .next();
            if let Some(chip) = existing_chip {
                chip.clone()
            } else {
                let air: &BitwiseOperationLookupAir<8> = inventory.next_air()?;
                let chip = Arc::new(BitwiseOperationLookupChip::new(air.bus));
                inventory.add_periphery_chip(chip.clone());
                chip
            }
        };

        let range_tuple_checker = {
            let existing_chip = inventory
                .find_chip::<SharedRangeTupleCheckerChip<2>>()
                .find(|c| {
                    c.bus().sizes[0] >= extension.range_tuple_checker_sizes[0]
                        && c.bus().sizes[1] >= extension.range_tuple_checker_sizes[1]
                });
            if let Some(chip) = existing_chip {
                chip.clone()
            } else {
                let air: &RangeTupleCheckerAir<2> = inventory.next_air()?;
                let chip = SharedRangeTupleCheckerChip::new(RangeTupleCheckerChip::new(air.bus));
                inventory.add_periphery_chip(chip.clone());
                chip
            }
        };

        inventory.next_air::<Rv32MultiplicationAir>()?;
        let mult = Rv32MultiplicationChip::new(
            MultiplicationFiller::new(
                Rv32MultAdapterFiller,
                range_tuple_checker.clone(),
                MulOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            mult,
            spec(
                "tg_mul",
                MULT_ADAPTER,
                8,
                31,
                0,
                timestamp_max_bits,
                Lookups {
                    range_checker: range_checker.clone(),
                    bitwise: None,
                    range_tuple: Some(range_tuple_checker.clone()),
                },
            ),
        ));

        inventory.next_air::<Rv32MulHAir>()?;
        let mul_h = Rv32MulHChip::new(
            MulHFiller::new(
                Rv32MultAdapterFiller,
                bitwise_lu.clone(),
                range_tuple_checker.clone(),
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(MetalChip::new(
            mul_h,
            spec(
                "tg_mulh",
                MULT_ADAPTER,
                9,
                39,
                0,
                timestamp_max_bits,
                Lookups {
                    range_checker: range_checker.clone(),
                    bitwise: Some(bitwise_lu.clone()),
                    range_tuple: Some(range_tuple_checker.clone()),
                },
            ),
        ));

        inventory.next_air::<Rv32DivRemAir>()?;
        let div_rem = Rv32DivRemChip::new(
            DivRemFiller::new(
                Rv32MultAdapterFiller,
                bitwise_lu.clone(),
                range_tuple_checker.clone(),
                DivRemOpcode::CLASS_OFFSET,
            ),
            mem_helper.clone(),
        );
        inventory.add_executor_chip(div_rem);

        Ok(())
    }
}

// The hint store chip stays on the CPU.
impl<E, RA> VmProverExtension<E, RA, Rv32Io> for Rv32ImMetalProverExt
where
    E: StarkEngine<SC = SC, PB = CpuBackend<SC>, PD = CpuDevice<SC>>,
    RA: RowMajorMatrixArena<F>,
{
    fn extend_prover(
        &self,
        extension: &Rv32Io,
        inventory: &mut ChipInventory<SC, RA, CpuBackend<SC>>,
    ) -> Result<(), ChipInventoryError> {
        VmProverExtension::<E, RA, Rv32Io>::extend_prover(&Rv32ImCpuProverExt, extension, inventory)
    }
}
