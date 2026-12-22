use openvm_stark_backend::hasher::{Bn254Poseidon2Params, Bn254Poseidon2Rounds};
use p3_bn254::Bn254;
use p3_poseidon2::{
    ExternalLayerConstants, ExternalLayerConstructor, InternalLayerConstructor, Poseidon2,
};

#[derive(Clone, Debug)]
pub struct Poseidon2Bn254Constants<const WIDTH: usize> {
    initial_external_rc: Vec<[Bn254; WIDTH]>,
    internal_rc: Vec<Bn254>,
    terminal_external_rc: Vec<[Bn254; WIDTH]>,
    /// The diagonal entries (minus one) of the internal MDS matrix:
    /// `M_I = I + diag(mat_internal_diag_m_1)`.
    mat_internal_diag_m_1: [Bn254; WIDTH],
}

impl<const WIDTH: usize> Poseidon2Bn254Constants<WIDTH> {
    pub fn new(
        rounds_f: usize,
        rounds_p: usize,
        initial_external_rc: Vec<[Bn254; WIDTH]>,
        internal_rc: Vec<Bn254>,
        terminal_external_rc: Vec<[Bn254; WIDTH]>,
        mat_internal_diag_m_1: [Bn254; WIDTH],
    ) -> Self {
        assert_eq!(initial_external_rc.len(), rounds_f / 2);
        assert_eq!(internal_rc.len(), rounds_p);
        assert_eq!(terminal_external_rc.len(), rounds_f / 2);
        Self {
            initial_external_rc,
            internal_rc,
            terminal_external_rc,
            mat_internal_diag_m_1,
        }
    }

    pub fn initial_external_rc(&self) -> &[[Bn254; WIDTH]] {
        &self.initial_external_rc
    }

    pub fn internal_rc(&self) -> &[Bn254] {
        &self.internal_rc
    }

    pub fn terminal_external_rc(&self) -> &[[Bn254; WIDTH]] {
        &self.terminal_external_rc
    }

    pub fn mat_internal_diag_m_1(&self) -> &[Bn254; WIDTH] {
        &self.mat_internal_diag_m_1
    }
}

pub fn split_flat_round_constants<const WIDTH: usize>(
    all_rc: Vec<Bn254>,
    rounds_f: usize,
    rounds_p: usize,
    mat_internal_diag_m_1: [Bn254; WIDTH],
) -> Poseidon2Bn254Constants<WIDTH> {
    let half_f = rounds_f / 2;
    let initial_external_rc = all_rc[..half_f * WIDTH]
        .chunks_exact(WIDTH)
        .map(|chunk| chunk.try_into().unwrap())
        .collect();
    let internal_rc = all_rc[half_f * WIDTH..half_f * WIDTH + rounds_p].to_vec();
    let terminal_external_rc = all_rc[half_f * WIDTH + rounds_p..]
        .chunks_exact(WIDTH)
        .map(|chunk| chunk.try_into().unwrap())
        .collect();

    Poseidon2Bn254Constants::new(
        rounds_f,
        rounds_p,
        initial_external_rc,
        internal_rc,
        terminal_external_rc,
        mat_internal_diag_m_1,
    )
}

pub fn split_row_round_constants<const WIDTH: usize>(
    mut round_constants: Vec<[Bn254; WIDTH]>,
    rounds_f: usize,
    rounds_p: usize,
    mat_internal_diag_m_1: [Bn254; WIDTH],
) -> Poseidon2Bn254Constants<WIDTH> {
    let internal_end = (rounds_f / 2) + rounds_p;
    let terminal_external_rc = round_constants.split_off(internal_end);
    let internal_rc = round_constants
        .split_off(rounds_f / 2)
        .into_iter()
        .map(|row| row[0])
        .collect();
    let initial_external_rc = round_constants;

    Poseidon2Bn254Constants::new(
        rounds_f,
        rounds_p,
        initial_external_rc,
        internal_rc,
        terminal_external_rc,
        mat_internal_diag_m_1,
    )
}

pub fn poseidon2_from_constants<ExternalPerm, InternalPerm, const WIDTH: usize, const D: u64>(
    constants: &Poseidon2Bn254Constants<WIDTH>,
) -> Poseidon2<Bn254, ExternalPerm, InternalPerm, WIDTH, D>
where
    ExternalPerm: ExternalLayerConstructor<Bn254, WIDTH>,
    InternalPerm: InternalLayerConstructor<Bn254>,
{
    Poseidon2::new(
        ExternalLayerConstants::new(
            constants.initial_external_rc().to_vec(),
            constants.terminal_external_rc().to_vec(),
        ),
        constants.internal_rc().to_vec(),
    )
}

/// The Montgomery form of `x` as 8 little-endian 32-bit limbs (`Bn254` stores 4 little-endian
/// 64-bit limbs of it).
fn monty_limbs(x: &Bn254) -> [u32; 8] {
    const _: () = assert!(std::mem::size_of::<Bn254>() == 32 && std::mem::align_of::<Bn254>() == 8);
    // SAFETY: `Bn254` is one `[u64; 4]` of Montgomery-form limbs (as in the CUDA backend, which
    // casts its digests to `[u64; 4]` the same way).
    let limbs = unsafe { std::mem::transmute::<Bn254, [u64; 4]>(*x) };
    std::array::from_fn(|i| (limbs[i / 2] >> (32 * (i % 2))) as u32)
}

fn rounds<const WIDTH: usize>(constants: &Poseidon2Bn254Constants<WIDTH>) -> Bn254Poseidon2Rounds {
    let external = |rc: &[[Bn254; WIDTH]]| rc.iter().flatten().map(monty_limbs).collect();
    Bn254Poseidon2Rounds {
        initial: external(constants.initial_external_rc()),
        internal: constants.internal_rc().iter().map(monty_limbs).collect(),
        terminal: external(constants.terminal_external_rc()),
    }
}

/// The constants of the default width-3 and width-2 permutations, for provers that run the
/// Merkle hasher on another device (`MerkleHasher::bn254_poseidon2`).
pub fn bn254_poseidon2_params() -> Bn254Poseidon2Params {
    use super::{
        width2::default_bn254_poseidon2_width2_constants,
        width3::default_bn254_poseidon2_width3_constants,
    };
    Bn254Poseidon2Params {
        width3: rounds(default_bn254_poseidon2_width3_constants()),
        width2: rounds(default_bn254_poseidon2_width2_constants()),
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;
    use p3_field::{Field, PrimeCharacteristicRing, PrimeField};

    use super::*;

    /// The limbs are the Montgomery form `x * 2^256 mod p`, 32 bits at a time, little-endian.
    #[test]
    fn monty_limbs_are_the_montgomery_form() {
        let p = Bn254::order();
        let big = |limbs: &[u32; 8]| {
            limbs
                .iter()
                .rev()
                .fold(BigUint::ZERO, |acc, &l| (acc << 32) + l)
        };
        let samples = [
            Bn254::ZERO,
            Bn254::ONE,
            Bn254::TWO,
            -Bn254::ONE,
            Bn254::from_biguint((BigUint::from(1u8) << 200) + 3u8).unwrap(),
            Bn254::from_biguint(&p - 12345u32).unwrap(),
        ];
        for x in samples {
            assert_eq!(
                big(&monty_limbs(&x)),
                (x.as_canonical_biguint() << 256) % &p
            );
        }
    }

    #[test]
    fn params_have_the_round_counts_of_the_permutations() {
        let params = bn254_poseidon2_params();
        assert_eq!(
            (
                params.width3.initial.len(),
                params.width3.internal.len(),
                params.width3.terminal.len()
            ),
            (12, 56, 12)
        );
        assert_eq!(
            (
                params.width2.initial.len(),
                params.width2.internal.len(),
                params.width2.terminal.len()
            ),
            (6, 50, 6)
        );
    }
}
