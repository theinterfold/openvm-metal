use std::{fmt::Debug, marker::PhantomData, sync::Arc};

use derivative::Derivative;
use p3_field::Field;
use p3_symmetric::{CryptographicHasher, PseudoCompressionFunction};
#[cfg(feature = "multi-field-transcript")]
use {
    super::multi_field_packing::{checked_num_packed_f_elms, pack_f_to_sf},
    itertools::Itertools,
    p3_field::{PrimeField, PrimeField32},
    p3_symmetric::CryptographicPermutation,
};

/// Trait abstracting Merkle tree hash operations. This trait is used as part of the definition of
/// the [`StarkProtocolConfig`](crate::StarkProtocolConfig).
///
/// The `MerkleHasher` is parameterized over the base field `F` used as leaves,
/// and provides a `Digest` type for internal nodes.
pub trait MerkleHasher: 'static + Clone + Send + Sync {
    type F: Field;
    type Digest: 'static + Copy + Send + Sync + PartialEq;

    /// Hash a slice of field elements into a digest (used for leaf hashing).
    fn hash_slice(&self, vals: &[Self::F]) -> Self::Digest;

    /// Compress two digests into one (used for internal Merkle tree nodes).
    fn compress(&self, left: Self::Digest, right: Self::Digest) -> Self::Digest;

    /// The round constants of the BN254 Poseidon2 permutations this hasher is built from, when it
    /// is `Poseidon2(width 3)` row hashing of BabyBear values (packed into BN254 elements) with
    /// `Poseidon2(width 2)` compression, and `Digest` is `[Bn254; 1]`. Provers that run these
    /// permutations on another device use them; `None` for any other hasher.
    fn bn254_poseidon2(&self) -> Option<&Bn254Poseidon2Params> {
        None
    }

    /// Compress a vector of digests (must be power-of-two length) into a single digest
    /// by repeated binary compression.
    fn tree_compress(&self, mut hashes: Vec<Self::Digest>) -> Self::Digest {
        debug_assert!(hashes.len().is_power_of_two());
        while hashes.len() > 1 {
            let mut next = Vec::with_capacity(hashes.len() / 2);
            for pair in hashes.chunks_exact(2) {
                next.push(self.compress(pair[0], pair[1]));
            }
            hashes = next;
        }
        hashes.pop().unwrap()
    }
}

/// The round constants of one BN254 Poseidon2 permutation, in the order the permutation uses them:
/// the initial external rounds (`width` elements each), the internal rounds (one element each,
/// added to the first state element) and the terminal external rounds. Every element is the 8
/// little-endian 32-bit limbs of its Montgomery form (`R = 2^256`), the memory layout of
/// `p3_bn254::Bn254`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bn254Poseidon2Rounds {
    pub initial: Vec<[u32; 8]>,
    pub internal: Vec<[u32; 8]>,
    pub terminal: Vec<[u32; 8]>,
}

/// The two BN254 Poseidon2 permutations of a Merkle hasher: width 3 (rate 2, rows) and width 2
/// (compression); see [`MerkleHasher::bn254_poseidon2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bn254Poseidon2Params {
    pub width3: Bn254Poseidon2Rounds,
    pub width2: Bn254Poseidon2Rounds,
}

/// [MerkleHasher] implementation built from a cryptographic hash function and a compression
/// function. This struct is intended for use by the protocol verifier. Prover backends may use
/// independent but functionally equivalent implementations.
///
/// The compression function does not need to be collision-resistant and only needs to be a pseudo-cryptographic function: <https://eprint.iacr.org/2026/089>.
#[derive(Derivative, derive_new::new)]
#[derivative(
    Clone(bound = "H: Clone, C: Clone"),
    Debug(bound = "H: Debug, C: Debug")
)]
pub struct Hasher<F, Digest, H, C> {
    hash: H,
    compress: C,
    #[new(default)]
    bn254_poseidon2: Option<Arc<Bn254Poseidon2Params>>,
    _phantom: PhantomData<(F, Digest)>,
}

impl<F, Digest, H, C> Hasher<F, Digest, H, C> {
    /// Declares the constants of the BN254 Poseidon2 permutations behind `hash` and `compress`
    /// (see [`MerkleHasher::bn254_poseidon2`]). They must be the permutations' real constants.
    pub fn with_bn254_poseidon2(mut self, params: Bn254Poseidon2Params) -> Self {
        self.bn254_poseidon2 = Some(Arc::new(params));
        self
    }
}

impl<F, Digest, H, C> MerkleHasher for Hasher<F, Digest, H, C>
where
    F: Field,
    Digest: 'static + Copy + Send + Sync + PartialEq,
    H: 'static + Send + Sync + CryptographicHasher<F, Digest>,
    C: 'static + Send + Sync + PseudoCompressionFunction<Digest, 2>,
{
    type F = F;
    type Digest = Digest;

    fn hash_slice(&self, vals: &[Self::F]) -> Self::Digest {
        self.hash.hash_slice(vals)
    }

    fn compress(&self, left: Self::Digest, right: Self::Digest) -> Self::Digest {
        self.compress.compress([left, right])
    }

    fn bn254_poseidon2(&self) -> Option<&Bn254Poseidon2Params> {
        self.bn254_poseidon2.as_deref()
    }
}

/// A padding-free, overwrite-mode sponge that operates natively over `PF` but accepts elements
/// of `F: PrimeField32`, packing them at base-2^(F::bits()).
///
/// This differs from Plonky3's `MultiField32PaddingFreeSponge` which packs at base-2^32.
/// For BabyBear (31-bit field), base-2^31 packing is injective into BN254, whereas
/// base-2^32 packing of 8 elements can exceed the BN254 modulus.
#[cfg(feature = "multi-field-transcript")]
#[derive(Clone, Debug)]
pub struct MultiFieldHasher<F, PF, P, const WIDTH: usize, const RATE: usize, const OUT: usize> {
    permutation: P,
    num_f_elms: usize,
    _phantom: PhantomData<(F, PF)>,
}

#[cfg(feature = "multi-field-transcript")]
impl<F, PF, P, const WIDTH: usize, const RATE: usize, const OUT: usize>
    MultiFieldHasher<F, PF, P, WIDTH, RATE, OUT>
where
    F: PrimeField32,
    PF: PrimeField,
{
    pub fn new(permutation: P) -> Self {
        let num_f_elms = checked_num_packed_f_elms::<F, PF>();

        Self {
            permutation,
            num_f_elms,
            _phantom: PhantomData,
        }
    }
}

#[cfg(feature = "multi-field-transcript")]
impl<F, PF, P, const WIDTH: usize, const RATE: usize, const OUT: usize>
    CryptographicHasher<F, [PF; OUT]> for MultiFieldHasher<F, PF, P, WIDTH, RATE, OUT>
where
    F: PrimeField32,
    PF: PrimeField + Default + Copy,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn hash_iter<I>(&self, input: I) -> [PF; OUT]
    where
        I: IntoIterator<Item = F>,
    {
        let mut state = [PF::default(); WIDTH];
        for block_chunk in &input.into_iter().chunks(RATE) {
            for (chunk_id, chunk) in (&block_chunk.chunks(self.num_f_elms))
                .into_iter()
                .enumerate()
            {
                state[chunk_id] = pack_f_to_sf(&chunk.collect_vec());
            }
            state = self.permutation.permute(state);
        }

        state[..OUT].try_into().unwrap()
    }
}
