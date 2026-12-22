use std::ops::Deref;

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing, PrimeField, PrimeField64};
use p3_maybe_rayon::prelude::*;
use tracing::instrument;

use crate::StarkProtocolConfig;

/// Unified trait describing the interface for the Fiat-Shamir transcript needed by the SWIRL
/// protocol.
pub trait FiatShamirTranscript<SC>: Clone + Send + Sync
where
    SC: StarkProtocolConfig,
{
    fn observe(&mut self, value: SC::F);
    fn sample(&mut self) -> SC::F;

    /// Implementations should pass through to [Self::observe], but no default implementation is
    /// provided since an explicit conversion from `Digest` to array of `F` is required.
    fn observe_commit(&mut self, digest: SC::Digest);

    fn observe_ext(&mut self, value: SC::EF) {
        // for i in 0..D
        for &base_val in value.as_basis_coefficients_slice() {
            self.observe(base_val);
        }
    }

    fn sample_ext(&mut self) -> SC::EF {
        SC::EF::from_basis_coefficients_fn(|_| self.sample())
    }

    /// Samples and returns an integer in the range [0, 2^bits).
    ///
    /// # Sampling bias
    ///
    /// The sampling is not uniform over `[0, 2^bits)`; it works by sampling a random field element,
    /// using its canonical embedding, and then reducing it mod 2^bits. Writing the field order as
    /// `p = c * 2^bits + r` with `0 <= r < 2^bits`, the `r` "heavy" residues `0..r` each occur with
    /// probability `(c + 1) / p` while the remaining `2^bits - r` "light" residues occur with
    /// probability `c / p`. Equivalently, residues `0..r` are favored by a factor of `(c + 1) / c`.
    /// Note residue `0` is always heavy.
    ///
    /// For BabyBear, `p - 1 = 2^27 * 15`, so `p ≡ 1 (mod 2^bits)` and thus `r = 1` for every
    /// `bits <= 27`—exactly one heavy residue (the all-zero one).
    fn sample_bits(&mut self, bits: usize) -> u64 {
        assert!(bits < (u32::BITS as usize));
        assert!((1 << bits) < SC::F::ORDER_U64);
        let rand_f: SC::F = self.sample();
        let rand_u64 = rand_f.as_canonical_u64();
        rand_u64 & ((1 << bits) - 1)
    }

    /// Checks a proof-of-work witness: observes `witness` into the transcript and accepts iff the
    /// next [`Self::sample_bits`] is zero (probability `≈ 2^{-bits}` for a random witness, so
    /// [`Self::grind`] tries `≈ 2^bits` witnesses to find one).
    ///
    /// The work is done with the transcript hash (the `observe`/`sample_bits` sponge permutation),
    /// so `bits` counts hash evaluations; the attacker's wall-clock cost is `≈ 2^bits · cost(H)`
    /// for that hash `H`. Soundness targets in bits are therefore comparable only across configs
    /// that share a grinding hash.
    #[must_use]
    fn check_witness(&mut self, bits: usize, witness: SC::F) -> bool {
        if bits == 0 {
            return true;
        }
        self.observe(witness);
        self.sample_bits(bits) == 0
    }

    /// For a width-16, rate-8 Poseidon2 duplex sponge over BabyBear: the permutation input of the
    /// next witness check and the rate slot the witness goes into, so a GPU can search witnesses
    /// (see [`grind_on_gpu`]). `None` for any other transcript.
    fn pow_sponge_input(&self) -> Option<([SC::F; 16], usize)> {
        None
    }

    /// For a BN254 width-3, rate-2 duplex sponge transcript over BabyBear values (packed 8 to an
    /// element): what a GPU needs to search witnesses (see [`grind_on_gpu`]). `None` for any other
    /// transcript.
    fn pow_bn254_input(&self) -> Option<Bn254PowInput> {
        None
    }

    /// Finds a proof-of-work witness `w` such that [`Self::check_witness`]`(bits, w)` holds, by
    /// brute force over the base field.
    #[instrument(name = "grind_pow", skip_all)]
    fn grind(&mut self, bits: usize) -> SC::F {
        assert!(bits < (u32::BITS as usize));
        assert!((1 << bits) < SC::F::ORDER_U64);
        // Trivial case: 0 bits mean no PoW is required and any witness is valid.
        if bits == 0 {
            return SC::F::ZERO;
        }
        if let Some(witness) = grind_on_gpu::<SC, Self>(self, bits) {
            return witness;
        }

        let witness = (0..SC::F::ORDER_U64)
            .into_par_iter()
            .map(PrimeCharacteristicRing::from_u64)
            .find_any(|witness| self.clone().check_witness(bits, *witness))
            .expect("failed to find PoW witness");
        assert!(self.check_witness(bits, witness));
        witness
    }
}

/// The state of a BN254 sponge transcript (`MultiFieldTranscript` with a width-3, rate-2 sponge
/// over BabyBear values packed 8 to an element) at the start of a proof-of-work check: the witness
/// is observed after `pending`, packed into the element at `slot`, and the next sample is element 1
/// of one permutation of the state with that element replaced, reduced modulo the BabyBear prime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bn254PowInput {
    /// Canonical value of each sponge element, as 8 little-endian 32-bit limbs.
    pub state: [[u32; 8]; 3],
    /// The absorb slot of the packed element, below 2.
    pub slot: usize,
    /// Canonical BabyBear values observed since the last absorbed element (fewer than 8); the
    /// witness is packed after them.
    pub pending: Vec<u32>,
}

/// Searches a proof-of-work witness on the GPU (openvm-metal) for a transcript that exposes its
/// permutation input through [`FiatShamirTranscript::pow_sponge_input`] or
/// [`FiatShamirTranscript::pow_bn254_input`]. The witness is the smallest one and is checked with
/// [`FiatShamirTranscript::check_witness`] on a copy of the transcript; only then does
/// `transcript` advance past it. `None` leaves `transcript` untouched and means the caller grinds
/// on the CPU: Metal is off, the transcript is not a BabyBear or BN254 Poseidon2 sponge, `bits`
/// is too small for the GPU, or the GPU failed or found a witness the transcript rejects.
pub fn grind_on_gpu<SC, T>(transcript: &mut T, bits: usize) -> Option<SC::F>
where
    SC: StarkProtocolConfig,
    T: FiatShamirTranscript<SC>,
{
    let witness = if let Some((state, slot)) = transcript.pow_sponge_input() {
        crate::prover::metal::grind_babybear(&state, slot, bits)?
    } else {
        let input = transcript.pow_bn254_input()?;
        let witness = crate::prover::metal::grind_bn254(&input, bits)?;
        SC::F::from_u64(u64::from(witness))
    };
    let mut probe = transcript.clone();
    if !probe.check_witness(bits, witness) {
        tracing::warn!("openvm-metal: the GPU proof-of-work witness is rejected, using the CPU");
        return None;
    }
    if crate::prover::metal::check_enabled() {
        // OPENVM_METAL_CHECK=1: no smaller witness is accepted.
        let w = witness.as_canonical_u64();
        assert!(
            (0..w).into_par_iter().all(|x| {
                !transcript
                    .clone()
                    .check_witness(bits, PrimeCharacteristicRing::from_u64(x))
            }),
            "openvm-metal: the GPU proof-of-work witness is not the smallest"
        );
    }
    *transcript = probe;
    Some(witness)
}

pub trait TranscriptHistory {
    type F;
    type State;

    fn len(&self) -> usize;
    fn into_log(self) -> TranscriptLog<Self::F, Self::State>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Log of transcript history
#[derive(Clone, Debug)]
pub struct TranscriptLog<F, State> {
    /// Every sampled or observed value F
    values: Vec<F>,
    /// True iff values[tidx] was a sampled value
    is_sample: Vec<bool>,
    /// Sponge state after every permutation; note that not all implementations of
    /// TranscriptHistory will define this
    perm_results: Vec<State>,
}

impl<F, State> Default for TranscriptLog<F, State> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            is_sample: Vec::new(),
            perm_results: Vec::new(),
        }
    }
}

impl<F: Clone, State> TranscriptLog<F, State> {
    pub fn new(values: Vec<F>, is_sample: Vec<bool>) -> Self {
        debug_assert_eq!(values.len(), is_sample.len());
        Self {
            values,
            is_sample,
            perm_results: vec![],
        }
    }

    pub fn values(&self) -> &[F] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [F] {
        &mut self.values
    }

    pub fn samples(&self) -> &[bool] {
        &self.is_sample
    }

    pub fn samples_mut(&mut self) -> &mut [bool] {
        &mut self.is_sample
    }

    pub fn push_observe(&mut self, value: F) {
        self.values.push(value);
        self.is_sample.push(false);
    }

    pub fn push_sample(&mut self, value: F) {
        self.values.push(value);
        self.is_sample.push(true);
    }

    pub fn push_perm_result(&mut self, state: State) {
        self.perm_results.push(state);
    }

    pub fn extend_observe(&mut self, values: &[F]) {
        self.values.extend_from_slice(values);
        self.is_sample
            .extend(core::iter::repeat_n(false, values.len()));
    }

    pub fn extend_sample(&mut self, values: &[F]) {
        self.values.extend_from_slice(values);
        self.is_sample
            .extend(core::iter::repeat_n(true, values.len()));
    }

    pub fn extend_with_flags(&mut self, values: &[F], sample_flags: &[bool]) {
        debug_assert_eq!(values.len(), sample_flags.len());
        self.values.extend_from_slice(values);
        self.is_sample.extend(sample_flags.iter().copied());
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn into_parts(self) -> (Vec<F>, Vec<bool>) {
        (self.values, self.is_sample)
    }

    pub fn perm_results(&self) -> &Vec<State> {
        &self.perm_results
    }
}

impl<F, State> Deref for TranscriptLog<F, State> {
    type Target = [F];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

/// Read-only transcript that replays a recorded log.
#[derive(Clone, Debug)]
pub struct ReadOnlyTranscript<'a, F, State> {
    log: &'a TranscriptLog<F, State>,
    position: usize,
}

impl<'a, F, State> ReadOnlyTranscript<'a, F, State> {
    pub fn new(log: &'a TranscriptLog<F, State>, start_idx: usize) -> Self {
        debug_assert!(start_idx <= log.len(), "start index out of bounds");
        Self {
            log,
            position: start_idx,
        }
    }
}

impl<SC, F, const WIDTH: usize, const RATE: usize> FiatShamirTranscript<SC>
    for ReadOnlyTranscript<'_, F, [F; WIDTH]>
where
    F: PrimeField,
    SC: StarkProtocolConfig<F = F, Digest = [F; RATE]>,
{
    #[inline]
    fn observe(&mut self, value: F) {
        debug_assert!(
            !self.log.samples()[self.position],
            "expected observe at {}",
            self.position
        );
        debug_assert_eq!(
            self.log.values()[self.position],
            value,
            "value mismatch at {}",
            self.position
        );
        self.position += 1;
    }

    #[inline]
    fn sample(&mut self) -> F {
        debug_assert!(
            self.log.samples()[self.position],
            "expected sample at {}",
            self.position
        );
        let value = self.log.values()[self.position];
        self.position += 1;
        value
    }

    fn observe_commit(&mut self, digest: [F; RATE]) {
        for x in digest {
            FiatShamirTranscript::<SC>::observe(self, x);
        }
    }
}

impl<F, State> TranscriptHistory for ReadOnlyTranscript<'_, F, State>
where
    F: Clone,
    State: Clone,
{
    type F = F;
    type State = State;

    fn len(&self) -> usize {
        self.position
    }

    fn into_log(self) -> TranscriptLog<F, State> {
        self.log.clone()
    }
}
