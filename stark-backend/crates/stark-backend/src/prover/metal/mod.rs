//! openvm-metal: GPU entry points for the CPU backend, and the counters and switches around them.
//!
//! The GPU code builds only with the `metal` feature on macOS. Everywhere else these functions
//! return `None` and the CPU code runs.

#[cfg(all(feature = "metal", target_os = "macos"))]
mod gkr_input;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod grind;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod merkle;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod ntt;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod stack;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod stacked;
mod store;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod whir;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod zerocheck;

#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// True when this build has the `metal-test-hooks` feature (injected failures and the
/// `OPENVM_METAL_FAULT` proof corruption). A prover that makes real proofs must refuse to run then.
pub const TEST_HOOKS: bool = cfg!(feature = "metal-test-hooks");

pub use store::{DigestLayers, PcsStore};

use crate::hasher::{Bn254Poseidon2Params, MerkleHasher};

/// The hash the GPU builds Merkle trees with, bit for bit the CPU hasher's, and `D`, the digest
/// type its trees hold. A value exists only for a `D` whose memory layout the kernels write, so
/// the GPU steps can hand out their digests as `D`: [`GpuHasher::baby_bear`] makes `[BabyBear;
/// 8]`, and [`gpu_hasher`] checks a configuration's digest type.
#[derive(Debug)]
pub struct GpuHasher<'a, D> {
    kind: HashKind<'a>,
    _digest: std::marker::PhantomData<fn() -> D>,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
enum HashKind<'a> {
    /// Rows are hashed by the default BabyBear Poseidon2 (width 16) sponge `PaddingFreeSponge<16,
    /// 8, 8>` and nodes by `TruncatedPermutation<2, 8, 16>`; digests are `[BabyBear; 8]`.
    BabyBear,
    /// Rows are hashed by `MultiFieldHasher`: BabyBear values packed 8 to a BN254 element at 31
    /// bits each, absorbed two elements (16 values) at a time by the width-3 permutation; nodes by
    /// the width-2 `TruncatedPermutation`. Digests are `[Bn254; 1]`.
    Bn254(&'a Bn254Poseidon2Params),
}

impl<D> Clone for GpuHasher<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for GpuHasher<'_, D> {}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl GpuHasher<'static, [p3_baby_bear::BabyBear; 8]> {
    /// The default BabyBear Poseidon2.
    pub fn baby_bear() -> Self {
        Self {
            kind: HashKind::BabyBear,
            _digest: std::marker::PhantomData,
        }
    }
}

/// The GPU hash that equals `hasher`, if there is one. BabyBear values with `[BabyBear; 8]`
/// digests use the default BabyBear Poseidon2; a hasher that declares BN254 Poseidon2 constants
/// ([`MerkleHasher::bn254_poseidon2`]) uses those unless `OPENVM_METAL_BN254_HASH=0`. `None`: the
/// CPU hashes (the RS encodings and WHIR codewords can still run on the GPU).
pub fn gpu_hasher<H: MerkleHasher>(hasher: &H) -> Option<GpuHasher<'_, H::Digest>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        merkle::gpu_hasher(hasher)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = hasher;
        None
    }
}

/// A codeword (row-major values) that the GPU made, and its Merkle digest layers from the
/// query-stride layer up, as the CPU backend's tree holds them, when the GPU hashed it (else the
/// caller hashes the codeword). Both stay in pooled Metal buffers.
pub struct Committed<V, D> {
    pub rows: PcsStore<V>,
    pub layers: Option<DigestLayers<D>>,
}

/// How often each GPU path ran, and how often a Metal failure sent it back to the CPU code.
/// Inputs that are simply not for the GPU (too small, other fields) count as neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalStats {
    pub gkr_gpu: u64,
    pub gkr_fallback: u64,
    /// Traces whose LogUp GKR input fractions the GPU wrote, and Metal failures there (each
    /// sends one trace, or the padding, back to the CPU).
    pub gkr_input_gpu: u64,
    pub gkr_input_fallback: u64,
    pub merkle_gpu: u64,
    pub merkle_fallback: u64,
    /// RS encodings and WHIR `g` codewords (each with its Merkle tree, also counted in
    /// `merkle_gpu`).
    pub ntt_gpu: u64,
    pub ntt_fallback: u64,
    /// WHIR batched MLE conversions and `w_evals` accumulations.
    pub whir_gpu: u64,
    pub whir_fallback: u64,
    /// Passes of the stacked opening reduction over a stacked matrix (round 0, the height
    /// groups, the trace values), and Metal failures there.
    pub stacked_gpu: u64,
    pub stacked_fallback: u64,
    /// Traces whose PLE fold and MLE folds the GPU did, and Metal failures there (each sends all
    /// GPU traces back to the CPU).
    pub zerocheck_gpu: u64,
    pub zerocheck_fallback: u64,
    /// Proof-of-work grinds the GPU searched, and Metal failures there.
    pub grind_gpu: u64,
    pub grind_fallback: u64,
    /// Traces whose round 0 the GPU did.
    pub zerocheck_round0_gpu: u64,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static GKR_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static GKR_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static GKR_INPUT_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static GKR_INPUT_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static MERKLE_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static MERKLE_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static NTT_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static NTT_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static WHIR_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static WHIR_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static STACKED_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static STACKED_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static ZEROCHECK_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static ZEROCHECK_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static GRIND_GPU: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
static GRIND_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) static ZEROCHECK_ROUND0_GPU: AtomicU64 = AtomicU64::new(0);

impl MetalStats {
    /// Steps the GPU ran, of every kind.
    pub fn gpu_steps(&self) -> u64 {
        self.gkr_gpu
            + self.gkr_input_gpu
            + self.merkle_gpu
            + self.ntt_gpu
            + self.whir_gpu
            + self.stacked_gpu
            + self.zerocheck_gpu
            + self.grind_gpu
            + self.zerocheck_round0_gpu
    }

    /// Steps the CPU ran because Metal failed, of every kind.
    pub fn fallbacks(&self) -> u64 {
        self.gkr_fallback
            + self.gkr_input_fallback
            + self.merkle_fallback
            + self.ntt_fallback
            + self.whir_fallback
            + self.stacked_fallback
            + self.zerocheck_fallback
            + self.grind_fallback
    }
}

/// The counters since the process started; all zero without Metal.
pub fn stats() -> MetalStats {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        MetalStats {
            gkr_gpu: GKR_GPU.load(Relaxed),
            gkr_fallback: GKR_FALLBACK.load(Relaxed),
            gkr_input_gpu: GKR_INPUT_GPU.load(Relaxed),
            gkr_input_fallback: GKR_INPUT_FALLBACK.load(Relaxed),
            merkle_gpu: MERKLE_GPU.load(Relaxed),
            merkle_fallback: MERKLE_FALLBACK.load(Relaxed),
            ntt_gpu: NTT_GPU.load(Relaxed),
            ntt_fallback: NTT_FALLBACK.load(Relaxed),
            whir_gpu: WHIR_GPU.load(Relaxed),
            whir_fallback: WHIR_FALLBACK.load(Relaxed),
            stacked_gpu: STACKED_GPU.load(Relaxed),
            stacked_fallback: STACKED_FALLBACK.load(Relaxed),
            zerocheck_gpu: ZEROCHECK_GPU.load(Relaxed),
            zerocheck_fallback: ZEROCHECK_FALLBACK.load(Relaxed),
            grind_gpu: GRIND_GPU.load(Relaxed),
            grind_fallback: GRIND_FALLBACK.load(Relaxed),
            zerocheck_round0_gpu: ZEROCHECK_ROUND0_GPU.load(Relaxed),
        }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        MetalStats::default()
    }
}

/// The GPU path a failure belongs to, for [`MetalStats`].
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Path {
    Gkr,
    GkrInput,
    Merkle,
    Ntt,
    Whir,
    Stacked,
    Zerocheck,
    Grind,
}

/// Records a Metal failure of `what` on `path`; the caller then runs the CPU code.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn fallback(path: Path, what: &str, error: &dyn std::fmt::Display) {
    tracing::warn!("openvm-metal: {what} failed on the GPU, using the CPU: {error}");
    let counter = match path {
        Path::Gkr => &GKR_FALLBACK,
        Path::GkrInput => &GKR_INPUT_FALLBACK,
        Path::Merkle => &MERKLE_FALLBACK,
        Path::Ntt => &NTT_FALLBACK,
        Path::Whir => &WHIR_FALLBACK,
        Path::Stacked => &STACKED_FALLBACK,
        Path::Zerocheck => &ZEROCHECK_FALLBACK,
        Path::Grind => &GRIND_FALLBACK,
    };
    counter.fetch_add(1, Relaxed);
}

/// The Montgomery word of a BabyBear value.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn word(x: p3_baby_bear::BabyBear) -> u32 {
    // SAFETY: BabyBear is a repr(transparent) Montgomery u32.
    unsafe { std::mem::transmute::<p3_baby_bear::BabyBear, u32>(x) }
}

/// Places where tests can make a Metal step fail (feature `metal-test-hooks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FailPoint {
    None = 0,
    /// GKR buffer setup, before the transcript is touched.
    GkrSetup = 1,
    /// The middle of a GPU GKR layer, after challenges were sampled.
    GkrMidway = 2,
    /// A GPU Merkle tree.
    Merkle = 3,
    /// The pooled GKR input buffer.
    GkrInput = 4,
    /// An RS encoding or WHIR `g` codeword (before any output is written).
    Ntt = 5,
    /// The WHIR batched MLE conversion.
    WhirMle = 6,
    /// The WHIR `w_evals` accumulation, after the GPU work and before `w_evals` is written.
    WhirW = 7,
    /// Each trace's (and the padding's) part of the LogUp GKR input, after the GPU wrote it.
    GkrInputTrace = 8,
    /// Not a failure: changes one GPU-written fraction of the LogUp GKR input, as a negative
    /// control for `OPENVM_METAL_CHECK=1`.
    GkrInputCorrupt = 9,
    /// A GKR sumcheck challenge of one, in the third round of a layer (the host cannot derive the
    /// round polynomial then).
    GkrXiOne = 10,
    /// A stacked reduction pass, after the GPU work and before its results are used.
    Stacked = 11,
    /// The trace commit's stacking and RS encoding, after the GPU wrote the stacked matrix, the
    /// codeword and the tree.
    Stack = 12,
    /// The pooled buffers of the GPU zerocheck state.
    ZerocheckSetup = 40,
    /// A GPU zerocheck fold (the PLE fold and every MLE fold), after the GPU wrote.
    ZerocheckFold = 41,
    /// Reading a GPU trace back for the CPU (the hand-off of the MLE rounds).
    ZerocheckHandoff = 42,
    /// Not a failure: changes one value of the GPU PLE fold, as a negative control for
    /// `OPENVM_METAL_CHECK=1`.
    ZerocheckCorrupt = 43,
    /// A WHIR sumcheck fold on the resident state, after the GPU wrote the folded values.
    WhirFold = 13,
    /// Only the WHIR resident sumcheck state: the evaluation form runs (the batched MLE and the
    /// `w` updates may still use the GPU).
    WhirState = 14,
    /// The proof-of-work search on the GPU.
    Grind = 15,
    /// The GPU hashing of a BN254 Merkle tree, after the GPU wrote it.
    Bn254Hash = 16,
    /// The GPU round 0 (after the GPU wrote; the CPU then computes the polynomials).
    ZerocheckRound0 = 44,
}

/// `Err` when a test asked for a failure at `point`; always `Ok` without `metal-test-hooks`.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn injected_failure(point: FailPoint) -> Result<(), openvm_metal_common::MetalError> {
    #[cfg(feature = "metal-test-hooks")]
    if test_hooks::FAIL.load(std::sync::atomic::Ordering::Relaxed) == point as u8 {
        // `set_fail_skip(n)`: the first `n` visits of the point still succeed.
        let skipped = test_hooks::SKIP.fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |n| n.checked_sub(1),
        );
        if skipped.is_err() {
            return Err(openvm_metal_common::MetalError(format!(
                "injected test failure at {point:?}"
            )));
        }
    }
    let _ = point;
    Ok(())
}

/// Test-only switches. Never enable `metal-test-hooks` in a prover that makes real proofs.
#[cfg(feature = "metal-test-hooks")]
pub mod test_hooks {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    use super::FailPoint;

    pub(super) static FAIL: AtomicU8 = AtomicU8::new(FailPoint::None as u8);
    pub(super) static SKIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// The next `n` visits of the failing point succeed; later ones fail.
    pub fn set_fail_skip(n: u64) {
        SKIP.store(n, Relaxed);
    }

    /// Makes every later Metal step at `point` fail until reset with `FailPoint::None`.
    pub fn set_fail_point(point: FailPoint) {
        FAIL.store(point as u8, Relaxed);
    }

    /// `OPENVM_METAL_FAULT=1` (exactly): corrupt each GPU GKR proof, as a negative control for
    /// `OPENVM_VERIFY_EACH=1`.
    pub fn fault_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OPENVM_METAL_FAULT").is_some_and(|v| v == "1"))
    }

    /// The GKR input compiler on one row, without the GPU: `(p, q)` of every interaction of `dag`
    /// as the `logup_input` kernel computes them for a trace of `width` columns that is not
    /// lifted. `Err`: the reason such a trace stays on the CPU.
    #[cfg(target_os = "macos")]
    pub fn logup_compiled_row<F, EF>(
        dag: &crate::air_builders::symbolic::SymbolicConstraintsDag<F>,
        width: usize,
        beta_pows: &[EF],
        alpha: EF,
        row: &[F],
    ) -> Result<Vec<(F, EF)>, &'static str>
    where
        F: p3_field::Field,
        EF: p3_field::ExtensionField<F>,
    {
        assert_eq!(row.len(), width);
        let program = super::gkr_input::compile(
            &dag.constraints.nodes,
            &dag.interactions,
            0..dag.interactions.len(),
            width,
            beta_pows,
            alpha,
        )?;
        Ok(super::gkr_input::eval_row(&program, row))
    }
}

/// Whether large GKR inputs over `EF` run on the GPU in this process. The memory model uses it.
pub fn gkr_on_gpu<EF: 'static>() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        crate::prover::logup_zerocheck::metal_gkr::available::<EF>()
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

/// One trace of a LogUp GKR input, for [`logup_gkr_input`].
pub struct LogupTrace<'a, F> {
    /// The AIR's `vk.symbolic_constraints`: its interactions and the nodes they index.
    pub dag: &'a crate::air_builders::symbolic::SymbolicConstraintsDag<F>,
    /// The common main trace, row-major: `height` rows of `width` values.
    pub main: &'a [F],
    pub width: usize,
    pub height: usize,
    /// The trace has no cached main and no preprocessed trace, so `Entry::Main { part_index: 0 }`
    /// is its common main. Only such traces may run on the GPU.
    pub gpu_eligible: bool,
}

/// The LogUp GKR input of `len` fractions with large eligible traces evaluated on the GPU.
///
/// `layout.sorted_cols` places interaction `i` of trace `t` at a slice of the input. Fraction
/// `k` of that slice is `(count(r) / (slice_len / height), alpha + beta^m (bus + 1) +
/// sum_j beta^j msg_j(r))` with `r = k mod height`; every other fraction is `(0, alpha)`. These are
/// the CPU backend's values, bit for bit. `cpu_rows(t)` must return, per row of trace `t`, each
/// interaction's `(count, denominator without alpha)` as the CPU backend evaluates them; it is
/// called for every trace the GPU does not take.
///
/// `None`: Metal is off, the GKR of this size runs on the CPU, or the pooled input could not be
/// had. Nothing was written; the caller builds the input itself.
pub fn logup_gkr_input<F, EF>(
    len: usize,
    traces: &[LogupTrace<'_, F>],
    layout: &crate::prover::stacked_pcs::StackedLayout,
    beta_pows: &[EF],
    alpha: EF,
    cpu_rows: &(dyn Fn(usize) -> Vec<Vec<(F, EF)>> + Sync),
) -> Option<crate::prover::fractional_sumcheck_gkr::GkrInputEvals<EF>>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        gkr_input::logup_gkr_input(len, traces, layout, beta_pows, alpha, cpu_rows)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (len, traces, layout, beta_pows, alpha, cpu_rows);
        None
    }
}

/// Whether large Merkle trees of `hasher` are built on the GPU in this process. The memory model
/// uses it.
pub fn merkle_on_gpu<H: MerkleHasher>(hasher: &H) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        merkle::available(hasher)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = hasher;
        false
    }
}

/// Merkle layers over `height` rows of `width` BabyBear values (row-major `vals`), as the CPU
/// backend's `build_digest_layers` returns them for the hasher `gpu` names: the layer after the `rows_per_query` strided compressions first, the
/// root layer last. `None`: run the CPU code.
pub fn merkle_layers<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: GpuHasher<'_, D>,
    vals: &[F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<Vec<Vec<D>>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        merkle::merkle_layers(gpu, vals, width, height, rows_per_query)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (gpu, vals, width, height, rows_per_query);
        None
    }
}

/// Whether large RS encodings and WHIR codewords over `F` / `EF` run on the GPU in this process.
/// The memory model uses it.
pub fn ntt_on_gpu<F: 'static, EF: 'static>() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        ntt::available::<F, EF>()
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

/// The trace commit's RS encoding on the GPU, and the Merkle tree of the codeword when `gpu` is
/// a hash the GPU runs (with `None` the caller hashes):
/// `evals` is the column-major `height x width` stacked matrix of PLE evaluations (the input of
/// `stacked_pcs::rs_code_matrix`). Returns the row-major codeword of height
/// `height << log_blowup` and the Merkle layers as [`merkle_layers`] returns them.
/// `None`: run the CPU code. `evals` is only read.
pub fn rs_commit<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_, D>>,
    evals: &[F],
    height: usize,
    width: usize,
    l_skip: usize,
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<Committed<F, D>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        ntt::rs_commit(
            gpu,
            evals,
            height,
            width,
            l_skip,
            log_blowup,
            rows_per_query,
        )
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (
            gpu,
            evals,
            height,
            width,
            l_skip,
            log_blowup,
            rows_per_query,
        );
        None
    }
}

/// A trace commit made on the GPU: see [`stack_commit`].
pub struct StackedCommit<F, D> {
    /// The column-major stacked matrix, in a pooled buffer.
    pub matrix: PcsStore<F>,
    /// The row-major RS codeword of the stacked matrix.
    pub codeword: PcsStore<F>,
    /// The Merkle digest layers from the query-stride layer to the root, if the GPU built them.
    pub layers: Option<DigestLayers<D>>,
}

/// The trace commit on the GPU: stacks `traces` (row-major values and width, in the order the
/// layout was made from) into the column-major stacked matrix `stacked_pcs::stacked_matrix` would
/// make, RS-encodes it with blowup `2^log_blowup` and builds the Merkle tree of the codeword when
/// `gpu` is a hash the GPU runs (see [`rs_commit`]). The results stay in pooled buffers. `None`:
/// run the CPU code. The traces are only read.
pub fn stack_commit<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_, D>>,
    traces: &[(&[F], usize)],
    layout: &crate::prover::stacked_pcs::StackedLayout,
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<StackedCommit<F, D>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        stack::stack_commit(gpu, traces, layout, log_blowup, rows_per_query)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (gpu, traces, layout, log_blowup, rows_per_query);
        None
    }
}

/// WHIR's `g` codeword on the GPU: the natural-order DFT of `coeffs` zero-padded to
/// `2^log_rows` values, over `two_adic_generator(log_rows)`, and its Merkle tree with one
/// extension value (4 base values) per row when `gpu` is a hash the GPU runs (see [`rs_commit`]).
/// `None`: run the CPU code.
pub fn ef4_codeword<EF: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_, D>>,
    coeffs: &[EF],
    log_rows: usize,
    rows_per_query: usize,
) -> Option<Committed<EF, D>> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        ntt::ef4_codeword(gpu, coeffs, log_rows, rows_per_query)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (gpu, coeffs, log_rows, rows_per_query);
        None
    }
}

/// WHIR's batched MLE on the GPU: `sum_j mu_powers[j] * mle_j`, where `mle_j` is
/// `Mle::coeffs_to_evals_inplace(eval_to_coeff_rs_message(l_skip, column_j))` and the columns run
/// over `mats` in order; each matrix is column-major values and its width. `None`: run the CPU
/// code. The matrices are only read.
pub fn whir_batched_mle<F, EF>(
    mats: &[(&[F], usize)],
    mu_powers: &[EF],
    l_skip: usize,
) -> Option<Vec<EF>>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        whir::batched_mle(mats, mu_powers, l_skip)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (mats, mu_powers, l_skip);
        None
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use whir::WhirState;

/// WHIR's sumcheck state on the GPU (see [`WhirState::start`]).
#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub struct WhirState<F, EF>(std::convert::Infallible, std::marker::PhantomData<(F, EF)>);

#[cfg(not(all(feature = "metal", target_os = "macos")))]
impl<F: p3_field::Field + 'static, EF: p3_field::ExtensionField<F>> WhirState<F, EF> {
    pub fn len(&self) -> usize {
        match self.0 {}
    }
    pub fn is_empty(&self) -> bool {
        match self.0 {}
    }
    pub fn f(&self) -> &[EF] {
        match self.0 {}
    }
    pub fn m(&self) -> &[EF] {
        match self.0 {}
    }
    pub fn round_evals(&self) -> [EF; 2] {
        match self.0 {}
    }
    pub fn fold(&mut self, _alpha: EF, _next: bool) -> bool {
        match self.0 {}
    }
    pub fn accumulate(&mut self, _z0: EF, _gamma: EF, _zs: &[F]) -> bool {
        match self.0 {}
    }
    pub fn into_host(self) -> (Vec<EF>, Vec<EF>) {
        match self.0 {}
    }
}

/// WHIR's sumcheck state on the GPU: `f = sum_j mu_powers[j] * eval_to_coeff_rs_message(column_j)`
/// over the columns of `mats` in order (each column-major values and its width) as multilinear
/// coefficients, `w` with moments `evals_eq_hypercube(u)`, and the first round's partial sums.
/// `None`: run the CPU code; nothing was changed.
pub fn whir_start<F, EF>(
    mats: &[(&[F], usize)],
    mu_powers: &[EF],
    u: &[EF],
    l_skip: usize,
) -> Option<WhirState<F, EF>>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        WhirState::start(mats, mu_powers, u, l_skip)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (mats, mu_powers, u, l_skip);
        None
    }
}

/// WHIR's `w_evals` update on the GPU: `w[i] += gamma * eq(z0, i) + sum_q gamma^(q + 2) *
/// eq(zs[q], i)`, with `eq(z, i) = prod_j (bit j of i ? z^(2^j) : 1 - z^(2^j))`. `w` changes only
/// when this returns `Some`.
pub fn whir_w_accumulate<F, EF>(w: &mut [EF], z0: EF, gamma: EF, zs: &[F]) -> Option<()>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        whir::w_accumulate(w, z0, gamma, zs)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (w, z0, gamma, zs);
        None
    }
}

/// One trace of the stacked opening reduction: its slice of a stacked column (`row` is its first
/// row, a multiple of `2^l_skip`) and its batching weights.
#[derive(Clone, Copy, Debug)]
pub struct StackedTrace<EF> {
    pub col: usize,
    pub row: usize,
    pub lambda_eq: EF,
    pub lambda_rot: Option<EF>,
}

/// Traces of one stacked matrix that share a height: `2^log_blocks` blocks of `2^l_skip` values
/// each. `weights` has one value per block for the passes that take it.
#[derive(Clone, Copy, Debug)]
pub struct StackedSub<'a, EF> {
    pub log_blocks: usize,
    pub weights: &'a [EF],
    pub traces: &'a [StackedTrace<EF>],
}

/// One stacked matrix (column-major, `height` rows) for the linear passes of the stacked opening
/// reduction on the GPU. Each pass takes many [`StackedSub`] and runs as one command buffer; `None`
/// from a pass means run the CPU code (not BabyBear, too small, or a Metal failure, which is
/// counted in [`MetalStats`]). The matrix is only read.
pub struct StackedGpu<'a> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    inner: stacked::Matrix<'a>,
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    _data: std::marker::PhantomData<&'a ()>,
}

impl<'a> StackedGpu<'a> {
    /// `values` is the column-major matrix. `None`: this matrix never runs on the GPU.
    pub fn new<F: p3_field::Field>(values: &'a [F], height: usize, l_skip: usize) -> Option<Self> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            if values.is_empty() {
                return None;
            }
            stacked::Matrix::new(values, height, l_skip).map(|inner| Self { inner })
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let _ = (values, height, l_skip);
            None
        }
    }

    /// Per sub, `[sum_t lambda_eq_t u_t, sum_t lambda_rot_t u_t, sum_t lambda_rot_t v_t]`, each
    /// `2^l_skip` values, with `u_t[z] = sum_x W[x] q_t[x, z]` and `v_t[z] = sum_x (W[x - 1] -
    /// W[x]) q_t[x, z]` (`x - 1` wraps inside the sub's blocks), `W = weights`. The `v` and
    /// rotation sums run over the traces with a rotation weight.
    pub fn round0<EF: p3_field::Field>(
        &self,
        subs: &[StackedSub<'_, EF>],
    ) -> Option<Vec<[Vec<EF>; 3]>> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            counted(self.inner.round0(subs), "stacked round 0")
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let _ = subs;
            None
        }
    }

    /// Per sub, `[G_eq, G_rot]` of `2^log_blocks` values each: `G_eq[x] = sum_t lambda_eq_t
    /// f_t[x]` and `G_rot[x] = sum_t lambda_rot_t f_t[x]` over the traces with a rotation weight,
    /// where `f_t[x] = sum_z cz[z] q_t[x, z]`.
    pub fn group_sums<EF: p3_field::Field>(
        &self,
        subs: &[StackedSub<'_, EF>],
        cz: &[EF],
    ) -> Option<Vec<[Vec<EF>; 2]>> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            counted(self.inner.group_sums(subs, cz), "stacked height groups")
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let _ = (subs, cz);
            None
        }
    }

    /// Per sub and trace, `sum_z cz[z] sum_x W[x] q_t[x, z]` with `W = weights`.
    pub fn trace_values<EF: p3_field::Field>(
        &self,
        subs: &[StackedSub<'_, EF>],
        cz: &[EF],
    ) -> Option<Vec<Vec<EF>>> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            counted(self.inner.trace_values(subs, cz), "stacked trace values")
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let _ = (subs, cz);
            None
        }
    }
}

/// Counts a finished GPU pass, or a failed one (the caller runs the CPU code for both `None`s).
#[cfg(all(feature = "metal", target_os = "macos"))]
fn counted<T>(result: Result<Option<T>, openvm_metal_common::MetalError>, what: &str) -> Option<T> {
    match result {
        Ok(Some(out)) => {
            STACKED_GPU.fetch_add(1, Relaxed);
            Some(out)
        }
        Ok(None) => None,
        Err(e) => {
            fallback(Path::Stacked, what, &e);
            None
        }
    }
}

/// Test hook: permutes each state (`width` BN254 elements of 8 Montgomery limbs each, width 3 or
/// 2) with the GPU BN254 Poseidon2 of `params`. `None` when Metal is off.
pub fn bn254_poseidon2_permute(
    params: &Bn254Poseidon2Params,
    width: usize,
    states: &mut [u32],
) -> Option<()> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        merkle::bn254_permute(params, width, states)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (params, width, states);
        None
    }
}

/// Test hook: permutes each state with the GPU Poseidon2. `None` when Metal is off.
pub fn poseidon2_permute<F: Copy + Send + Sync + 'static>(states: &mut [[F; 16]]) -> Option<()> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        merkle::permute(states)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = states;
        None
    }
}

/// One matrix of a trace for [`zerocheck_fold_ple`]: row-major `height x width`, folded as its
/// rotation (rows shifted by one) when `rot`.
pub struct ZcMat<'a, F> {
    pub values: &'a [F],
    pub width: usize,
    pub rot: bool,
}

/// One trace for [`zerocheck_fold_ple`]: its matrices in the order the CPU backend folds them.
pub struct ZcTrace<'a, F, EF> {
    pub mats: Vec<ZcMat<'a, F>>,
    /// Rows of every matrix, a power of two.
    pub height: usize,
    /// The trace's constraint and interaction tape, for the GPU evaluation of the MLE rounds.
    /// Without it (or when it does not fit the kernels) the trace is folded on the GPU only if
    /// the GPU evaluation is off.
    pub program: Option<GpuProgram<F, EF>>,
}

/// What fills an input register of a [`GpuProgram`].
#[derive(Clone, Copy, Debug)]
pub enum GpuInput {
    /// Column `col` of view `view` (the order of [`ZcTrace::mats`]).
    Col { view: usize, col: usize },
    /// `is_first_row` (0), `is_transition` (1) or `is_last_row` (2).
    Sel(u8),
}

/// One trace's tape for the MLE-round kernel; see `Tape::gpu_ops` in the CPU backend.
pub struct GpuProgram<F, EF> {
    /// Four words per op.
    pub ops: Vec<[u32; 4]>,
    /// Registers: the inputs, then the constants, then temporaries.
    pub n_regs: usize,
    pub inputs: Vec<GpuInput>,
    pub consts: Vec<F>,
    /// Root weights by sum (zerocheck, numerator, denominator) and group of four roots.
    pub weights: [Vec<[EF; 4]>; 3],
    /// Points `X = 1..=n_x` the kernel evaluates.
    pub n_x: usize,
}

/// The folded columns of one trace on the GPU, column-major: column `c` of the views laid end to
/// end is `values[c * num_x..(c + 1) * num_x]`.
pub struct GpuBlock<'a, EF> {
    pub values: &'a [EF],
    pub num_x: usize,
    /// Width of each view.
    pub widths: &'a [usize],
}

/// Folded traces held on the GPU between the PLE fold and the end of the MLE rounds. Not
/// constructible without Metal.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use zerocheck::ZerocheckGpu;
#[cfg(not(all(feature = "metal", target_os = "macos")))]
pub struct ZerocheckGpu<EF>(std::convert::Infallible, std::marker::PhantomData<EF>);

#[cfg(not(all(feature = "metal", target_os = "macos")))]
impl<EF: p3_field::Field + 'static> ZerocheckGpu<EF> {
    pub fn is_resident(&self, _t: usize) -> bool {
        match self.0 {}
    }
    pub fn block(&self, _t: usize) -> Option<GpuBlock<'_, EF>> {
        match self.0 {}
    }
    pub fn fold_mle(&mut self, _r: EF) -> Result<(), String> {
        match self.0 {}
    }
    pub fn release(&mut self, _t: usize) {
        match self.0 {}
    }
    pub fn eval_ready(&self) -> bool {
        match self.0 {}
    }
    pub fn defer_fold(&mut self, _r: EF) {
        match self.0 {}
    }
    pub fn eval_round(&mut self, _sels: &[[EF; 2]]) -> Result<Vec<Option<Vec<[EF; 3]>>>, String> {
        match self.0 {}
    }
    pub fn read_row_major(&self, _t: usize) -> Option<Vec<(Vec<EF>, usize)>> {
        match self.0 {}
    }
}

/// The PLE fold of the batch-constraint sumcheck on the GPU. `traces[t]` is `Some` for traces the
/// GPU may take; `weights` are the CPU code's barycentric weights of `r_0` (the scaling factor
/// included), one per row of a block. Large traces are folded into column-major pooled buffers
/// (see [`ZerocheckGpu`]); the others, and all of them without Metal, are for the CPU code.
/// `None`: nothing went to the GPU.
pub fn zerocheck_fold_ple<F, EF>(
    l_skip: usize,
    traces: &[Option<ZcTrace<'_, F, EF>>],
    weights: &[EF],
    eq_trees: &[Vec<EF>],
) -> Option<ZerocheckGpu<EF>>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        zerocheck::fold_ple(l_skip, traces, weights, eq_trees)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (l_skip, traces, weights, eq_trees);
        None
    }
}

/// Searches the smallest proof-of-work witness for a BabyBear Poseidon2 duplex sponge on the GPU.
///
/// `state` is the sponge state the next permutation starts from, with the witness going into
/// `state[slot]` (`slot < 8`, the number of values observed since the last permutation): the
/// witness is accepted when word 7 of the permuted state has `bits` zero low bits in canonical
/// form. The result is the smallest canonical witness with that property. `None` when Metal is off,
/// `F` is not BabyBear, `bits` is below the size where the GPU is faster than the CPU, or the GPU
/// failed (then counted as a fallback); the caller then grinds on the CPU. The caller must check
/// the witness through its transcript: the GPU search assumes Plonky3's default width-16
/// permutation.
pub fn grind_babybear<F: Copy + 'static>(state: &[F; 16], slot: usize, bits: usize) -> Option<F> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        grind::search(state, slot, bits)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (state, slot, bits);
        None
    }
}

/// Searches the smallest proof-of-work witness of a BN254 Poseidon2 duplex transcript (see
/// [`crate::transcript::Bn254PowInput`]) on the GPU: the witness is accepted when the sample after
/// observing it has `bits` zero low bits. The result is the smallest canonical witness with that
/// property. `None` when Metal is off, the constants were not registered
/// ([`register_bn254_transcript_perm`]), `bits` is below the size where the GPU is faster than the
/// CPU, or the GPU failed (then counted as a fallback); the caller then grinds on the CPU and
/// must check the witness through its transcript.
pub fn grind_bn254(input: &crate::transcript::Bn254PowInput, bits: usize) -> Option<u32> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        grind::search_bn254(input, bits)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (input, bits);
        None
    }
}

/// Declares the round constants of the width-3 BN254 Poseidon2 permutation behind the BN254
/// Fiat-Shamir transcripts, for [`grind_bn254`]. Call it once per process before proving, with the
/// constants of the permutation the transcripts are built on; a witness found with other
/// constants is rejected by the transcript's own check and then searched on the CPU.
pub fn register_bn254_transcript_perm(width3: &crate::hasher::Bn254Poseidon2Rounds) {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        grind::register_bn254_transcript(width3);
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = width3;
    }
}

/// What fills an input register of a [`Round0Program`] at a round-0 point.
#[derive(Clone, Copy, Debug)]
pub enum Round0Fill {
    /// The local value of transformed column `t`.
    Local(usize),
    /// Column `t` one row later.
    Rot(usize),
    /// `is_first_row` (0), `is_transition` (1) or `is_last_row` (2).
    Sel(u8),
}

/// One tape of a [`Round0Program`]: ops as in [`GpuProgram`], and the root weights by sum.
pub struct Round0Tape<EF> {
    pub ops: Vec<[u32; 4]>,
    pub n_regs: usize,
    pub weights: [Vec<[EF; 4]>; 3],
}

/// One trace's round 0 for the GPU: the columns to transform on `l_skip`-point blocks, the tapes
/// (zerocheck only, LogUp only, all sums) and the tables of the transforms, as the CPU backend's
/// `CosetMap` has them. Tables hold base-field values, flattened as `[layer][j]`, `[c][p]`,
/// `[c][z]` and `[kind][c][z * 3 + s]`.
pub struct Round0Program<F, EF> {
    pub l_skip: usize,
    pub n_cosets: usize,
    /// Distinct `(part, column)` the tape reads; `rot[t]` says whether column `t` is read at the
    /// next row too.
    pub cols: Vec<(usize, usize)>,
    pub rot: Vec<bool>,
    pub fills: Vec<Round0Fill>,
    pub consts: Vec<F>,
    pub tapes: [Option<Round0Tape<EF>>; 3],
    /// Per coset, the tape it runs.
    pub tape_of: Vec<Option<usize>>,
    pub dif_tw: Vec<F>,
    pub dit_tw: Vec<F>,
    pub twist: Vec<F>,
    pub last: Vec<F>,
    pub sel: Vec<F>,
}

/// One trace for [`zerocheck_round0`].
pub struct Round0Trace<'a, F, EF> {
    /// The trace parts, row-major, as the program's columns index them.
    pub parts: Vec<(&'a [F], usize)>,
    /// Rows of every part, a power of two.
    pub height: usize,
    /// One `eq` weight per block of `2^l_skip` rows.
    pub eq: &'a [EF],
    pub program: Round0Program<F, EF>,
}

/// Round 0 of the batch-constraint sumcheck on the GPU for every trace it can take: the sums
/// over the blocks of `eq * (tape sum)` at each point `z` of each coset `c` and for each sum
/// (zerocheck, numerator, denominator), at index `(c * 2^l_skip + z) * 3 + sum`, before the
/// constant terms. `None` per trace: run the CPU code (small or wide traces, other fields, a Metal
/// failure).
pub fn zerocheck_round0<F, EF>(traces: &[Option<Round0Trace<'_, F, EF>>]) -> Vec<Option<Vec<EF>>>
where
    F: p3_field::Field,
    EF: p3_field::ExtensionField<F>,
{
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        zerocheck::round0(traces)
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        (0..traces.len()).map(|_| None).collect()
    }
}

/// Traces below this many rows stay with the CPU zerocheck code (`OPENVM_METAL_ZEROCHECK_MIN_ROWS`
/// overrides the default of `2^14`).
pub fn zerocheck_min_rows() -> usize {
    std::env::var("OPENVM_METAL_ZEROCHECK_MIN_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 14)
}

/// The base-2 logarithm of the row count at and below which a GPU trace is handed to the CPU
/// after an MLE fold (`OPENVM_METAL_ZEROCHECK_HANDOFF_LOG`, default 7): the last rounds are too
/// small for a command buffer each.
pub fn zerocheck_handoff_log() -> usize {
    std::env::var("OPENVM_METAL_ZEROCHECK_HANDOFF_LOG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7)
}

/// `OPENVM_METAL_CHECK=1`: callers rerun the CPU code and compare (slow; for testing).
pub fn check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OPENVM_METAL_CHECK").is_some_and(|v| v != "0"))
}
