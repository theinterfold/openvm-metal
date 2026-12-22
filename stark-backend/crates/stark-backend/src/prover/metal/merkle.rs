//! Poseidon2 Merkle trees on the GPU, bit-identical to the CPU backend's
//! `hash_rows_packed_babybear` + `build_digest_layers` (BabyBear Poseidon2 digests) and to its
//! generic hasher with the BN254 Poseidon2 `MerkleHasher` (digests of one BN254 element).

use std::{
    any::TypeId,
    marker::PhantomData,
    sync::{Arc, LazyLock, OnceLock},
};

use openvm_metal_common::{
    bytes_of, Arg, Batch, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::{
    BabyBear, BABYBEAR_RC16_EXTERNAL_FINAL, BABYBEAR_RC16_EXTERNAL_INITIAL, BABYBEAR_RC16_INTERNAL,
};
use p3_bn254::Bn254;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{
    fallback, injected_failure,
    store::{DigestLayers, PcsStore},
    word, FailPoint, GpuHasher, HashKind, Path, MERKLE_GPU,
};
use crate::hasher::{Bn254Poseidon2Params, Bn254Poseidon2Rounds, MerkleHasher};

const DIGEST_BYTES: usize = 32;
/// Rows wider than this go to the CPU; it keeps the shader's `start + 8` far from u32 overflow.
const MAX_WIDTH: usize = 1 << 20;
/// p2_compress_layer computes digest indices up to `height` in 32-bit integers.
const MAX_HEIGHT: usize = 1 << 31;

/// Mirrors `P2Consts` in poseidon2.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct P2Consts {
    rc_initial: [[u32; 16]; 4],
    rc_internal: [u32; 13],
    rc_terminal: [[u32; 16]; 4],
    diag: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HashRowsParams {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompressParams {
    n: u32,
    qs: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for P2Consts {}
unsafe impl Pod for HashRowsParams {}
unsafe impl Pod for CompressParams {}
const _: () = assert!(std::mem::size_of::<P2Consts>() == 4 * (64 + 13 + 64 + 16));

/// Mirrors `Bn254W3Consts` and `Bn254W2Consts` in poseidon2_bn254.metal: the round constants of
/// the width-3 (rows) and width-2 (compression) permutations, 8 words per element.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Bn254W3Consts {
    rc: [u32; 8 * (12 + 56 + 12)],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bn254W2Consts {
    rc: [u32; 8 * (6 + 50 + 6)],
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for Bn254W3Consts {}
unsafe impl Pod for Bn254W2Consts {}

impl Bn254W3Consts {
    /// `None` when `rounds` are not those of the width-3 permutation (4 + 56 + 4 rounds).
    pub(super) fn new(rounds: &Bn254Poseidon2Rounds) -> Option<Self> {
        let mut c = Self { rc: [0; 640] };
        flatten_rounds(rounds, 4, 3, &mut c.rc)?;
        Some(c)
    }
}

/// The constants of a BN254 hasher in the form the kernels read.
pub(super) struct Bn254Consts {
    w3: Bn254W3Consts,
    w2: Bn254W2Consts,
}

/// `rounds` flattened (initial, internal, terminal) into `out`, or `None` if its external rounds
/// are not `half_f` rounds of `width` elements.
fn flatten_rounds(
    rounds: &Bn254Poseidon2Rounds,
    half_f: usize,
    width: usize,
    out: &mut [u32],
) -> Option<()> {
    let all: Vec<&[u32; 8]> = rounds
        .initial
        .iter()
        .chain(&rounds.internal)
        .chain(&rounds.terminal)
        .collect();
    (rounds.initial.len() == half_f * width
        && rounds.terminal.len() == half_f * width
        && all.len() * 8 == out.len())
    .then(|| {
        for (dst, src) in out.chunks_exact_mut(8).zip(all) {
            dst.copy_from_slice(src);
        }
    })
}

impl Bn254Consts {
    /// `None` when the constants are not those of the width-3 (4 + 56 + 4 rounds) and width-2
    /// (3 + 50 + 3 rounds) permutations.
    fn new(params: &Bn254Poseidon2Params) -> Option<Self> {
        let mut c = Self {
            w3: Bn254W3Consts { rc: [0; 640] },
            w2: Bn254W2Consts { rc: [0; 496] },
        };
        flatten_rounds(&params.width3, 4, 3, &mut c.w3.rc)?;
        flatten_rounds(&params.width2, 3, 2, &mut c.w2.rc)?;
        Some(c)
    }
}

/// Which hash a GPU tree uses.
#[derive(Clone)]
pub(super) enum Hash {
    BabyBear,
    Bn254(Arc<Bn254Consts>),
}

/// The hash `gpu` names, or `None` if the kernels cannot run it.
fn hash_of(kind: HashKind<'_>) -> Option<Hash> {
    match kind {
        HashKind::BabyBear => Some(Hash::BabyBear),
        HashKind::Bn254(params) => Bn254Consts::new(params).map(|c| Hash::Bn254(Arc::new(c))),
    }
}

/// The GPU hash of `hasher`'s Merkle trees: BabyBear values hashed with the default BabyBear
/// Poseidon2 (digests `[BabyBear; 8]`), or with BN254 Poseidon2 (digests `[Bn254; 1]`) when the
/// hasher declares its constants ([`MerkleHasher::bn254_poseidon2`]) and
/// `OPENVM_METAL_BN254_HASH` is not `0`. `None`: the CPU hashes.
pub(super) fn gpu_hasher<H: MerkleHasher>(hasher: &H) -> Option<GpuHasher<'_, H::Digest>> {
    if TypeId::of::<H::F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let of = |kind| {
        Some(GpuHasher {
            kind,
            _digest: PhantomData,
        })
    };
    if TypeId::of::<H::Digest>() == TypeId::of::<[BabyBear; 8]>() {
        return of(HashKind::BabyBear);
    }
    static BN254: LazyLock<bool> =
        LazyLock::new(|| std::env::var("OPENVM_METAL_BN254_HASH").map_or(true, |v| v != "0"));
    let kind = HashKind::Bn254(hasher.bn254_poseidon2()?);
    if !*BN254 || TypeId::of::<H::Digest>() != TypeId::of::<[Bn254; 1]>() {
        return None;
    }
    hash_of(kind)?;
    of(kind)
}

/// Plonky3's `default_babybear_poseidon2_16` constants, in the form the kernels read.
fn consts() -> &'static P2Consts {
    static CONSTS: OnceLock<P2Consts> = OnceLock::new();
    CONSTS.get_or_init(|| {
        let rounds = |rc: &[[BabyBear; 16]; 4]| rc.map(|round| round.map(word));
        // The internal layer is s -> sum(s) + diag * s; see `internal_layer_mat_mul` for
        // BabyBear width 16 in p3-baby-bear (diag[0] = -2 comes from its separate state[0] step).
        let inv2 = BabyBear::TWO.inverse();
        let half = |k: u64| inv2.exp_u64(k);
        let n = BabyBear::from_u32;
        let diag = [
            -n(2),
            n(1),
            n(2),
            half(1),
            n(3),
            n(4),
            -half(1),
            -n(3),
            -n(4),
            half(8),
            half(2),
            half(3),
            half(27),
            -half(8),
            -half(4),
            -half(27),
        ];
        P2Consts {
            rc_initial: rounds(&BABYBEAR_RC16_EXTERNAL_INITIAL),
            rc_internal: BABYBEAR_RC16_INTERNAL.map(word),
            rc_terminal: rounds(&BABYBEAR_RC16_EXTERNAL_FINAL),
            diag: diag.map(word),
        }
    })
}

/// Whether the Merkle trees of `hasher` large enough for the GPU are built there.
pub(super) fn available<H: MerkleHasher>(hasher: &H) -> bool {
    gpu_hasher(hasher).is_some() && openvm_metal_common::context().is_some()
}

/// Byte sizes of one GPU Merkle tree; see [`plan`].
pub(super) struct MerklePlan<D> {
    hash: Hash,
    rows_bytes: usize,
    /// Layers below the query-stride layer (they only feed the layers above) and the others.
    scratch_bytes: usize,
    kept_bytes: usize,
    log_rpq: usize,
    /// The digest type of the tree, from the [`GpuHasher`] it was planned for.
    _digest: PhantomData<fn() -> D>,
}

/// The GPU tree handles rows of 1 to 2^20 BabyBear values, a power-of-two height from
/// `min_gpu_len` to 2^31, and a power-of-two `rows_per_query` up to the height, with every buffer
/// within the device limit. Anything else runs the CPU code.
pub(super) fn plan<D>(
    ctx: &MetalContext,
    gpu: GpuHasher<'_, D>,
    vals_len: usize,
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<MerklePlan<D>> {
    let hash = hash_of(gpu.kind)?;
    if height < ctx.min_gpu_len.max(2)
        || height > MAX_HEIGHT
        || !height.is_power_of_two()
        || !rows_per_query.is_power_of_two()
        || rows_per_query > height
        || !(1..=MAX_WIDTH).contains(&width)
        || width.checked_mul(height) != Some(vals_len)
    {
        return None;
    }
    // Layer k has height >> k digests, back to back: the first log_rpq layers in the scratch
    // buffer, the rest in the buffer the tree keeps.
    let log_rpq = log2_strict_usize(rows_per_query);
    let layer_digests = |lo: usize, hi: usize| (lo..hi).map(|k| height >> k).sum::<usize>();
    let log_height = log2_strict_usize(height);
    let plan = MerklePlan {
        hash,
        rows_bytes: vals_len.checked_mul(4)?,
        scratch_bytes: layer_digests(0, log_rpq).checked_mul(DIGEST_BYTES)?,
        kept_bytes: layer_digests(log_rpq, log_height + 1).checked_mul(DIGEST_BYTES)?,
        log_rpq,
        _digest: PhantomData,
    };
    let max = ctx.max_buffer_len();
    (plan.rows_bytes <= max && plan.scratch_bytes <= max && plan.kept_bytes <= max).then_some(plan)
}

pub(super) fn merkle_layers<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: GpuHasher<'_, D>,
    vals: &[F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<Vec<Vec<D>>> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    let plan = plan(ctx, gpu, vals.len(), width, height, rows_per_query)?;
    match gpu_layers(ctx, &plan, vals, width, height, rows_per_query) {
        Ok(layers) => {
            MERKLE_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(layers)
        }
        Err(e) => {
            fallback(Path::Merkle, "Merkle tree", &e);
            None
        }
    }
}

fn gpu_layers<F: Copy + Send + Sync + 'static, D: Copy>(
    ctx: &'static MetalContext,
    plan: &MerklePlan<D>,
    vals: &[F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Result<Vec<Vec<D>>, MetalError> {
    let _span = info_span!("merkle_metal", width, height, rows_per_query).entered();
    // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
    let words = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u32>(), vals.len()) };
    let rows = ctx.buffer_view(words)?;
    let tree = encode_tree(ctx, plan, &rows, width, height, rows_per_query)?;
    // The staging copy of the rows (if any) goes back to the pool before the host layers are made.
    drop(rows);
    injected_failure(FailPoint::Merkle)?;
    check_hash(&plan.hash)?;
    Ok(tree.layers())
}

/// The buffers of one GPU tree: digest layer `k` (`height >> k` digests) at a digest offset in
/// `scratch` for `k < log_rpq`, else in `kept`.
pub(super) struct TreeBufs<D> {
    hash: Hash,
    scratch: PooledBuffer,
    kept: PooledBuffer,
    /// `(offset, digests)` of every layer in its buffer.
    offsets: Vec<(usize, usize)>,
    log_rpq: usize,
    _digest: PhantomData<fn() -> D>,
}

impl<D> TreeBufs<D> {
    fn layer(&self, k: usize) -> (&PooledBuffer, usize, usize) {
        let (offset, n) = self.offsets[k];
        let buf = if k < self.log_rpq {
            &self.scratch
        } else {
            &self.kept
        };
        (buf, offset, n)
    }
}

/// The digest layers of a finished GPU tree, from the layer after the `rows_per_query`
/// compressions to the root, in one pooled buffer.
pub(super) struct GpuTree<D> {
    kept: PooledBuffer,
    offsets: Vec<(usize, usize)>,
    _digest: PhantomData<fn() -> D>,
}

impl<D: Copy> GpuTree<D> {
    /// The layers as host copies.
    pub(super) fn layers(&self) -> Vec<Vec<D>> {
        // SAFETY: the GPU work finished and wrote every digest. The tree was planned for a
        // `GpuHasher<D>`, which exists only for the digest type its kernels write.
        let all = unsafe { self.kept.as_slice::<D>() };
        self.offsets
            .iter()
            .map(|&(offset, n)| all[offset..offset + n].to_vec())
            .collect()
    }

    /// The layers, left in their pooled buffer.
    pub(super) fn into_layers(self) -> DigestLayers<D> {
        let len = self.offsets.last().map_or(0, |&(o, n)| o + n);
        // SAFETY: as in `layers`; the first `len` digests were written and the spans are inside.
        unsafe { DigestLayers::from_parts(PcsStore::from_pooled(self.kept, len), self.offsets) }
    }
}

/// Fails when a test asked the GPU hashing of BN254 trees to fail (after the GPU wrote).
fn check_hash(hash: &Hash) -> Result<(), MetalError> {
    match hash {
        Hash::BabyBear => Ok(()),
        Hash::Bn254(_) => injected_failure(FailPoint::Bn254Hash),
    }
}

/// [`check_hash`] for the tree in `bufs`.
pub(super) fn check_tree<D>(bufs: &TreeBufs<D>) -> Result<(), MetalError> {
    check_hash(&bufs.hash)
}

/// The buffers for a tree of `height` rows; see [`TreeBufs`].
pub(super) fn tree_bufs<D>(
    ctx: &'static MetalContext,
    plan: &MerklePlan<D>,
    height: usize,
) -> Result<TreeBufs<D>, MetalError> {
    let log_height = log2_strict_usize(height);
    let mut offsets = Vec::with_capacity(log_height + 1);
    let (mut scratch_at, mut kept_at) = (0, 0);
    for k in 0..=log_height {
        let n = height >> k;
        let at = if k < plan.log_rpq {
            &mut scratch_at
        } else {
            &mut kept_at
        };
        offsets.push((*at, n));
        *at += n;
    }
    Ok(TreeBufs {
        hash: plan.hash.clone(),
        scratch: ctx.pooled(plan.scratch_bytes)?,
        kept: ctx.pooled(plan.kept_bytes)?,
        offsets,
        log_rpq: plan.log_rpq,
        _digest: PhantomData,
    })
}

/// Records the hashing of the `height` rows of `width` words in `rows` and every layer's
/// compression into `batch`. `plan` must come from [`plan`] for the same sizes.
pub(super) fn encode_tree_in<'b, D>(
    batch: &mut Batch<'_, 'b>,
    bufs: &'b TreeBufs<D>,
    rows: &'b MetalBuffer,
    width: usize,
    height: usize,
    rows_per_query: usize,
) {
    let log_height = log2_strict_usize(height);
    let query_stride = height / rows_per_query;
    let (rows_kernel, rows_consts, layer_kernel, layer_consts): (_, &[u8], _, &[u8]) =
        match &bufs.hash {
            Hash::BabyBear => (
                "p2_hash_rows",
                bytes_of(consts()),
                "p2_compress_layer",
                bytes_of(consts()),
            ),
            Hash::Bn254(c) => (
                "bn254_hash_rows",
                bytes_of(&c.w3),
                "bn254_compress_layer",
                bytes_of(&c.w2),
            ),
        };
    let prm = HashRowsParams {
        width: width as u32,
        height: height as u32,
    };
    let (leaves, leaves_at, _) = bufs.layer(0);
    // SAFETY: `rows` holds height * width words (the caller's contract) and layer 0 has room for
    // `height` digests; the kernel only reads `rows`.
    unsafe {
        batch.dispatch(
            rows_kernel,
            &[
                Arg::Buf(rows, 0),
                Arg::Buf(leaves, leaves_at * DIGEST_BYTES),
                Arg::Bytes(rows_consts),
                Arg::Bytes(bytes_of(&prm)),
            ],
            height,
        )
    };
    for k in 0..log_height {
        let (src, src_at, n) = bufs.layer(k);
        let (dst, dst_at, _) = bufs.layer(k + 1);
        let prm = CompressParams {
            n: (n / 2) as u32,
            qs: if k < bufs.log_rpq {
                query_stride as u32
            } else {
                1
            },
        };
        // SAFETY: layer k reads its n digests and writes the n / 2 of layer k + 1, which are
        // other digests (each layer has its own range of its buffer).
        unsafe {
            batch.dispatch(
                layer_kernel,
                &[
                    Arg::Buf(src, src_at * DIGEST_BYTES),
                    Arg::Buf(dst, dst_at * DIGEST_BYTES),
                    Arg::Bytes(layer_consts),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                n / 2,
            )
        };
    }
}

/// The tree layers that stay, after the GPU work finished; the scratch layers go back to the pool.
pub(super) fn finish_tree<D>(bufs: TreeBufs<D>) -> GpuTree<D> {
    let TreeBufs {
        kept,
        offsets,
        log_rpq,
        ..
    } = bufs;
    GpuTree {
        kept,
        offsets: offsets[log_rpq..].to_vec(),
        _digest: PhantomData,
    }
}

/// Hashes the `height` rows of `width` words in `rows` and builds every layer on the GPU.
/// `plan` must come from [`plan`] for the same sizes.
pub(super) fn encode_tree<D>(
    ctx: &'static MetalContext,
    plan: &MerklePlan<D>,
    rows: &MetalBuffer,
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Result<GpuTree<D>, MetalError> {
    assert!(
        rows.len() >= plan.rows_bytes,
        "openvm-metal: Merkle rows buffer too small"
    );
    let bufs = tree_bufs(ctx, plan, height)?;
    ctx.run(|batch| encode_tree_in(batch, &bufs, rows, width, height, rows_per_query))?;
    Ok(finish_tree(bufs))
}

pub(super) fn permute<F: Copy + Send + Sync + 'static>(states: &mut [[F; 16]]) -> Option<()> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() || states.is_empty() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    // p2_permute_test indexes words as 16 * gid + i in 32 bits.
    if states.len() > 1 << 28 {
        return None;
    }
    let n = states.len() as u32;
    let buf = ctx.buffer(std::mem::size_of_val(states)).ok()?;
    // SAFETY: plain u32 words; no GPU work is pending.
    unsafe { buf.as_mut_slice::<[F; 16]>() }.copy_from_slice(states);
    ctx.run(|batch| {
        // SAFETY: one thread per 16-word state in `buf`.
        unsafe {
            batch.dispatch(
                "p2_permute_test",
                &[
                    Arg::Buf(&buf, 0),
                    Arg::Bytes(bytes_of(consts())),
                    Arg::Bytes(bytes_of(&n)),
                ],
                states.len(),
            )
        };
    })
    .ok()?;
    // SAFETY: the GPU work finished.
    states.copy_from_slice(unsafe { buf.as_slice::<[F; 16]>() });
    Some(())
}

/// Permutes each state (`width` BN254 elements of 8 words each) with the GPU BN254 Poseidon2 of
/// `params`: width 3 or 2. `None` when Metal is off or the constants do not fit the kernels.
pub(super) fn bn254_permute(
    params: &Bn254Poseidon2Params,
    width: usize,
    states: &mut [u32],
) -> Option<()> {
    let words = width * 8;
    if !matches!(width, 2 | 3) || states.is_empty() || states.len() % words != 0 {
        return None;
    }
    let n = states.len() / words;
    if n > 1 << 24 {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    let c = Bn254Consts::new(params)?;
    let buf = ctx.buffer(states.len() * 4).ok()?;
    // SAFETY: plain u32 words; no GPU work is pending.
    unsafe { buf.as_mut_slice::<u32>() }.copy_from_slice(states);
    let (kernel, consts) = if width == 3 {
        ("bn254_permute3_test", bytes_of(&c.w3))
    } else {
        ("bn254_permute2_test", bytes_of(&c.w2))
    };
    let n32 = n as u32;
    ctx.run(|batch| {
        // SAFETY: one thread per state of `words` words in `buf`.
        unsafe {
            batch.dispatch(
                kernel,
                &[
                    Arg::Buf(&buf, 0),
                    Arg::Bytes(consts),
                    Arg::Bytes(bytes_of(&n32)),
                ],
                n,
            )
        };
    })
    .ok()?;
    // SAFETY: the GPU work finished.
    states.copy_from_slice(unsafe { buf.as_slice::<u32>() });
    Some(())
}
