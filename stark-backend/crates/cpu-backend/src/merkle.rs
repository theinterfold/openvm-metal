//! [CpuMerkleTree] — a Merkle tree backed by a [RowMajorMatrix].
//!
//! This mirrors the interface of [`openvm_stark_backend::prover::stacked_pcs::MerkleTree`]
//! but stores its codeword matrix in row-major layout for cache-friendly row hashing
//! and contiguous row access in query answering.

use openvm_stark_backend::{
    hasher::MerkleHasher,
    prover::{
        error::StackedPcsError,
        metal::{DigestLayers, PcsStore},
        stacked_pcs::StackedLayout,
        MatrixDimensions,
    },
};
use p3_baby_bear::BabyBear;
use p3_dft::TwoAdicSubgroupDft;
use p3_field::TwoAdicField;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;
use tracing::instrument;

use crate::{
    device::eval_to_coeff_cpu,
    pcs_data::{stack_row_major, StoredMatrix},
    two_adic::DftTwiddles,
};

/// Merkle tree with row-major codeword backing.
///
/// Each leaf corresponds to a row of `backing_matrix` (or a batch of rows when
/// `rows_per_query > 1`).  The `digest_layers` are built exactly as in
/// [`MerkleTree`](openvm_stark_backend::prover::stacked_pcs::MerkleTree), so
/// proof construction and verification are identical.
#[derive(Clone, Debug)]
pub struct CpuMerkleTree<F, Digest> {
    pub(crate) backing_matrix: StoredMatrix<F>,
    pub(crate) digest_layers: DigestLayers<Digest>,
    pub(crate) rows_per_query: usize,
}

impl<F, Digest> CpuMerkleTree<F, Digest> {
    /// Construct a `CpuMerkleTree` from pre-computed parts without validation.
    ///
    /// # Safety
    ///
    /// The caller must guarantee:
    /// - `digest_layers` form a valid Merkle tree over `backing_matrix`: the leaf layer contains
    ///   correct hashes of the matrix rows and each subsequent layer contains correct compressions
    ///   of consecutive pairs from the previous layer, terminating in a single root digest.
    /// - `rows_per_query` is a power of two and does not exceed the number of leaves (i.e.,
    ///   `backing_matrix.height().next_power_of_two()`).
    /// - The leaf layer length equals `backing_matrix.height().next_power_of_two() /
    ///   rows_per_query`.
    ///
    /// Violating these invariants will produce incorrect Merkle proofs or panics
    /// in downstream query/verification code.
    pub unsafe fn from_raw_parts(
        backing_matrix: RowMajorMatrix<F>,
        digest_layers: Vec<Vec<Digest>>,
        rows_per_query: usize,
    ) -> Self
    where
        Digest: Copy,
    {
        Self {
            backing_matrix: backing_matrix.into(),
            digest_layers: DigestLayers::from_vecs(digest_layers),
            rows_per_query,
        }
    }

    /// [`Self::from_raw_parts`] with the codeword and the layers in stores (host vectors or pooled
    /// Metal buffers).
    ///
    /// # Safety
    /// As [`Self::from_raw_parts`].
    pub(crate) unsafe fn from_stores(
        backing_matrix: StoredMatrix<F>,
        digest_layers: DigestLayers<Digest>,
        rows_per_query: usize,
    ) -> Self {
        Self {
            backing_matrix,
            digest_layers,
            rows_per_query,
        }
    }

    /// Returns a reference to the row-major codeword matrix.
    pub fn backing_matrix(&self) -> &StoredMatrix<F> {
        &self.backing_matrix
    }

    /// Returns a reference to the digest layers.
    pub fn digest_layers(&self) -> &DigestLayers<Digest> {
        &self.digest_layers
    }

    /// Number of rows batched into each Merkle leaf.
    pub fn rows_per_query(&self) -> usize {
        self.rows_per_query
    }

    /// Number of distinct query indices (= number of entries in the bottom digest layer).
    pub fn query_stride(&self) -> usize {
        self.digest_layers[0].len()
    }

    /// Depth of a Merkle proof (number of sibling digests).
    pub fn proof_depth(&self) -> usize {
        self.digest_layers.len() - 1
    }
}

impl<F, Digest: Clone> CpuMerkleTree<F, Digest> {
    /// Returns the Merkle root (the single element of the topmost digest layer).
    pub fn root(&self) -> Result<Digest, StackedPcsError> {
        Ok(self
            .digest_layers
            .last()
            .ok_or(StackedPcsError::MerkleTreeNoRoot)?[0]
            .clone())
    }

    /// Returns the Merkle authentication path for the given `query_idx`.
    pub fn query_merkle_proof(&self, query_idx: usize) -> Result<Vec<Digest>, StackedPcsError> {
        let stride = self.query_stride();
        if query_idx >= stride {
            return Err(StackedPcsError::MerkleTreeQueryOutOfBounds {
                query_idx,
                query_stride: stride,
            });
        }

        let mut idx = query_idx;
        let mut proof = Vec::with_capacity(self.proof_depth());
        for layer in self.digest_layers.iter().take(self.proof_depth()) {
            let sibling = layer[idx ^ 1].clone();
            proof.push(sibling);
            idx >>= 1;
        }
        Ok(proof)
    }
}

impl<F: Copy, Digest> CpuMerkleTree<F, Digest> {
    /// Returns the opened rows for the given query index.
    ///
    /// The rows are `{ index + t * query_stride() }` for `t` in `0..rows_per_query`.
    ///
    /// Because the backing matrix is row-major, each row is a contiguous slice —
    /// no scatter-gather is needed (unlike the column-major variant).
    pub fn get_opened_rows(&self, index: usize) -> Result<Vec<Vec<F>>, StackedPcsError> {
        let query_stride = self.query_stride();
        if index >= query_stride {
            return Err(StackedPcsError::MerkleTreeOpenedRowsOutOfBounds {
                index,
                query_stride,
            });
        }

        let width = self.backing_matrix.width();
        let height = self.backing_matrix.height();
        let mut rows = Vec::with_capacity(self.rows_per_query);
        for t in 0..self.rows_per_query {
            let row_idx = t * query_stride + index;
            if row_idx < height {
                let start = row_idx * width;
                rows.push(self.backing_matrix.values[start..start + width].to_vec());
            } else {
                // Padding row for matrices whose height is not a power of two.
                rows.push(vec![]);
            }
        }
        Ok(rows)
    }
}

/// Reinterpret a `Vec<A>` as `Vec<B>` when both types have identical layout.
///
/// # Safety
/// The caller must guarantee that `A` and `B` have the same size, alignment,
/// and compatible memory representations (e.g. verified via `TypeId` checks).
pub(crate) unsafe fn reinterpret_vec<A, B>(v: Vec<A>) -> Vec<B> {
    debug_assert_eq!(std::mem::size_of::<A>(), std::mem::size_of::<B>());
    debug_assert_eq!(std::mem::align_of::<A>(), std::mem::align_of::<B>());
    let mut md = std::mem::ManuallyDrop::new(v);
    Vec::from_raw_parts(md.as_mut_ptr().cast::<B>(), md.len(), md.capacity())
}

/// Packed SIMD row hashing for BabyBear Poseidon2.
///
/// Hashes `F::Packing::WIDTH` rows simultaneously using packed field arithmetic.
/// On aarch64 NEON: 4 rows/hash, on x86 AVX2: 8 rows/hash, scalar fallback: 1 row/hash.
///
/// Constructs a fresh `PaddingFreeSponge` from `default_babybear_poseidon2_16()`,
/// which is deterministic and identical to the one in `BabyBearPoseidon2Config`.
pub(crate) fn hash_rows_packed_babybear(
    rm_vals: &[BabyBear],
    width: usize,
    codeword_height: usize,
    num_leaves: usize,
) -> Vec<[BabyBear; 8]> {
    use openvm_stark_backend::p3_symmetric::{CryptographicHasher, PaddingFreeSponge};
    use p3_baby_bear::default_babybear_poseidon2_16;
    use p3_field::{Field, PackedValue, PrimeCharacteristicRing};

    type P = <BabyBear as Field>::Packing;

    let perm = default_babybear_poseidon2_16();
    let sponge = PaddingFreeSponge::<_, 16, 8, 8>::new(perm);
    let pack_width = P::WIDTH;

    let mut digests = vec![[BabyBear::ZERO; 8]; num_leaves];

    digests
        .par_chunks_mut(pack_width)
        .enumerate()
        .for_each(|(chunk_idx, digest_chunk)| {
            let base_row = chunk_idx * pack_width;

            if digest_chunk.len() == pack_width {
                // SIMD: pack `pack_width` rows into packed field elements
                let packed_row: Vec<P> = (0..width)
                    .map(|col| {
                        P::from_fn(|lane| {
                            let row = base_row + lane;
                            if row < codeword_height {
                                rm_vals[row * width + col]
                            } else {
                                BabyBear::ZERO
                            }
                        })
                    })
                    .collect();

                // Hash produces [P; 8] — pack_width digests interleaved across lanes
                let packed_digest: [P; 8] = sponge.hash_slice(&packed_row);

                // Unpack individual digests from SIMD lanes
                for lane in 0..pack_width {
                    for d in 0..8 {
                        digest_chunk[lane][d] = packed_digest[d].as_slice()[lane];
                    }
                }
            } else {
                // Scalar fallback for partial final chunk
                for (lane, digest) in digest_chunk.iter_mut().enumerate() {
                    let row = base_row + lane;
                    if row < codeword_height {
                        *digest = sponge.hash_slice(&rm_vals[row * width..(row + 1) * width]);
                    }
                }
            }
        });

    digests
}

/// Whether two digest slices hold the same values. Digests are plain values without padding.
fn same_digests<D: Copy>(a: &[D], b: &[D]) -> bool {
    a.len() == b.len() && {
        // SAFETY: `D` is a digest of field elements (BabyBear words or BN254 limbs): all bytes
        // are initialised.
        let bytes = |s: &[D]| unsafe {
            std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s))
        };
        bytes(a) == bytes(b)
    }
}

/// Whether two sets of digest layers hold the same values.
pub(crate) fn same_layers<D: Copy>(a: &DigestLayers<D>, b: &DigestLayers<D>) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| same_digests(x, y))
}

/// The leaf hashes of `codeword_height` rows of `width` values in `rm_vals` and the digest layers
/// above them, on the CPU: packed SIMD for BabyBear Poseidon2, `hasher` otherwise.
pub(crate) fn cpu_digest_layers<F, H>(
    hasher: &H,
    rm_vals: &[F],
    width: usize,
    codeword_height: usize,
    rows_per_query: usize,
) -> Vec<Vec<H::Digest>>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    // Phase 4: Hash rows — use packed SIMD for BabyBear, scalar fallback otherwise.
    let num_leaves = codeword_height.next_power_of_two();
    let row_hashes: Vec<H::Digest> = tracing::info_span!("row_hash").in_scope(|| {
        use std::any::TypeId;
        if TypeId::of::<F>() == TypeId::of::<BabyBear>()
            && TypeId::of::<H::Digest>() == TypeId::of::<[BabyBear; 8]>()
        {
            let bb_vals: &[BabyBear] = unsafe {
                std::slice::from_raw_parts(rm_vals.as_ptr().cast::<BabyBear>(), rm_vals.len())
            };
            let bb_digests = hash_rows_packed_babybear(bb_vals, width, codeword_height, num_leaves);
            unsafe { reinterpret_vec(bb_digests) }
        } else {
            let zero_row = vec![F::ZERO; width];
            hash_rows_with_padding(
                num_leaves,
                codeword_height,
                |r| hasher.hash_slice(&rm_vals[r * width..(r + 1) * width]),
                || hasher.hash_slice(&zero_row),
            )
        }
    });

    // Phase 5: Build Merkle digest layers.
    tracing::info_span!("digest_layers")
        .in_scope(|| build_digest_layers::<F, H>(row_hashes, rows_per_query, hasher))
}

/// openvm-metal: the leaf hashes and all digest layers on the GPU, when `hasher` has a GPU hash
/// (BabyBear Poseidon2, or BN254 Poseidon2 with declared constants), Metal is on and the tree is
/// large enough. `None`: use the CPU code.
pub(crate) fn metal_digest_layers<H: MerkleHasher>(
    hasher: &H,
    vals: &[H::F],
    width: usize,
    height: usize,
    rows_per_query: usize,
) -> Option<Vec<Vec<H::Digest>>>
where
    H::F: TwoAdicField + Ord,
{
    let gpu = openvm_stark_backend::prover::metal::gpu_hasher(hasher)?;
    let layers = openvm_stark_backend::prover::metal::merkle_layers::<H::F, H::Digest>(
        gpu,
        vals,
        width,
        height,
        rows_per_query,
    )?;
    if openvm_stark_backend::prover::metal::check_enabled() {
        let _span = tracing::info_span!("merkle_metal_check").entered();
        let cpu = cpu_digest_layers(hasher, vals, width, height, rows_per_query);
        assert!(
            cpu.len() == layers.len() && cpu.iter().zip(&layers).all(|(a, b)| same_digests(a, b)),
            "merkle_metal_check: GPU Merkle layers differ (width {width}, height {height})"
        );
        tracing::info!(width, height, "merkle_metal_check: Metal matches CPU");
    }
    Some(layers)
}

/// Build Merkle digest layers from row hashes, dispatching to packed SIMD for
/// BabyBear or scalar fallback otherwise.
///
/// This is the shared implementation used by both `rs_encode_and_merkle_cpu` and
/// `build_ef_merkle_tree_packed` in the WHIR module.
pub(crate) fn build_digest_layers<F, H>(
    row_hashes: Vec<H::Digest>,
    rows_per_query: usize,
    hasher: &H,
) -> Vec<Vec<H::Digest>>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    use std::any::TypeId;
    if TypeId::of::<F>() == TypeId::of::<BabyBear>()
        && TypeId::of::<H::Digest>() == TypeId::of::<[BabyBear; 8]>()
    {
        // SAFETY: TypeId checks guarantee H::Digest = [BabyBear; 8].
        let bb_hashes: Vec<[BabyBear; 8]> = unsafe { reinterpret_vec(row_hashes) };
        let bb_layers = build_digest_layers_packed_babybear(bb_hashes, rows_per_query);
        bb_layers
            .into_iter()
            .map(|layer| unsafe { reinterpret_vec(layer) })
            .collect()
    } else {
        build_digest_layers_scalar(row_hashes, rows_per_query, hasher)
    }
}

pub(crate) fn hash_rows_with_padding<D, RowHashFn, PaddingHashFn>(
    num_leaves: usize,
    codeword_height: usize,
    row_hash_fn: RowHashFn,
    padding_hash_fn: PaddingHashFn,
) -> Vec<D>
where
    D: Send,
    RowHashFn: Fn(usize) -> D + Sync + Send,
    PaddingHashFn: Fn() -> D + Sync + Send,
{
    (0..num_leaves)
        .into_par_iter()
        .map(|r| {
            if r < codeword_height {
                row_hash_fn(r)
            } else {
                padding_hash_fn()
            }
        })
        .collect()
}

/// Fused RS encoding + Merkle tree construction with RowMajor backing.
///
/// Eliminates the Phase 6 transpose to col-major that the reference implementation requires,
/// since `CpuMerkleTree` stores the codeword matrix in row-major layout directly.
#[instrument(name = "rs_encode_and_merkle_cpu", skip_all)]
pub(crate) fn rs_encode_and_merkle_cpu<F, H>(
    hasher: &H,
    l_skip: usize,
    log_blowup: usize,
    eval_matrix: &StoredMatrix<F>,
    rows_per_query: usize,
) -> CpuMerkleTree<F, H::Digest>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    // openvm-metal: the encoding (and the tree, when the GPU has the hash) on the GPU when
    // available.
    if let Some(tree) =
        metal_rs_encode_and_merkle(hasher, l_skip, log_blowup, eval_matrix, rows_per_query)
    {
        return tree;
    }
    let height = eval_matrix.height();
    let codeword_height = height.checked_shl(log_blowup as u32).unwrap();
    let width = eval_matrix.width();
    let rm_result = rs_codeword_cpu(l_skip, log_blowup, eval_matrix);

    let rm_vals = &rm_result.values;
    // openvm-metal: phases 4 and 5 on the GPU when available.
    if let Some(digest_layers) =
        metal_digest_layers(hasher, rm_vals, width, codeword_height, rows_per_query)
    {
        // SAFETY: as below; the GPU layers equal the CPU layers (OPENVM_METAL_CHECK tests this).
        return unsafe { CpuMerkleTree::from_raw_parts(rm_result, digest_layers, rows_per_query) };
    }
    let digest_layers = cpu_digest_layers(hasher, rm_vals, width, codeword_height, rows_per_query);

    // No Phase 6: RowMajor DFT result is stored directly as the backing matrix.
    // This eliminates the O(n*m) transpose to col-major.

    // SAFETY: digest_layers were just computed as correct Merkle hashes over rm_result
    // by hash_rows_packed_babybear and build_digest_layers_packed_babybear above.
    // rows_per_query is forwarded from the validated SystemParams.
    unsafe { CpuMerkleTree::from_raw_parts(rm_result, digest_layers, rows_per_query) }
}

/// Phases 1-3 of [`rs_encode_and_merkle_cpu`]: the row-major RS codeword on the CPU.
fn rs_codeword_cpu<F: TwoAdicField + Ord>(
    l_skip: usize,
    log_blowup: usize,
    eval_matrix: &StoredMatrix<F>,
) -> RowMajorMatrix<F> {
    use p3_dft::Radix2DitParallel;
    use p3_matrix::dense::RowMajorMatrix as P3RowMajorMatrix;

    let height = eval_matrix.height();
    let codeword_height = height.checked_shl(log_blowup as u32).unwrap();
    let width = eval_matrix.width();
    let twiddles = DftTwiddles::new(l_skip);

    // Phase 1: Convert PLE evaluations to coefficients (parallel per column).
    let coeff_vecs: Vec<Vec<F>> = tracing::info_span!("eval_to_coeff_phase").in_scope(|| {
        eval_matrix
            .values
            .par_chunks_exact(height)
            .map(|column_evals| {
                let mut coeffs = eval_to_coeff_cpu(column_evals, &twiddles);
                coeffs.resize(codeword_height, F::ZERO);
                coeffs
            })
            .collect()
    });

    // Phase 2: Transpose column vectors into a RowMajorMatrix for batch DFT.
    let rm_mat: P3RowMajorMatrix<F> = tracing::info_span!("transpose_to_rm").in_scope(|| {
        let mut rm_values = F::zero_vec(codeword_height * width);
        rm_values
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(i, row)| {
                for (j, col) in coeff_vecs.iter().enumerate() {
                    row[j] = col[i];
                }
            });
        P3RowMajorMatrix::new(rm_values, width)
    });
    drop(coeff_vecs);

    // Phase 3: Batch DFT — single level of rayon parallelism + SIMD butterflies.
    tracing::info_span!("dft_batch").in_scope(|| {
        use p3_matrix::Matrix as _;
        Radix2DitParallel::default()
            .dft_batch(rm_mat)
            .to_row_major_matrix()
    })
}

/// The Merkle layers over a codeword the GPU made: the GPU's own when it hashed, else the CPU's
/// (`hasher` hashes the rows, which are read in place).
pub(crate) fn gpu_codeword_layers<F, H>(
    hasher: &H,
    layers: Option<DigestLayers<H::Digest>>,
    rows: &[F],
    width: usize,
    codeword_height: usize,
    rows_per_query: usize,
) -> DigestLayers<H::Digest>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    layers.unwrap_or_else(|| {
        DigestLayers::from_vecs(cpu_digest_layers(
            hasher,
            rows,
            width,
            codeword_height,
            rows_per_query,
        ))
    })
}

/// openvm-metal: the RS codeword on the GPU, and its Merkle tree when the GPU has `hasher`'s hash
/// (else the CPU hashes the GPU's codeword), when Metal is on and the matrix is large enough.
/// `None`: use the CPU code.
fn metal_rs_encode_and_merkle<F, H>(
    hasher: &H,
    l_skip: usize,
    log_blowup: usize,
    eval_matrix: &StoredMatrix<F>,
    rows_per_query: usize,
) -> Option<CpuMerkleTree<F, H::Digest>>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    use std::any::TypeId;
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let (height, width) = (eval_matrix.height(), eval_matrix.width());
    // SAFETY: F is BabyBear (checked above).
    let bb_evals: &[BabyBear] = unsafe {
        std::slice::from_raw_parts(
            eval_matrix.values.as_ptr().cast::<BabyBear>(),
            eval_matrix.values.len(),
        )
    };
    let out = openvm_stark_backend::prover::metal::rs_commit::<BabyBear, H::Digest>(
        openvm_stark_backend::prover::metal::gpu_hasher(hasher),
        bb_evals,
        height,
        width,
        l_skip,
        log_blowup,
        rows_per_query,
    )?;
    let codeword_height = height << log_blowup;
    // SAFETY: F is BabyBear (checked above).
    let rows = unsafe { out.rows.cast::<F>() };
    let layers = gpu_codeword_layers(
        hasher,
        out.layers,
        &rows,
        width,
        codeword_height,
        rows_per_query,
    );
    check_gpu_commit(
        hasher,
        l_skip,
        log_blowup,
        eval_matrix,
        &rows,
        &layers,
        rows_per_query,
    );
    Some(tree_from_gpu(rows, layers, width, rows_per_query))
}

/// openvm-metal: stacking and RS encoding on the GPU, and the Merkle tree when the GPU has
/// `hasher`'s hash (else the CPU hashes the GPU's codeword), when Metal is on and the matrix is
/// large enough; the stacked matrix, the codeword and the layers stay in pooled buffers. `None`:
/// use the CPU code (nothing was changed).
pub(crate) fn metal_stack_and_merkle<F, H>(
    hasher: &H,
    layout: &StackedLayout,
    traces: &[(&[F], usize)],
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<(StoredMatrix<F>, CpuMerkleTree<F, H::Digest>)>
where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    use std::any::TypeId;
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let out = openvm_stark_backend::prover::metal::stack_commit::<F, H::Digest>(
        openvm_stark_backend::prover::metal::gpu_hasher(hasher),
        traces,
        layout,
        log_blowup,
        rows_per_query,
    )?;
    let matrix = StoredMatrix::new(out.matrix, layout.width());
    let codeword = out.codeword;
    let codeword_height = layout.height() << log_blowup;
    let layers = gpu_codeword_layers(
        hasher,
        out.layers,
        &codeword,
        layout.width(),
        codeword_height,
        rows_per_query,
    );
    if openvm_stark_backend::prover::metal::check_enabled() {
        let _span = tracing::info_span!("stack_metal_check").entered();
        let cpu = stack_row_major(layout, traces);
        assert!(
            cpu.values[..] == matrix.values[..],
            "stack_metal_check: GPU stacked matrix differs"
        );
        check_gpu_commit(
            hasher,
            layout.l_skip(),
            log_blowup,
            &cpu,
            &codeword,
            &layers,
            rows_per_query,
        );
    }
    let width = matrix.width();
    Some((
        matrix,
        tree_from_gpu(codeword, layers, width, rows_per_query),
    ))
}

/// `OPENVM_METAL_CHECK=1`: the CPU's codeword and Merkle layers of `eval_matrix` must equal the
/// GPU's. `F` is BabyBear.
pub(crate) fn check_gpu_commit<F, H>(
    hasher: &H,
    l_skip: usize,
    log_blowup: usize,
    eval_matrix: &StoredMatrix<F>,
    rows: &[F],
    layers: &DigestLayers<H::Digest>,
    rows_per_query: usize,
) where
    F: TwoAdicField + Ord + 'static,
    H: MerkleHasher<F = F>,
{
    if !openvm_stark_backend::prover::metal::check_enabled() {
        return;
    }
    let (height, width) = (eval_matrix.height(), eval_matrix.width());
    let _span = tracing::info_span!("rs_metal_check").entered();
    let cpu = rs_codeword_cpu(l_skip, log_blowup, eval_matrix);
    assert!(
        cpu.values[..] == *rows,
        "rs_metal_check: GPU codeword differs (width {width}, height {height})"
    );
    let codeword_height = height << log_blowup;
    let cpu_layers = DigestLayers::from_vecs(cpu_digest_layers(
        hasher,
        &cpu.values,
        width,
        codeword_height,
        rows_per_query,
    ));
    assert!(
        same_layers(&cpu_layers, layers),
        "rs_metal_check: GPU Merkle layers differ (width {width}, height {height})"
    );
    tracing::info!(width, height, "rs_metal_check: Metal matches CPU");
}

/// A tree over a codeword and layers the GPU made.
///
/// `F` must be BabyBear.
pub(crate) fn tree_from_gpu<F, D>(
    rows: PcsStore<F>,
    layers: DigestLayers<D>,
    width: usize,
    rows_per_query: usize,
) -> CpuMerkleTree<F, D> {
    // SAFETY: the GPU layers are the Merkle tree of `rows` (OPENVM_METAL_CHECK tests this), and
    // rows_per_query is forwarded from the validated SystemParams.
    unsafe { CpuMerkleTree::from_stores(StoredMatrix::new(rows, width), layers, rows_per_query) }
}

/// Scalar fallback for building Merkle digest layers.
fn build_digest_layers_scalar<H: MerkleHasher>(
    row_hashes: Vec<H::Digest>,
    rows_per_query: usize,
    hasher: &H,
) -> Vec<Vec<H::Digest>> {
    let num_leaves = row_hashes.len();
    let query_stride = num_leaves / rows_per_query;
    let mut query_digest_layer = row_hashes;
    for _ in 0..log2_strict_usize(rows_per_query) {
        let prev_layer = query_digest_layer;
        query_digest_layer = (0..prev_layer.len() / 2)
            .into_par_iter()
            .map(|i| {
                let x = i / query_stride;
                let y = i % query_stride;
                let left = prev_layer[2 * x * query_stride + y];
                let right = prev_layer[(2 * x + 1) * query_stride + y];
                hasher.compress(left, right)
            })
            .collect();
    }
    let mut layers = vec![query_digest_layer];
    while layers.last().unwrap().len() > 1 {
        let prev = layers.last().unwrap();
        let layer: Vec<_> = prev
            .par_chunks_exact(2)
            .map(|pair| hasher.compress(pair[0], pair[1]))
            .collect();
        layers.push(layer);
    }
    layers
}

/// Packed SIMD Merkle tree digest layer compression for BabyBear Poseidon2.
pub(crate) fn build_digest_layers_packed_babybear(
    row_hashes: Vec<[BabyBear; 8]>,
    rows_per_query: usize,
) -> Vec<Vec<[BabyBear; 8]>> {
    use openvm_stark_backend::p3_symmetric::{PseudoCompressionFunction, TruncatedPermutation};
    use p3_baby_bear::default_babybear_poseidon2_16;
    use p3_field::{Field, PackedValue, PrimeCharacteristicRing};

    type P = <BabyBear as Field>::Packing;
    let pack_width = P::WIDTH;

    let perm = default_babybear_poseidon2_16();
    let compressor = TruncatedPermutation::<_, 2, 8, 16>::new(perm);

    let num_leaves = row_hashes.len();
    let query_stride = num_leaves / rows_per_query;

    // Phase 1: Query-stride interleaved layers.
    let mut prev_layer = row_hashes;
    for _ in 0..log2_strict_usize(rows_per_query) {
        let n = prev_layer.len() / 2;
        let qs = query_stride;
        let mut next_layer = vec![[BabyBear::ZERO; 8]; n];

        next_layer
            .par_chunks_mut(pack_width)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base = chunk_idx * pack_width;
                let actual = out_chunk.len();

                if actual == pack_width {
                    let mut packed_input: [[P; 8]; 2] = [[P::default(); 8]; 2];
                    for d in 0..8 {
                        packed_input[0][d] = P::from_fn(|lane| {
                            let i = base + lane;
                            let x = i / qs;
                            let y = i % qs;
                            prev_layer[2 * x * qs + y][d]
                        });
                        packed_input[1][d] = P::from_fn(|lane| {
                            let i = base + lane;
                            let x = i / qs;
                            let y = i % qs;
                            prev_layer[(2 * x + 1) * qs + y][d]
                        });
                    }
                    let packed_result: [P; 8] = compressor.compress(packed_input);
                    for lane in 0..pack_width {
                        for d in 0..8 {
                            out_chunk[lane][d] = packed_result[d].as_slice()[lane];
                        }
                    }
                } else {
                    for lane in 0..actual {
                        let i = base + lane;
                        let x = i / qs;
                        let y = i % qs;
                        out_chunk[lane] = compressor.compress([
                            prev_layer[2 * x * qs + y],
                            prev_layer[(2 * x + 1) * qs + y],
                        ]);
                    }
                }
            });

        prev_layer = next_layer;
    }

    // Phase 2: Standard binary tree layers (adjacent pairs).
    let mut layers = vec![prev_layer];
    while layers.last().unwrap().len() > 1 {
        let n = layers.last().unwrap().len() / 2;
        let mut layer = vec![[BabyBear::ZERO; 8]; n];
        {
            let prev = layers.last().unwrap();
            layer
                .par_chunks_mut(pack_width)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let base = chunk_idx * pack_width;
                    let actual = out_chunk.len();

                    if actual == pack_width {
                        let mut packed_input: [[P; 8]; 2] = [[P::default(); 8]; 2];
                        for d in 0..8 {
                            packed_input[0][d] = P::from_fn(|lane| prev[2 * (base + lane)][d]);
                            packed_input[1][d] = P::from_fn(|lane| prev[2 * (base + lane) + 1][d]);
                        }
                        let packed_result: [P; 8] = compressor.compress(packed_input);
                        for lane in 0..pack_width {
                            for d in 0..8 {
                                out_chunk[lane][d] = packed_result[d].as_slice()[lane];
                            }
                        }
                    } else {
                        for lane in 0..actual {
                            let i = base + lane;
                            out_chunk[lane] = compressor.compress([prev[2 * i], prev[2 * i + 1]]);
                        }
                    }
                });
        }
        layers.push(layer);
    }

    layers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_raw_parts_and_accessors() {
        let mat = RowMajorMatrix::new(vec![1u32, 2, 3, 4, 5, 6], 3);
        let digest_layers = vec![vec![10u32, 20], vec![30]];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 1) };

        assert_eq!(tree.rows_per_query(), 1);
        assert_eq!(tree.backing_matrix().width(), 3);
        assert_eq!(tree.digest_layers().len(), 2);
        assert_eq!(tree.query_stride(), 2);
        assert_eq!(tree.proof_depth(), 1);
    }

    #[test]
    fn test_root() {
        let mat = RowMajorMatrix::new(vec![1u32, 2, 3, 4], 2);
        let digest_layers = vec![vec![10u32, 20], vec![42]];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 1) };
        assert_eq!(tree.root().unwrap(), 42);
    }

    #[test]
    fn test_root_no_layers() {
        let mat = RowMajorMatrix::new(vec![1u32, 2], 2);
        let digest_layers: Vec<Vec<u32>> = vec![];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 1) };
        assert!(tree.root().is_err());
    }

    #[test]
    fn test_query_merkle_proof() {
        // 4 leaves -> 2 layers: [a, b, c, d] -> [ab, cd] -> [abcd]
        let mat = RowMajorMatrix::new(vec![0u32; 8], 2);
        let layer0 = vec![10u32, 20, 30, 40]; // 4 entries
        let layer1 = vec![100u32, 200]; // 2 entries
        let layer2 = vec![999u32]; // root
        let digest_layers = vec![layer0, layer1, layer2];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 1) };
        assert_eq!(tree.query_stride(), 4);
        assert_eq!(tree.proof_depth(), 2);

        // Query index 0: siblings are layer0[1], layer1[1]
        let proof = tree.query_merkle_proof(0).unwrap();
        assert_eq!(proof, vec![20, 200]);

        // Query index 1: siblings are layer0[0], layer1[1]
        let proof = tree.query_merkle_proof(1).unwrap();
        assert_eq!(proof, vec![10, 200]);

        // Query index 2: siblings are layer0[3], layer1[0]
        let proof = tree.query_merkle_proof(2).unwrap();
        assert_eq!(proof, vec![40, 100]);

        // Out of bounds
        assert!(tree.query_merkle_proof(4).is_err());
    }

    #[test]
    fn test_get_opened_rows_single() {
        // 4 rows x 3 cols, rows_per_query = 1
        let mat = RowMajorMatrix::new(vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 3);
        let digest_layers = vec![vec![0u32; 4], vec![0u32; 2], vec![0u32; 1]];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 1) };
        assert_eq!(tree.query_stride(), 4);

        let rows = tree.get_opened_rows(0).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], vec![1, 2, 3]);

        let rows = tree.get_opened_rows(2).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], vec![7, 8, 9]);
    }

    #[test]
    fn test_get_opened_rows_batched() {
        // 4 rows x 2 cols, rows_per_query = 2
        // query_stride = 4 / 2 = 2 (from digest_layers[0].len())
        let mat = RowMajorMatrix::new(vec![1u32, 2, 3, 4, 5, 6, 7, 8], 2);
        let digest_layers = vec![vec![0u32; 2], vec![0u32; 1]];

        let tree = unsafe { CpuMerkleTree::from_raw_parts(mat, digest_layers, 2) };
        assert_eq!(tree.query_stride(), 2);

        // index=0: rows at 0 and 0 + 2 = 2
        let rows = tree.get_opened_rows(0).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec![1, 2]);
        assert_eq!(rows[1], vec![5, 6]);

        // index=1: rows at 1 and 1 + 2 = 3
        let rows = tree.get_opened_rows(1).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec![3, 4]);
        assert_eq!(rows[1], vec![7, 8]);

        // Out of bounds
        assert!(tree.get_opened_rows(2).is_err());
    }
}
