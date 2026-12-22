//! Batch forward NTTs on the GPU: the trace commit's RS encoding and WHIR's `g` codewords, each
//! followed by its Merkle tree on the same GPU buffer.
//!
//! The values are the CPU code's, bit for bit:
//! - RS encoding: `eval_to_coeff_rs_message` on every column, zero padding to the codeword height
//!   `N`, then the natural-order DFT over `two_adic_generator(log N)`.
//! - WHIR `g`: the extension coefficients zero-padded to `N`, then the same DFT lane by lane (the
//!   degree-4 extension's two-adic generators up to 2^27 are the base field's).
//!
//! With `n` coefficients and `K = N / n`, row `K t + r` of the codeword is
//! `sum_j (c_j w_N^(r j)) w_n^(t j)`. So the codeword, read as `n` rows of `K W` values, is a
//! batch of `K W` natural-order DFTs of length `n` whose inputs are the coefficients scaled per
//! coset `r`. The first pass reads the `n x W` coefficients and scales them; no zero is stored.

use std::{any::TypeId, sync::OnceLock, time::Instant};

use openvm_metal_common::{
    bytes_of, Arg, Batch, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, PrimeCharacteristicRing, TwoAdicField};
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{
    fallback, injected_failure, merkle, store::PcsStore, word, Committed, FailPoint, GpuHasher,
    Path, MERKLE_GPU, NTT_GPU,
};
use crate::prover::poly::eval_to_coeff_rs_message;

type Ef4 = BinomialExtensionField<BabyBear, 4>;

/// Root tables: `lo[i] = g^i` for `i < 2^LOG_LO`, `hi[i] = g^(i 2^LOG_LO)` for `i < 2^LOG_HI`,
/// with `g = two_adic_generator(27)`. The shader hard-codes these sizes.
const LOG_LO: usize = 14;
const LOG_HI: usize = 13;
/// The shader reads inner-stage roots from `hi` alone, which holds them for up to 13 stages.
const MAX_STAGES: u32 = 13;
/// The PLE chunk map keeps one chunk in 32 registers.
const MAX_LOG_CHUNK: usize = 5;
/// The shaders index rows and words in 32 bits.
const MAX_WORDS: usize = 1 << 31;

/// Mirrors `NttParams` in ntt.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct NttParams {
    log_n: u32,
    log_ns: u32,
    t: u32,
    log_c: u32,
    width: u32,
    src_mode: u32,
    src_width: u32,
    log_big: u32,
}

/// Mirrors `PleParams` in ntt.metal.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PleParams {
    height: u32,
    width: u32,
    log_chunk: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for NttParams {}
unsafe impl Pod for PleParams {}

/// Whether RS encodings over `F` and WHIR codewords over `EF` can run on the GPU.
pub(super) fn available<F: 'static, EF: 'static>() -> bool {
    TypeId::of::<F>() == TypeId::of::<BabyBear>()
        && TypeId::of::<EF>() == TypeId::of::<Ef4>()
        && openvm_metal_common::context().is_some_and(|ctx| twiddles(ctx).is_ok())
}

pub(super) struct Twiddles {
    lo: MetalBuffer,
    hi: MetalBuffer,
}

/// The root tables, made once. An error when Plonky3's generators are not all powers of
/// `two_adic_generator(27)` (then the tables would not give the CPU's roots).
pub(super) fn twiddles(ctx: &MetalContext) -> Result<&'static Twiddles, MetalError> {
    static TW: OnceLock<Result<Twiddles, String>> = OnceLock::new();
    TW.get_or_init(|| {
        if BabyBear::TWO_ADICITY != 27 {
            return Err(format!("BabyBear two-adicity {}", BabyBear::TWO_ADICITY));
        }
        for bits in 1..=27 {
            if BabyBear::two_adic_generator(bits).square() != BabyBear::two_adic_generator(bits - 1)
            {
                return Err(format!(
                    "two_adic_generator({bits}) squared is not the next one"
                ));
            }
        }
        let g = BabyBear::two_adic_generator(27);
        let lo: Vec<u32> = g.powers().take(1 << LOG_LO).map(word).collect();
        let hi: Vec<u32> = g
            .exp_power_of_2(LOG_LO)
            .powers()
            .take(1 << LOG_HI)
            .map(word)
            .collect();
        let upload = |words: &[u32]| -> Result<MetalBuffer, String> {
            let buf = ctx.buffer(words.len() * 4).map_err(|e| e.0)?;
            // SAFETY: a new buffer no GPU work uses yet.
            unsafe { buf.as_mut_slice::<u32>() }.copy_from_slice(words);
            Ok(buf)
        };
        Ok(Twiddles {
            lo: upload(&lo)?,
            hi: upload(&hi)?,
        })
    })
    .as_ref()
    .map_err(|e| MetalError(e.clone()))
}

/// One pass: `t` stages, `2^log_c` sub-transforms per threadgroup.
#[derive(Clone, Copy, Debug)]
struct Pass {
    t: u32,
    log_c: u32,
}

/// How one batch NTT runs: `n = 2^log_n` rows of `width = K W` words; see the module docs.
#[derive(Debug)]
pub(super) struct NttPlan {
    log_n: u32,
    width: usize,
    src_width: usize,
    pub(super) log_big: u32,
    passes: Vec<Pass>,
    /// Columns per threadgroup (one column slice) and threadgroup height.
    bt: usize,
    ty: usize,
    slices: usize,
    /// Bytes of each of the two pass buffers.
    bytes: usize,
}

/// Tuning, read once: words of threadgroup memory per tile (default: the device limit) and the
/// shortest contiguous run of a tile row, in bytes.
fn tuning(ctx: &MetalContext) -> (usize, usize) {
    static T: OnceLock<(usize, usize)> = OnceLock::new();
    *T.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let max_words = ctx.max_tg_memory() / 4;
        let words = env("OPENVM_METAL_NTT_TG_WORDS").map_or(max_words, |w| w.clamp(256, max_words));
        let run = env("OPENVM_METAL_NTT_RUN_BYTES").unwrap_or(64);
        (words, run)
    })
}

/// `None` when the sizes are outside what the shaders handle.
pub(super) fn ntt_plan(
    ctx: &MetalContext,
    log_n: usize,
    src_width: usize,
    log_big: usize,
) -> Option<NttPlan> {
    if log_n == 0 || log_big < log_n || log_big > 27 || src_width == 0 {
        return None;
    }
    let width = (1usize << (log_big - log_n)).checked_mul(src_width)?;
    let words = width.checked_mul(1 << log_n)?;
    let bytes = words.checked_mul(4)?;
    if words >= MAX_WORDS || bytes > ctx.max_buffer_len() {
        return None;
    }
    let (tg_words, run_bytes) = tuning(ctx);
    let slices = width.div_ceil(32);
    let bt = width.div_ceil(slices);
    let max_tile_rows = tg_words / bt;
    if max_tile_rows < 2 {
        return None;
    }
    let log_rows = max_tile_rows.ilog2();
    // Enough consecutive sub-transforms that each tile row is a run of at least `run_bytes`.
    let mut log_c = 0u32;
    while (bt << log_c) * 4 < run_bytes && log_c + 1 < log_rows {
        log_c += 1;
    }
    let t_max = (log_rows - log_c).min(MAX_STAGES) as usize;
    let count = log_n.div_ceil(t_max);
    let passes = (0..count)
        .map(|i| {
            let t = (log_n / count + usize::from(i < log_n % count)) as u32;
            // A tile never covers more than the whole transform.
            Pass {
                t,
                log_c: log_c.min(log_n as u32 - t),
            }
        })
        .collect();
    let max_threads = ctx.max_group_size("ntt_pass");
    let ty = (256 / bt).max(1).min(max_threads / bt);
    if ty == 0 {
        return None;
    }
    Some(NttPlan {
        log_n: log_n as u32,
        width,
        src_width,
        log_big: log_big as u32,
        passes,
        bt,
        ty,
        slices,
        bytes,
    })
}

/// Encodes the passes. Pass 1 reads the `n x W` source `src`, the others the previous pass's
/// output; the passes alternate between `bufs[0]` and `bufs[1]`, starting with `bufs[0]`, so
/// `src` may be `bufs[1]`. Returns the index of the buffer that holds the result.
pub(super) fn encode_ntt<'b>(
    batch: &mut Batch<'_, 'b>,
    plan: &NttPlan,
    tw: &'b Twiddles,
    src: &'b MetalBuffer,
    bufs: [&'b MetalBuffer; 2],
) -> usize {
    let mut a = 0u32;
    let mut out = 0;
    let mut input = src;
    for (i, pass) in plan.passes.iter().enumerate() {
        let prm = NttParams {
            log_n: plan.log_n,
            log_ns: a,
            t: pass.t,
            log_c: pass.log_c,
            width: plan.width as u32,
            src_mode: u32::from(i == 0),
            src_width: plan.src_width as u32,
            log_big: plan.log_big,
        };
        let tile_rows = 1usize << (pass.t + pass.log_c);
        let tiles = 1usize << (plan.log_n - pass.t - pass.log_c);
        // SAFETY: each tile reads its rows of `input` (n rows of width, or of src_width words
        // in pass 1) and writes its own rows of `bufs[out]` (n rows of width words); every
        // index is below n * width < 2^31; `input` and `bufs[out]` are different buffers.
        unsafe {
            batch.dispatch_tiles(
                "ntt_pass",
                &[
                    Arg::Buf(input, 0),
                    Arg::Buf(bufs[out], 0),
                    Arg::Buf(&tw.lo, 0),
                    Arg::Buf(&tw.hi, 0),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                [tiles, plan.slices],
                [plan.bt, plan.ty],
                tile_rows * plan.bt * 4,
            )
        };
        a += pass.t;
        input = bufs[out];
        out ^= 1;
    }
    out ^ 1
}

/// The `L x L` map `eval_to_coeff_rs_message` applies to every chunk (`L = 2^l_skip`), row-major
/// in Montgomery form, made by running that function on the unit vectors.
pub(super) fn ple_matrix(l_skip: usize) -> [u32; 1024] {
    let len = 1usize << l_skip;
    let mut mat = [0u32; 1024];
    for k in 0..len {
        let mut unit = vec![BabyBear::ZERO; len];
        unit[k] = BabyBear::ONE;
        for (r, v) in eval_to_coeff_rs_message(l_skip, &unit)
            .into_iter()
            .enumerate()
        {
            mat[r * len + k] = word(v);
        }
    }
    mat
}

/// The pass buffer that holds the codeword; the other one goes back to the pool before the tree.
fn keep(bufs: [PooledBuffer; 2], result: usize) -> PooledBuffer {
    let [a, b] = bufs;
    if result == 0 {
        a
    } else {
        b
    }
}

/// The plans for a commit of a column-major `height x width` evaluation matrix: the NTT's, and
/// the Merkle tree's when `gpu` names a hash to build it with (else the caller hashes the
/// codeword). `None` when it is not for the GPU.
pub(super) fn commit_plans(
    ctx: &'static MetalContext,
    gpu: Option<GpuHasher<'_>>,
    height: usize,
    width: usize,
    l_skip: usize,
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<(NttPlan, Option<merkle::MerklePlan>)> {
    // log_blowup first: it is cast and shifted below. Codewords stop at 2^27 rows anyway.
    if log_blowup > 27
        || width == 0
        || !height.is_power_of_two()
        || l_skip > MAX_LOG_CHUNK
        || height < (1 << l_skip)
        || height > u32::MAX as usize
    {
        return None;
    }
    let codeword_height = height.checked_shl(log_blowup as u32)?;
    if codeword_height < ctx.min_gpu_len {
        return None;
    }
    let log_n = log2_strict_usize(height);
    let plan = ntt_plan(ctx, log_n, width, log_n + log_blowup)?;
    let mplan = match gpu {
        Some(gpu) => Some(merkle::plan(
            ctx,
            gpu,
            codeword_height * width,
            width,
            codeword_height,
            rows_per_query,
        )?),
        None => None,
    };
    Some((plan, mplan))
}

/// Everything the commit's command buffer reads and writes besides its source.
pub(super) struct CommitBufs {
    /// The two pass buffers; the codeword ends up in one of them.
    pub(super) passes: [PooledBuffer; 2],
    /// The Merkle tree's buffers, if the GPU builds the tree.
    pub(super) tree: Option<merkle::TreeBufs>,
}

impl CommitBufs {
    pub(super) fn new(
        ctx: &'static MetalContext,
        plan: &NttPlan,
        mplan: Option<&merkle::MerklePlan>,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            passes: [ctx.pooled(plan.bytes)?, ctx.pooled(plan.bytes)?],
            tree: mplan
                .map(|mplan| merkle::tree_bufs(ctx, mplan, 1 << plan.log_big))
                .transpose()?,
        })
    }

    /// Fails when a test asked the GPU hashing of this commit to fail (BN254 trees only; the
    /// BabyBear tree has its own failure points).
    pub(super) fn check_tree(&self) -> Result<(), MetalError> {
        self.tree.as_ref().map_or(Ok(()), merkle::check_tree)
    }

    /// The codeword and the tree's kept layers (if the GPU built the tree), after the GPU work
    /// finished.
    ///
    /// # Safety
    /// `result` is what [`encode_commit`] returned for these buffers, `T` is the type of the
    /// codeword values (`len` of them), and `D` is the digest type of the tree's hasher.
    pub(super) unsafe fn finish<T, D: Copy>(self, result: usize, len: usize) -> Committed<T, D> {
        let codeword = keep(self.passes, result);
        let layers = self
            .tree
            .map(|tree| merkle::finish_tree(tree).into_layers::<D>());
        // SAFETY: the caller's contract: `len` values of `T` that no GPU work writes any more.
        Committed {
            rows: unsafe { PcsStore::from_pooled(codeword, len) },
            layers,
        }
    }
}

/// Records the PLE map of the column-major `height x width` matrix `src`, the NTT passes and the
/// Merkle tree of the codeword. Returns the index of the pass buffer that holds the codeword.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_commit<'b>(
    batch: &mut Batch<'_, 'b>,
    plan: &NttPlan,
    tw: &'b Twiddles,
    ple: &[u32; 1024],
    src: &'b MetalBuffer,
    bufs: &'b CommitBufs,
    height: usize,
    width: usize,
    l_skip: usize,
    rows_per_query: usize,
) -> usize {
    let chunk = 1usize << l_skip;
    let prm = PleParams {
        height: height as u32,
        width: width as u32,
        log_chunk: l_skip as u32,
    };
    // SAFETY: one thread per (chunk, column) reads its chunk of `src` (height * width words)
    // and writes `chunk` words of passes[1], which holds n * K * W >= height * width words.
    unsafe {
        batch.dispatch(
            "ple_rows",
            &[
                Arg::Buf(src, 0),
                Arg::Buf(&bufs.passes[1], 0),
                Arg::Bytes(&bytes_of(ple)[..chunk * chunk * 4]),
                Arg::Bytes(bytes_of(&prm)),
            ],
            (height / chunk) * width,
        )
    };
    let result = encode_ntt(
        batch,
        plan,
        tw,
        &bufs.passes[1],
        [&bufs.passes[0], &bufs.passes[1]],
    );
    if let Some(tree) = &bufs.tree {
        merkle::encode_tree_in(
            batch,
            tree,
            &bufs.passes[result],
            width,
            height << (plan.log_big - plan.log_n),
            rows_per_query,
        );
    }
    result
}

/// Counts a finished GPU commit: the RS encoding, and the Merkle tree if the GPU built it.
pub(super) fn count_commit(tree: bool) {
    NTT_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if tree {
        MERKLE_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The RS encoding of the column-major `height x width` evaluation matrix `evals`, and its Merkle
/// tree when `gpu` is a hash the GPU runs; see [`Committed`].
pub(super) fn rs_commit<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_>>,
    evals: &[F],
    height: usize,
    width: usize,
    l_skip: usize,
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<Committed<F, D>> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    if height.checked_mul(width) != Some(evals.len()) {
        return None;
    }
    let (plan, mplan) = commit_plans(ctx, gpu, height, width, l_skip, log_blowup, rows_per_query)?;
    match gpu_rs_commit(
        ctx,
        &plan,
        mplan.as_ref(),
        evals,
        height,
        width,
        l_skip,
        rows_per_query,
    ) {
        Ok(out) => {
            count_commit(out.layers.is_some());
            Some(out)
        }
        Err(e) => {
            fallback(Path::Ntt, "RS encoding", &e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_rs_commit<F: Copy + Send + Sync + 'static, D: Copy>(
    ctx: &'static MetalContext,
    plan: &NttPlan,
    mplan: Option<&merkle::MerklePlan>,
    evals: &[F],
    height: usize,
    width: usize,
    l_skip: usize,
    rows_per_query: usize,
) -> Result<Committed<F, D>, MetalError> {
    let codeword_height = 1usize << plan.log_big;
    let _span = info_span!("rs_metal", width, height, codeword_height).entered();
    injected_failure(FailPoint::Ntt)?;
    let tw = twiddles(ctx)?;
    let mat = ple_matrix(l_skip);
    // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
    let words = unsafe { std::slice::from_raw_parts(evals.as_ptr().cast::<u32>(), evals.len()) };
    let start = Instant::now();
    let src = ctx.buffer_view(words)?;
    tracing::debug!(
        view_ms = start.elapsed().as_secs_f64() * 1e3,
        "rs_metal_input"
    );
    let bufs = CommitBufs::new(ctx, plan, mplan)?;
    let mut result = 0;
    let gpu = ctx.run(|batch| {
        result = encode_commit(
            batch,
            plan,
            tw,
            &mat,
            &src,
            &bufs,
            height,
            width,
            l_skip,
            rows_per_query,
        );
    })?;
    tracing::debug!(gpu_ms = gpu * 1e3, "rs_metal_gpu");
    drop(src);
    bufs.check_tree()?;
    // SAFETY: the GPU work finished; the codeword holds codeword_height * width BabyBear values.
    Ok(unsafe { bufs.finish::<F, D>(result, codeword_height * width) })
}

/// WHIR's `g` codeword of the extension coefficients `coeffs` zero-padded to `2^log_rows`, and its
/// Merkle tree (one extension value per row) when `gpu` is a hash the GPU runs.
pub(super) fn ef4_codeword<EF: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_>>,
    coeffs: &[EF],
    log_rows: usize,
    rows_per_query: usize,
) -> Option<Committed<EF, D>> {
    if TypeId::of::<EF>() != TypeId::of::<Ef4>() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    if !coeffs.len().is_power_of_two() || log_rows > 27 || coeffs.len() > 1 << log_rows {
        return None;
    }
    let rows = 1usize << log_rows;
    if rows < ctx.min_gpu_len {
        return None;
    }
    let log_n = log2_strict_usize(coeffs.len());
    let plan = ntt_plan(ctx, log_n, 4, log_rows)?;
    let mplan = match gpu {
        Some(gpu) => Some(merkle::plan(ctx, gpu, rows * 4, 4, rows, rows_per_query)?),
        None => None,
    };
    match gpu_ef4_codeword(ctx, &plan, mplan.as_ref(), coeffs, rows_per_query) {
        Ok(out) => {
            count_commit(out.layers.is_some());
            Some(out)
        }
        Err(e) => {
            fallback(Path::Ntt, "WHIR codeword", &e);
            None
        }
    }
}

fn gpu_ef4_codeword<EF: Copy + Send + Sync + 'static, D: Copy>(
    ctx: &'static MetalContext,
    plan: &NttPlan,
    mplan: Option<&merkle::MerklePlan>,
    coeffs: &[EF],
    rows_per_query: usize,
) -> Result<Committed<EF, D>, MetalError> {
    let rows = 1usize << plan.log_big;
    let _span = info_span!("whir_codeword_metal", coeffs = coeffs.len(), rows).entered();
    injected_failure(FailPoint::Ntt)?;
    // SAFETY: EF is BinomialExtensionField<BabyBear, 4> (checked by the caller), #[repr(C)] over
    // [BabyBear; 4], so the values are 4 * len Montgomery words.
    let words =
        unsafe { std::slice::from_raw_parts(coeffs.as_ptr().cast::<u32>(), coeffs.len() * 4) };
    let src = ctx.buffer_view(words)?;
    // SAFETY: the GPU work finished inside; the codeword holds `rows` EF values.
    let out = unsafe { codeword_from(ctx, plan, mplan, &src, rows_per_query)? };
    drop(src);
    Ok(out)
}

/// The codeword of the extension coefficients in `src` and its tree, in one command buffer.
///
/// # Safety
/// `src` holds `2^log_n` extension values (the plan's `n` rows of 4 words), and `EF` is BabyBear's
/// degree-4 extension.
unsafe fn codeword_from<EF, D: Copy>(
    ctx: &'static MetalContext,
    plan: &NttPlan,
    mplan: Option<&merkle::MerklePlan>,
    src: &MetalBuffer,
    rows_per_query: usize,
) -> Result<Committed<EF, D>, MetalError> {
    let rows = 1usize << plan.log_big;
    let tw = twiddles(ctx)?;
    let bufs = CommitBufs::new(ctx, plan, mplan)?;
    let mut result = 0;
    let gpu = ctx.run(|batch| {
        result = encode_ntt(batch, plan, tw, src, [&bufs.passes[0], &bufs.passes[1]]);
        if let Some(tree) = &bufs.tree {
            merkle::encode_tree_in(batch, tree, &bufs.passes[result], 4, rows, rows_per_query);
        }
    })?;
    tracing::debug!(gpu_ms = gpu * 1e3, "whir_codeword_gpu");
    bufs.check_tree()?;
    // SAFETY: the GPU work finished; the codeword is `rows` extension values.
    Ok(unsafe { bufs.finish::<EF, D>(result, rows) })
}
