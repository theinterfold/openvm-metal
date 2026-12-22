//! openvm-metal: the GPU trace commit (stacking, RS encoding, Merkle tree, all in pooled buffers)
//! must equal the CPU stacking and the reference codeword and layers word for word, and the
//! commitment it hands to the prover must read like a host one.
#![cfg(target_os = "macos")]

mod common;

use common::{reference_layers, setup};
use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    p3_matrix::dense::RowMajorMatrix,
    prover::{
        metal::{stack_commit, stats, GpuHasher},
        stacked_pcs::{rs_code_matrix, stacked_matrix, StackedLayout},
        ColMajorMatrix, MatrixDimensions, TraceCommitter,
    },
    StarkEngine, StarkProtocolConfig, SystemParams,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine,
    openvm_cpu_backend::{merkle::CpuMerkleTree, CpuDevice},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type Digest = [BabyBear; 8];

/// Small codewords are not for the GPU by default.
fn init() -> std::sync::MutexGuard<'static, ()> {
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    setup()
}

/// Pooled buffers that hold 0xFFFFFFFF in every word, so a word the GPU path forgets to write is
/// caught: every size the commit may ask for is in the pool afterwards.
fn poison() {
    let ctx = openvm_metal_common::context().expect("Metal is on");
    let mut held = Vec::new();
    let mut bytes = 1usize << 14;
    while bytes <= 1 << 28 {
        let buf = ctx.pooled(bytes).unwrap();
        // SAFETY: a pooled buffer no GPU work uses; `bytes` is a whole number of pages.
        unsafe { std::ptr::write_bytes(buf.contents(), 0xFF, bytes) };
        held.push(buf);
        bytes = (bytes * 3 / 2).next_multiple_of(1 << 14);
    }
}

fn random_traces(rng: &mut StdRng, shapes: &[(usize, usize)]) -> Vec<RowMajorMatrix<BabyBear>> {
    shapes
        .iter()
        .map(|&(log_h, width)| {
            // Edge values first: 0, 1, p - 1.
            let edges = [BabyBear::ZERO, BabyBear::ONE, -BabyBear::ONE];
            let values = (0..width << log_h)
                .map(|i| edges.get(i).copied().unwrap_or_else(|| rng.random()))
                .collect();
            RowMajorMatrix::new(values, width)
        })
        .collect()
}

/// `stacked_matrix` of the traces, and the layout.
fn reference(
    l_skip: usize,
    n_stack: usize,
    traces: &[RowMajorMatrix<BabyBear>],
) -> (ColMajorMatrix<BabyBear>, StackedLayout) {
    let cols: Vec<ColMajorMatrix<BabyBear>> =
        traces.iter().map(ColMajorMatrix::from_row_major).collect();
    let refs: Vec<_> = cols.iter().collect();
    stacked_matrix(l_skip, n_stack, &refs).unwrap()
}

/// The row-major codeword of a column-major stacked matrix.
fn reference_codeword(
    l_skip: usize,
    log_blowup: usize,
    q: &ColMajorMatrix<BabyBear>,
) -> Vec<BabyBear> {
    let cw = rs_code_matrix(l_skip, log_blowup, q).unwrap();
    let (height, width) = (q.height() << log_blowup, q.width());
    (0..height * width)
        .map(|i| cw.values[(i % width) * height + i / width])
        .collect()
}

#[test]
fn stack_commit_matches_reference() {
    let _guard = init();
    let mut rng = StdRng::seed_from_u64(30);
    // (l_skip, n_stack, (log height, width) sorted by height, log blowup, rows per query)
    let cases: Vec<(usize, usize, Vec<(usize, usize)>, usize, usize)> = vec![
        // One full column, no padding.
        (4, 9, vec![(13, 1)], 1, 16),
        // Widths 17 and 300, columns crossed, short traces (below, at and just above 2^l_skip).
        (
            4,
            9,
            vec![
                (12, 17),
                (10, 300),
                (5, 16),
                (4, 17),
                (3, 15),
                (2, 16),
                (0, 1),
            ],
            1,
            16,
        ),
        // A partly filled last column and a width of 1 on the GPU.
        (4, 12, vec![(16, 1), (14, 15), (12, 16)], 1, 16),
        // No skip at all, and a skip as large as the chunk map allows.
        (0, 13, vec![(13, 2), (9, 17), (0, 3)], 1, 4),
        (5, 8, vec![(13, 3), (11, 16), (4, 15), (1, 1)], 2, 8),
        // Everything strided and tiny: the host stacks it, the tail is zero.
        (4, 9, vec![(3, 5), (3, 2), (2, 1)], 2, 16),
    ];
    for (l_skip, n_stack, shapes, log_blowup, rpq) in cases {
        let what = format!("l_skip {l_skip}, n_stack {n_stack}, shapes {shapes:?}");
        let traces = random_traces(&mut rng, &shapes);
        let (q, layout) = reference(l_skip, n_stack, &traces);
        let views: Vec<(&[BabyBear], usize)> =
            traces.iter().map(|t| (&t.values[..], t.width)).collect();

        poison();
        let before = stats();
        let out = stack_commit::<BabyBear, Digest>(
            Some(GpuHasher::baby_bear()),
            &views,
            &layout,
            log_blowup,
            rpq,
        )
        .unwrap_or_else(|| panic!("the GPU path declined: {what}"));
        let after = stats();
        assert_eq!(after.ntt_gpu - before.ntt_gpu, 1, "{what}");
        assert_eq!(after.merkle_gpu - before.merkle_gpu, 1, "{what}");
        assert_eq!(after.ntt_fallback, before.ntt_fallback, "{what}");

        assert!(out.matrix.is_metal() && out.codeword.is_metal(), "{what}");
        assert!(out.matrix[..] == q.values[..], "stacked matrix, {what}");
        let expected = reference_codeword(l_skip, log_blowup, &q);
        assert!(out.codeword[..] == expected[..], "codeword, {what}");
        let codeword_height = q.height() << log_blowup;
        let layers = reference_layers(&expected, q.width(), codeword_height, rpq);
        assert!(
            out.layers.unwrap().to_vecs() == layers,
            "Merkle layers, {what}"
        );
    }
}

fn engine(log_trace_height: usize) -> BabyBearPoseidon2CpuEngine {
    StarkEngine::new(SystemParams::new_for_testing(log_trace_height))
}

/// The prover's view of a commitment must equal the host one: root, stacked matrix, opened rows
/// and authentication paths. `big` shapes run on the GPU, small ones on the CPU.
fn check_commit(
    engine: &BabyBearPoseidon2CpuEngine,
    traces: &[RowMajorMatrix<BabyBear>],
    gpu: bool,
    rng: &mut StdRng,
) -> openvm_stark_sdk::openvm_cpu_backend::CpuStackedPcsData<BabyBear, Digest> {
    let params = engine.config().params();
    let (l_skip, n_stack, log_blowup) = (params.l_skip, params.n_stack, params.log_blowup);
    let rpq = 1 << params.k_whir();
    let (q, _) = reference(l_skip, n_stack, traces);
    let expected = reference_codeword(l_skip, log_blowup, &q);
    let layers = reference_layers(&expected, q.width(), q.height() << log_blowup, rpq);

    let device = CpuDevice::new(engine.config().clone());
    let refs: Vec<_> = traces.iter().collect();
    let (root, data) = device.commit(&refs).unwrap();
    assert_eq!(data.matrix.values.is_metal(), gpu);
    if gpu {
        // The stacked matrix starts its pooled buffer, so the GPU binds it without a copy.
        let ctx = openvm_metal_common::context().unwrap();
        let v = &data.matrix.values;
        // SAFETY: BabyBear is a repr(transparent) u32.
        let words = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), v.len()) };
        assert!(!ctx.buffer_view(words).unwrap().is_copy());
    }
    assert_eq!(data.tree.backing_matrix().values.is_metal(), gpu);
    assert_eq!(root, layers.last().unwrap()[0]);
    assert!(data.matrix.values[..] == q.values[..], "stacked matrix");
    assert_eq!(data.matrix.width(), q.width());

    // SAFETY: the reference layers are the Merkle tree of the reference codeword.
    let host = unsafe {
        CpuMerkleTree::from_raw_parts(
            RowMajorMatrix::new(expected, q.width()),
            layers.clone(),
            rpq,
        )
    };
    let stride = host.query_stride();
    let mut indices = vec![0, stride - 1];
    indices.extend((0..8).map(|_| rng.random_range(0..stride)));
    for i in indices {
        assert_eq!(
            data.tree.get_opened_rows(i).unwrap(),
            host.get_opened_rows(i).unwrap(),
            "opened rows {i}"
        );
        assert_eq!(
            data.tree.query_merkle_proof(i).unwrap(),
            host.query_merkle_proof(i).unwrap(),
            "proof {i}"
        );
    }
    assert!(data.tree.get_opened_rows(stride).is_err());
    assert!(data.tree.query_merkle_proof(stride).is_err());
    data
}

#[test]
fn device_commit_reads_like_a_host_commit() {
    let _guard = init();
    let mut rng = StdRng::seed_from_u64(31);
    poison();
    // GPU: stacked height 2^10, a trace crossing columns, short traces.
    let e = engine(10);
    let traces = random_traces(&mut rng, &[(10, 17), (8, 3), (3, 15), (0, 2)]);
    check_commit(&e, &traces, true, &mut rng);
    // CPU (the codeword is below the GPU size): the parallel host stacking.
    let e = engine(4);
    let traces = random_traces(&mut rng, &[(4, 3), (2, 5), (0, 1)]);
    check_commit(&e, &traces, false, &mut rng);
}

/// Two commitments alive at once, and a third made after one is dropped: none may change.
#[test]
fn commitments_do_not_share_buffers() {
    let _guard = init();
    let mut rng = StdRng::seed_from_u64(32);
    let e = engine(10);
    let a = random_traces(&mut rng, &[(10, 9), (6, 4)]);
    let b = random_traces(&mut rng, &[(10, 5), (9, 7), (2, 3)]);
    let data_a = check_commit(&e, &a, true, &mut rng);
    let data_b = check_commit(&e, &b, true, &mut rng);
    let snapshot =
        |d: &openvm_stark_sdk::openvm_cpu_backend::CpuStackedPcsData<BabyBear, Digest>| {
            (
                d.matrix.values.to_vec(),
                d.tree.backing_matrix().values.to_vec(),
                d.tree.digest_layers().to_vecs(),
            )
        };
    let (sa, sb) = (snapshot(&data_a), snapshot(&data_b));
    poison();
    let c = random_traces(&mut rng, &[(10, 11)]);
    let data_c = check_commit(&e, &c, true, &mut rng);
    assert!(snapshot(&data_a) == sa, "first commitment changed");
    assert!(snapshot(&data_b) == sb, "second commitment changed");
    drop(data_b);
    let _ = check_commit(&e, &c, true, &mut rng);
    assert!(
        snapshot(&data_a) == sa,
        "first commitment changed after a drop"
    );
    drop(data_c);
}
