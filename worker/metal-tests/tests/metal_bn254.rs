//! openvm-metal: BN254 Poseidon2 on the GPU (the root proof's digests) must equal the CPU hasher
//! of the BabyBear + BN254 configuration bit for bit: the permutations, the Merkle layers, the
//! codewords and trees of the RS encoding, stacking and WHIR, and the commitment the prover sees.
//! A failed GPU step must leave the CPU result.
#![cfg(target_os = "macos")]

mod common;

use common::setup;
use openvm_stark_backend::{
    hasher::{Bn254Poseidon2Params, MerkleHasher},
    p3_field::{
        extension::BinomialExtensionField, BasedVectorSpace, PrimeCharacteristicRing, TwoAdicField,
    },
    p3_matrix::dense::RowMajorMatrix,
    p3_symmetric::Permutation,
    prover::{
        metal::{
            bn254_poseidon2_permute, ef4_codeword, gpu_hasher, merkle_layers, rs_commit,
            stack_commit, stats, test_hooks::set_fail_point, FailPoint, GpuHasher,
        },
        stacked_pcs::{rs_code_matrix, stacked_matrix, StackedLayout},
        ColMajorMatrix, MatrixDimensions, TraceCommitter,
    },
    StarkEngine, StarkProtocolConfig, SystemParams,
};
use openvm_stark_sdk::{
    config::{
        baby_bear_bn254_poseidon2::{
            BabyBearBn254Poseidon2Config, BabyBearBn254Poseidon2CpuEngine, Bn254Scalar, Digest,
        },
        bn254_poseidon2::{
            bn254_poseidon2_params, default_bn254_poseidon2_width2, default_bn254_poseidon2_width3,
        },
    },
    openvm_cpu_backend::{merkle::CpuMerkleTree, CpuDevice},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type EF = BinomialExtensionField<BabyBear, 4>;

/// The hasher of the default BN254 configuration, and the constants the GPU takes from it.
fn config() -> BabyBearBn254Poseidon2Config {
    BabyBearBn254Poseidon2Config::default_from_params(SystemParams::new_for_testing(10))
}

/// The memory words of field elements (4 little-endian 64-bit Montgomery limbs each).
fn words<const W: usize>(states: &[[Bn254Scalar; W]]) -> &[u32] {
    assert_eq!(std::mem::size_of::<Bn254Scalar>(), 32);
    // SAFETY: `Bn254Scalar` is 32 bytes of plain limbs (checked above); the GPU code reads the
    // same layout.
    unsafe { std::slice::from_raw_parts(states.as_ptr().cast::<u32>(), states.len() * W * 8) }
}

fn random_states<const W: usize>(rng: &mut StdRng, n: usize) -> Vec<[Bn254Scalar; W]> {
    (0..n)
        .map(|i| match i {
            0 => [Bn254Scalar::ZERO; W],
            1 => [Bn254Scalar::ONE; W],
            // p - 1 everywhere.
            2 => [-Bn254Scalar::ONE; W],
            3 => std::array::from_fn(|j| {
                [Bn254Scalar::ZERO, Bn254Scalar::ONE, -Bn254Scalar::ONE][j % 3]
            }),
            _ => std::array::from_fn(|_| rng.random()),
        })
        .collect()
}

#[test]
fn poseidon2_matches_plonky3() {
    let _guard = setup();
    let params = bn254_poseidon2_params();
    let mut rng = StdRng::seed_from_u64(1);

    let perm = default_bn254_poseidon2_width3();
    let mut states = random_states::<3>(&mut rng, 3000);
    let mut gpu = words(&states).to_vec();
    for s in &mut states {
        perm.permute_mut(s);
    }
    bn254_poseidon2_permute(&params, 3, &mut gpu).expect("Metal is on");
    assert!(gpu == words(&states), "width 3");

    let perm = default_bn254_poseidon2_width2();
    let mut states = random_states::<2>(&mut rng, 3000);
    let mut gpu = words(&states).to_vec();
    for s in &mut states {
        perm.permute_mut(s);
    }
    bn254_poseidon2_permute(&params, 2, &mut gpu).expect("Metal is on");
    assert!(gpu == words(&states), "width 2");
}

/// Random BabyBear values with the extremes 0, 1 and p - 1 first.
fn values(rng: &mut StdRng, len: usize) -> Vec<BabyBear> {
    let edges = [BabyBear::ZERO, BabyBear::ONE, -BabyBear::ONE];
    (0..len)
        .map(|i| edges.get(i).copied().unwrap_or_else(|| rng.random()))
        .collect()
}

/// The CPU backend's tree through the configuration's hasher: leaves hash rows, the first
/// log2(rows_per_query) layers pair digests `query_stride` apart, the rest pair neighbours.
fn reference_layers(
    hasher: &impl MerkleHasher<F = BabyBear, Digest = Digest>,
    vals: &[BabyBear],
    width: usize,
    height: usize,
    rpq: usize,
) -> Vec<Vec<Digest>> {
    let mut layer: Vec<Digest> = (0..height)
        .map(|r| hasher.hash_slice(&vals[r * width..(r + 1) * width]))
        .collect();
    let qs = height / rpq;
    for _ in 0..rpq.trailing_zeros() {
        layer = (0..layer.len() / 2)
            .map(|i| {
                let (x, y) = (i / qs, i % qs);
                hasher.compress(layer[2 * x * qs + y], layer[(2 * x + 1) * qs + y])
            })
            .collect();
    }
    let mut layers = vec![layer];
    while layers.last().unwrap().len() > 1 {
        let next = layers
            .last()
            .unwrap()
            .chunks_exact(2)
            .map(|p| hasher.compress(p[0], p[1]))
            .collect();
        layers.push(next);
    }
    layers
}

#[test]
fn the_config_declares_its_constants() {
    let _guard = setup();
    let config = config();
    let params: &Bn254Poseidon2Params = config.hasher().bn254_poseidon2().expect("declared");
    assert!(*params == bn254_poseidon2_params());
    assert!(matches!(
        gpu_hasher(config.hasher()),
        Some(GpuHasher::Bn254(_))
    ));
    // Permutations given without their constants are not run on the GPU.
    let config = BabyBearBn254Poseidon2Config::new_from_perms(
        SystemParams::new_for_testing(10),
        default_bn254_poseidon2_width3(),
        default_bn254_poseidon2_width2(),
    );
    assert!(config.hasher().bn254_poseidon2().is_none());
    assert!(gpu_hasher(config.hasher()).is_none());
}

#[test]
fn merkle_matches_the_cpu_hasher() {
    let _guard = setup();
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let mut rng = StdRng::seed_from_u64(2);
    // (width, log height, rows per query): widths around the 8-value chunk and the 16-value
    // block, and wide rows with several full blocks and a short tail.
    for (width, log_h, rpq) in [
        (1, 8, 1),
        (4, 10, 4),
        (7, 9, 2),
        (8, 10, 1),
        (9, 11, 8),
        (15, 8, 1),
        (16, 8, 1),
        (17, 9, 4),
        (18, 10, 16),
        (23, 8, 2),
        (24, 8, 1),
        (25, 8, 1),
        (31, 8, 4),
        (32, 8, 1),
        (33, 12, 16),
        (36, 8, 1),
        (100, 9, 4),
        (4, 14, 16),
    ] {
        let height = 1usize << log_h;
        let vals = values(&mut rng, width * height);
        let before = stats();
        let layers =
            merkle_layers::<BabyBear, Digest>(gpu, &vals, width, height, rpq).expect("Metal is on");
        let after = stats();
        assert_eq!(after.merkle_gpu - before.merkle_gpu, 1);
        assert_eq!(after.merkle_fallback, before.merkle_fallback);
        let cpu = reference_layers(config.hasher(), &vals, width, height, rpq);
        assert_eq!(
            layers.len(),
            cpu.len(),
            "layers, width {width}, height {height}"
        );
        for (k, (g, c)) in layers.iter().zip(&cpu).enumerate() {
            assert!(
                g == c,
                "layer {k}, width {width}, height {height}, rpq {rpq}"
            );
        }
    }
}

/// Rows of only 0 and p - 1 (the largest packed values), and all-equal rows.
#[test]
fn merkle_edge_values() {
    let _guard = setup();
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let edges = [BabyBear::ZERO, BabyBear::ONE, -BabyBear::ONE];
    for width in [1usize, 8, 9, 16, 17, 24, 25] {
        let height = 1usize << 8;
        for pattern in 0..4 {
            let vals: Vec<BabyBear> = (0..width * height)
                .map(|i| match pattern {
                    0 => edges[0],
                    1 => edges[2],
                    2 => edges[1 + i % 2],
                    _ => edges[(i / width + i) % 3],
                })
                .collect();
            let layers = merkle_layers::<BabyBear, Digest>(gpu, &vals, width, height, 2)
                .expect("Metal is on");
            let cpu = reference_layers(config.hasher(), &vals, width, height, 2);
            assert!(layers == cpu, "width {width}, pattern {pattern}");
        }
    }
}

/// The codeword of a column-major stacked matrix, row-major.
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
fn rs_commit_matches_the_cpu() {
    let _guard = setup();
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let mut rng = StdRng::seed_from_u64(10);
    // (log height, width, l_skip, log blowup, rows per query).
    for (log_h, width, l_skip, log_blowup, rpq) in [
        (6, 1, 2, 1, 1),
        (8, 9, 4, 1, 16),
        (12, 3, 4, 2, 4),
        (13, 19, 4, 1, 16),
        (10, 5, 0, 1, 2),
        (9, 18, 2, 4, 16),
    ] {
        let what = format!("log_h {log_h}, width {width}, l_skip {l_skip}, blowup 2^{log_blowup}");
        let height = 1usize << log_h;
        let evals = values(&mut rng, height * width);
        let cpu = reference_codeword(
            l_skip,
            log_blowup,
            &ColMajorMatrix::new(evals.clone(), width),
        );
        let codeword_height = height << log_blowup;
        let layers = reference_layers(config.hasher(), &cpu, width, codeword_height, rpq);

        let before = stats();
        let out = rs_commit::<BabyBear, Digest>(
            Some(gpu),
            &evals,
            height,
            width,
            l_skip,
            log_blowup,
            rpq,
        )
        .expect("Metal is on");
        let after = stats();
        assert_eq!(after.ntt_gpu - before.ntt_gpu, 1, "{what}");
        assert_eq!(after.merkle_gpu - before.merkle_gpu, 1, "{what}");
        assert!(out.rows[..] == cpu[..], "codeword, {what}");
        assert!(out.layers.unwrap().to_vecs() == layers, "layers, {what}");

        // No GPU hash: the codeword alone, no tree.
        let before = stats();
        let out =
            rs_commit::<BabyBear, Digest>(None, &evals, height, width, l_skip, log_blowup, rpq)
                .expect("Metal is on");
        let after = stats();
        assert_eq!(after.ntt_gpu - before.ntt_gpu, 1, "{what}");
        assert_eq!(after.merkle_gpu, before.merkle_gpu, "{what}");
        assert!(out.rows[..] == cpu[..], "codeword without a tree, {what}");
        assert!(out.layers.is_none());
    }
}

#[test]
fn ef4_codeword_matches_the_cpu() {
    let _guard = setup();
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let mut rng = StdRng::seed_from_u64(11);
    for (log_n, log_rows, rpq) in [(4, 8, 16), (6, 6, 2), (9, 13, 16), (5, 12, 4)] {
        let what = format!("{} coefficients, {} rows", 1 << log_n, 1 << log_rows);
        let coeffs: Vec<EF> = (0..1usize << log_n)
            .map(|_| EF::from_basis_coefficients_fn(|_| rng.random::<BabyBear>()))
            .collect();
        let g = EF::two_adic_generator(log_rows);
        let expected: Vec<EF> = g
            .powers()
            .take(1 << log_rows)
            .map(|x| coeffs.iter().rev().fold(EF::ZERO, |acc, &c| acc * x + c))
            .collect();
        let base: Vec<BabyBear> = expected
            .iter()
            .flat_map(|v| v.as_basis_coefficients_slice().to_vec())
            .collect();
        let layers = reference_layers(config.hasher(), &base, 4, 1 << log_rows, rpq);

        let out = ef4_codeword::<EF, Digest>(Some(gpu), &coeffs, log_rows, rpq)
            .unwrap_or_else(|| panic!("the GPU path declined: {what}"));
        assert!(out.rows[..] == expected[..], "codeword, {what}");
        assert!(out.layers.unwrap().to_vecs() == layers, "layers, {what}");
        let out = ef4_codeword::<EF, Digest>(None, &coeffs, log_rows, rpq).unwrap();
        assert!(
            out.rows[..] == expected[..],
            "codeword without a tree, {what}"
        );
        assert!(out.layers.is_none());
    }
}

fn random_traces(rng: &mut StdRng, shapes: &[(usize, usize)]) -> Vec<RowMajorMatrix<BabyBear>> {
    shapes
        .iter()
        .map(|&(log_h, width)| RowMajorMatrix::new(values(rng, width << log_h), width))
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

#[test]
fn stack_commit_matches_the_cpu() {
    let _guard = setup();
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let mut rng = StdRng::seed_from_u64(20);
    for (l_skip, n_stack, shapes, log_blowup, rpq) in [
        (
            4,
            10,
            vec![(12, 17), (10, 3), (5, 16), (3, 15), (0, 1)],
            1,
            16,
        ),
        (2, 12, vec![(10, 6), (9, 5), (6, 2)], 4, 16),
        (0, 13, vec![(13, 2), (9, 7), (0, 3)], 1, 4),
    ] {
        let what = format!("l_skip {l_skip}, n_stack {n_stack}, shapes {shapes:?}");
        let traces = random_traces(&mut rng, &shapes);
        let (q, layout) = reference(l_skip, n_stack, &traces);
        let views: Vec<(&[BabyBear], usize)> =
            traces.iter().map(|t| (&t.values[..], t.width)).collect();
        let expected = reference_codeword(l_skip, log_blowup, &q);
        let layers = reference_layers(
            config.hasher(),
            &expected,
            q.width(),
            q.height() << log_blowup,
            rpq,
        );
        for hash in [Some(gpu), None] {
            let out = stack_commit::<BabyBear, Digest>(hash, &views, &layout, log_blowup, rpq)
                .unwrap_or_else(|| panic!("the GPU path declined: {what}"));
            assert!(out.matrix[..] == q.values[..], "stacked matrix, {what}");
            assert!(out.codeword[..] == expected[..], "codeword, {what}");
            match (hash, out.layers) {
                (Some(_), Some(l)) => assert!(l.to_vecs() == layers, "layers, {what}"),
                (None, None) => {}
                (hash, l) => panic!("{what}: hash {} but layers {}", hash.is_some(), l.is_some()),
            }
        }
    }
}

fn engine(log_trace_height: usize) -> BabyBearBn254Poseidon2CpuEngine {
    StarkEngine::new(SystemParams::new_for_testing(log_trace_height))
}

/// The prover's view of a commitment: root, stacked matrix, opened rows and paths equal the
/// reference tree's.
fn check_commit(
    engine: &BabyBearBn254Poseidon2CpuEngine,
    traces: &[RowMajorMatrix<BabyBear>],
    rng: &mut StdRng,
) {
    let params = engine.config().params();
    let (l_skip, n_stack, log_blowup) = (params.l_skip, params.n_stack, params.log_blowup);
    let rpq = 1 << params.k_whir();
    let (q, _) = reference(l_skip, n_stack, traces);
    let expected = reference_codeword(l_skip, log_blowup, &q);
    let layers = reference_layers(
        engine.config().hasher(),
        &expected,
        q.width(),
        q.height() << log_blowup,
        rpq,
    );

    let device = CpuDevice::new(engine.config().clone());
    let refs: Vec<_> = traces.iter().collect();
    let (root, data) = device.commit(&refs).unwrap();
    assert!(root == layers.last().unwrap()[0]);
    assert!(data.matrix.values[..] == q.values[..], "stacked matrix");
    assert!(
        data.tree.backing_matrix().values[..] == expected[..],
        "codeword"
    );
    assert!(data.tree.digest_layers().to_vecs() == layers, "layers");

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
        assert!(
            data.tree.query_merkle_proof(i).unwrap() == host.query_merkle_proof(i).unwrap(),
            "proof {i}"
        );
    }
    assert!(data.tree.get_opened_rows(stride).is_err());
    assert!(data.tree.query_merkle_proof(stride).is_err());
}

#[test]
fn device_commit_reads_like_a_host_commit() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(31);
    let e = engine(10);
    let traces = random_traces(&mut rng, &[(10, 17), (8, 3), (3, 15), (0, 2)]);
    let before = stats();
    check_commit(&e, &traces, &mut rng);
    let after = stats();
    assert_eq!(after.ntt_gpu - before.ntt_gpu, 1);
    assert_eq!(after.merkle_gpu - before.merkle_gpu, 1);
    assert_eq!(after.ntt_fallback, before.ntt_fallback);
}

/// A failed GPU hash or RS encoding leaves the CPU commitment (the same root), counted as a
/// fallback, and the next commit runs on the GPU again.
#[test]
fn failed_gpu_steps_fall_back_to_the_cpu() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(32);
    let e = engine(10);
    let traces = random_traces(&mut rng, &[(10, 9), (7, 4), (3, 3)]);
    for point in [FailPoint::Bn254Hash, FailPoint::Ntt, FailPoint::Stack] {
        set_fail_point(point);
        let before = stats();
        check_commit(&e, &traces, &mut rng);
        let after = stats();
        set_fail_point(FailPoint::None);
        // The commit is tried again on the CPU path (which may fail the same way).
        assert!(after.ntt_fallback > before.ntt_fallback, "{point:?}");
    }
    let before = stats();
    check_commit(&e, &traces, &mut rng);
    let after = stats();
    assert_eq!(after.ntt_gpu - before.ntt_gpu, 1);
    assert_eq!(after.merkle_gpu - before.merkle_gpu, 1);

    // A failed standalone tree returns `None`.
    let config = config();
    let gpu = gpu_hasher(config.hasher()).unwrap();
    let vals = values(&mut rng, 8 << 10);
    let good = merkle_layers::<BabyBear, Digest>(gpu, &vals, 8, 1 << 10, 4).unwrap();
    set_fail_point(FailPoint::Bn254Hash);
    let before = stats();
    assert!(merkle_layers::<BabyBear, Digest>(gpu, &vals, 8, 1 << 10, 4).is_none());
    set_fail_point(FailPoint::None);
    assert_eq!(stats().merkle_fallback - before.merkle_fallback, 1);
    assert!(merkle_layers::<BabyBear, Digest>(gpu, &vals, 8, 1 << 10, 4).unwrap() == good);
}

/// Proof-of-work grinding of the BN254 transcript on the GPU finds the smallest witness the
/// transcript accepts, whatever was observed before (every absorb slot and pending count), and
/// leaves the transcript where checking that witness would.
#[test]
fn grind_finds_the_smallest_witness() {
    use openvm_stark_backend::FiatShamirTranscript;
    use openvm_stark_sdk::config::baby_bear_bn254_poseidon2::default_transcript;

    type SC = BabyBearBn254Poseidon2Config;
    let _guard = setup();
    std::env::set_var("OPENVM_METAL_GRIND_MIN_BITS", "1");
    // Building the engine declares the constants of the transcript's permutation.
    let _engine = engine(10);
    let mut rng = StdRng::seed_from_u64(40);
    for observed in 0..20 {
        for bits in [1, 5, 9, 12] {
            let mut transcript = default_transcript();
            for _ in 0..observed {
                FiatShamirTranscript::<SC>::observe(&mut transcript, rng.random::<BabyBear>());
            }
            // Samples in between move the sponge's squeeze position.
            if observed % 3 == 0 {
                let _ = FiatShamirTranscript::<SC>::sample(&mut transcript);
            }
            let expected = (0u32..)
                .find(|&w| {
                    FiatShamirTranscript::<SC>::check_witness(
                        &mut transcript.clone(),
                        bits,
                        BabyBear::new(w),
                    )
                })
                .unwrap();

            let before = stats();
            let mut gpu = transcript.clone();
            let witness = FiatShamirTranscript::<SC>::grind(&mut gpu, bits);
            let after = stats();
            assert_eq!(after.grind_gpu - before.grind_gpu, 1, "{observed} {bits}");
            assert_eq!(after.grind_fallback, before.grind_fallback);
            assert_eq!(
                witness,
                BabyBear::new(expected),
                "{observed} observed, {bits} bits"
            );
            // `grind` advances the transcript past the witness, as checking it does.
            let mut cpu = transcript.clone();
            assert!(FiatShamirTranscript::<SC>::check_witness(
                &mut cpu, bits, witness
            ));
            assert_eq!(
                FiatShamirTranscript::<SC>::sample(&mut gpu),
                FiatShamirTranscript::<SC>::sample(&mut cpu)
            );
        }
    }

    // A failed search leaves a valid witness from the CPU, counted as a fallback.
    let mut transcript = default_transcript();
    FiatShamirTranscript::<SC>::observe(&mut transcript, BabyBear::new(7));
    set_fail_point(FailPoint::Grind);
    let before = stats();
    let witness = FiatShamirTranscript::<SC>::grind(&mut transcript.clone(), 8);
    let after = stats();
    set_fail_point(FailPoint::None);
    assert_eq!(after.grind_fallback - before.grind_fallback, 1);
    assert!(FiatShamirTranscript::<SC>::check_witness(
        &mut transcript,
        8,
        witness
    ));
}
