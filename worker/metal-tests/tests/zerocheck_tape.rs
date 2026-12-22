//! openvm-metal: the GPU tape interpreter (`zc_eval_tape`) against the fused CPU pass and the
//! original code, round by round, on random DAGs: aliases, duplicate and constant roots, public
//! values, rotations, selectors, a preprocessed and a cached part, interactions, lifted heights.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    air_builders::symbolic::{
        symbolic_variable::{Entry, SymbolicVariable},
        SymbolicConstraintsDag, SymbolicExpressionDag, SymbolicExpressionNode as N,
    },
    interaction::Interaction,
    p3_field::PrimeCharacteristicRing,
    p3_matrix::dense::RowMajorMatrix,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::{BabyBearPoseidon2Config as SC, EF},
    openvm_cpu_backend::logup_zerocheck::testing::{
        check_gpu_round0, check_gpu_rounds, Round0Outcome, RoundsCase, RoundsChallenges,
        RoundsOutcome,
    },
    p3_baby_bear::BabyBear as F,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

struct Shape {
    /// Widths of the parts: the preprocessed trace first if `has_preprocessed`, the cached mains,
    /// then the common main.
    widths: Vec<usize>,
    has_preprocessed: bool,
    needs_next: bool,
    n_public: usize,
}

/// A random DAG with degree at most `max_deg` at every node.
fn random_dag(
    rng: &mut StdRng,
    shape: &Shape,
    max_deg: usize,
) -> (SymbolicConstraintsDag<F>, Vec<F>) {
    let mut nodes: Vec<N<F>> = Vec::new();
    let mut deg: Vec<usize> = Vec::new();
    let public: Vec<F> = (0..shape.n_public).map(|_| rng.random()).collect();
    let n_main = shape.widths.len() - usize::from(shape.has_preprocessed);
    let n_leaves = rng.random_range(3..14);
    for _ in 0..n_leaves {
        let offset = usize::from(shape.needs_next && rng.random_bool(0.4));
        let part = rng.random_range(0..shape.widths.len());
        let (entry, width) = if shape.has_preprocessed && part == 0 {
            (Entry::Preprocessed { offset }, shape.widths[0])
        } else {
            let part_index = part - usize::from(shape.has_preprocessed);
            debug_assert!(part_index < n_main);
            (Entry::Main { part_index, offset }, shape.widths[part])
        };
        nodes.push(N::Variable(SymbolicVariable::new(
            entry,
            rng.random_range(0..width),
        )));
        deg.push(1);
    }
    for leaf in [N::IsFirstRow, N::IsLastRow, N::IsTransition] {
        if rng.random_bool(0.5) {
            nodes.push(leaf);
            deg.push(1);
        }
    }
    for c in [0u32, 1, 2, 5] {
        if rng.random_bool(0.5) {
            nodes.push(N::Constant(F::from_u32(c)));
            deg.push(0);
        }
    }
    for i in 0..shape.n_public {
        if rng.random_bool(0.7) {
            nodes.push(N::Variable(SymbolicVariable::new(Entry::Public, i)));
            deg.push(0);
        }
    }
    let n_ops = rng.random_range(5..70);
    for _ in 0..n_ops {
        let len = nodes.len();
        let (a, b) = (rng.random_range(0..len), rng.random_range(0..len));
        let (node, d) = match rng.random_range(0..10) {
            0..=2 => (
                N::Add {
                    left_idx: a,
                    right_idx: b,
                    degree_multiple: deg[a].max(deg[b]),
                },
                deg[a].max(deg[b]),
            ),
            3..=4 => (
                N::Sub {
                    left_idx: a,
                    right_idx: b,
                    degree_multiple: deg[a].max(deg[b]),
                },
                deg[a].max(deg[b]),
            ),
            5 => (
                N::Neg {
                    idx: a,
                    degree_multiple: deg[a],
                },
                deg[a],
            ),
            _ => {
                if deg[a] + deg[b] > max_deg {
                    continue;
                }
                (
                    N::Mul {
                        left_idx: a,
                        right_idx: b,
                        degree_multiple: deg[a] + deg[b],
                    },
                    deg[a] + deg[b],
                )
            }
        };
        nodes.push(node);
        deg.push(d);
    }
    let len = nodes.len();
    let n_roots = rng.random_range(0..8);
    let mut constraint_idx: Vec<usize> = (0..n_roots).map(|_| rng.random_range(0..len)).collect();
    if let Some(&first) = constraint_idx.first() {
        // A duplicate root.
        constraint_idx.push(first);
    }
    let n_int = rng.random_range(0..6);
    let interactions = (0..n_int)
        .map(|i| Interaction {
            message: (0..rng.random_range(1..6))
                .map(|_| rng.random_range(0..len))
                .collect(),
            count: rng.random_range(0..len),
            bus_index: (i % 3) as u16,
            count_weight: 1,
        })
        .collect();
    (
        SymbolicConstraintsDag {
            constraints: SymbolicExpressionDag {
                nodes,
                constraint_idx,
            },
            interactions,
        },
        public,
    )
}

fn run_case(
    rng: &mut StdRng,
    l_skip: usize,
    log_height: usize,
    shape: &Shape,
    sp_deg: usize,
    corrupt_gpu: bool,
) -> Result<RoundsOutcome, String> {
    let height = 1usize << log_height;
    let (dag, public_values) = random_dag(rng, shape, sp_deg);
    let parts = shape
        .widths
        .iter()
        .map(|&w| RowMajorMatrix::new((0..w * height).map(|_| rng.random::<F>()).collect(), w))
        .collect();
    let n = log_height.saturating_sub(l_skip);
    let ch = RoundsChallenges::<EF> {
        xi: (0..l_skip + n).map(|_| rng.random()).collect(),
        r: (0..=n).map(|_| rng.random()).collect(),
        lambda: rng.random(),
        beta: rng.random(),
        eq_3bs: (0..dag.interactions.len()).map(|_| rng.random()).collect(),
    };
    let case = RoundsCase::<SC> {
        dag: &dag,
        public_values,
        parts,
        has_preprocessed: shape.has_preprocessed,
        needs_next: shape.needs_next,
        l_skip,
        sp_deg,
        corrupt_gpu,
    };
    check_gpu_rounds::<SC>(&case, &ch)
}

fn switches() {
    std::env::set_var("OPENVM_METAL_ZEROCHECK_MIN_ROWS", "1");
    std::env::remove_var("OPENVM_METAL_ZEROCHECK_EVAL");
}

#[test]
fn random_dags_match_the_cpu() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(5);
    let (mut gpu_rounds, mut compiled, mut declined) = (0, 0, 0);
    for case in 0..400 {
        let l_skip = rng.random_range(1..5);
        // Lifted traces (below 2^l_skip rows) and up to 6 MLE rounds.
        let log_height = rng.random_range(0..l_skip + 7);
        let has_preprocessed = rng.random_bool(0.3);
        let n_cached = rng.random_range(0..2);
        let widths: Vec<usize> = (0..usize::from(has_preprocessed) + n_cached + 1)
            .map(|_| rng.random_range(1..9))
            .collect();
        let shape = Shape {
            widths,
            has_preprocessed,
            needs_next: rng.random_bool(0.5),
            n_public: rng.random_range(0..3),
        };
        let sp_deg = rng.random_range(2..5);
        match run_case(&mut rng, l_skip, log_height, &shape, sp_deg, false) {
            Ok(outcome) => {
                compiled += 1;
                let n = log_height.saturating_sub(l_skip);
                // The GPU takes every trace the program fits; a trace the kernels cannot hold
                // (here: only an empty tape) is evaluated by the CPU alone.
                assert!(
                    outcome.gpu_rounds == 0 || outcome.gpu_rounds == n,
                    "case {case}"
                );
                if outcome.gpu_rounds == 0 && n > 0 {
                    declined += 1;
                }
                gpu_rounds += outcome.gpu_rounds;
            }
            // A DAG the compiler refuses (e.g. a rotation without `needs_next`) is not for the
            // fused pass either.
            Err(e) if e == "the program does not compile" => {}
            Err(e) => panic!("case {case} (l_skip {l_skip}, height 2^{log_height}): {e}"),
        }
    }
    assert!(compiled > 300, "{compiled} compiled cases");
    assert!(
        gpu_rounds > 500,
        "{gpu_rounds} GPU rounds ({declined} declined)"
    );
}

/// A wrong GPU weight must show up as a difference.
#[test]
fn a_wrong_gpu_weight_is_caught() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(6);
    let shape = Shape {
        widths: vec![6, 4],
        has_preprocessed: true,
        needs_next: true,
        n_public: 1,
    };
    let mut caught = 0;
    let mut ran = 0;
    for _ in 0..40 {
        match run_case(&mut rng, 3, 8, &shape, 3, true) {
            Err(e) if e.contains("GPU") && e.contains("differs") => caught += 1,
            Err(e) if e == "the program does not compile" => {}
            Err(e) => panic!("unexpected: {e}"),
            // A DAG without roots has no weight to corrupt.
            Ok(_) => {}
        }
        ran += 1;
    }
    assert!(caught > 10, "{caught} of {ran} corrupted runs were caught");
}

fn run_round0_case(
    rng: &mut StdRng,
    l_skip: usize,
    log_height: usize,
    shape: &Shape,
    d: usize,
    corrupt_gpu: bool,
) -> Result<Round0Outcome, String> {
    let height = 1usize << log_height;
    let (dag, public_values) = random_dag(rng, shape, d);
    let parts = shape
        .widths
        .iter()
        .map(|&w| RowMajorMatrix::new((0..w * height).map(|_| rng.random::<F>()).collect(), w))
        .collect();
    let n = log_height.saturating_sub(l_skip);
    let ch = RoundsChallenges::<EF> {
        xi: (0..l_skip + n).map(|_| rng.random()).collect(),
        r: vec![],
        lambda: rng.random(),
        beta: rng.random(),
        eq_3bs: (0..dag.interactions.len()).map(|_| rng.random()).collect(),
    };
    let case = RoundsCase::<SC> {
        dag: &dag,
        public_values,
        parts,
        has_preprocessed: shape.has_preprocessed,
        needs_next: shape.needs_next,
        l_skip,
        sp_deg: d,
        corrupt_gpu,
    };
    check_gpu_round0::<SC>(&case, &ch)
}

fn random_shape(rng: &mut StdRng) -> Shape {
    let has_preprocessed = rng.random_bool(0.3);
    let n_cached = rng.random_range(0..2);
    Shape {
        widths: (0..usize::from(has_preprocessed) + n_cached + 1)
            .map(|_| rng.random_range(1..9))
            .collect(),
        has_preprocessed,
        needs_next: rng.random_bool(0.5),
        n_public: rng.random_range(0..3),
    }
}

#[test]
fn random_round0_matches_the_cpu() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(8);
    let (mut compiled, mut gpu, mut fused) = (0, 0, 0);
    for case in 0..300 {
        // l_skip 1 and 5 are not for the GPU kernels; lifted traces and up to 6 MLE rounds.
        let l_skip = rng.random_range(1..6);
        let log_height = rng.random_range(0..l_skip + 7);
        let shape = random_shape(&mut rng);
        let d = rng.random_range(2..5);
        match run_round0_case(&mut rng, l_skip, log_height, &shape, d, false) {
            Ok(outcome) => {
                compiled += 1;
                gpu += usize::from(outcome.gpu);
                fused += usize::from(outcome.fused);
                assert!(
                    !outcome.gpu || (2..=4).contains(&l_skip),
                    "case {case}: the GPU took l_skip {l_skip}"
                );
            }
            Err(e) if e == "the program does not compile" => {}
            Err(e) => panic!("case {case} (l_skip {l_skip}, height 2^{log_height}): {e}"),
        }
    }
    assert!(compiled > 200, "{compiled} compiled cases");
    assert!(fused > 100, "{fused} fused cases");
    assert!(gpu > 80, "{gpu} GPU cases");
}

#[test]
fn a_wrong_round0_weight_is_caught() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(9);
    let shape = Shape {
        widths: vec![6, 4],
        has_preprocessed: true,
        needs_next: true,
        n_public: 1,
    };
    let mut caught = 0;
    for _ in 0..40 {
        match run_round0_case(&mut rng, 3, 8, &shape, 3, true) {
            Err(e) if e.contains("GPU") && e.contains("differs") => caught += 1,
            Err(e) if e == "the program does not compile" => {}
            Err(e) => panic!("unexpected: {e}"),
            Ok(_) => {}
        }
    }
    assert!(caught > 10, "{caught} corrupted runs were caught");
}

/// A trace too wide for the kernels (150 inputs): round 0 and the MLE rounds are the CPU's, and
/// still match the original code.
#[test]
fn wide_programs_stay_on_the_cpu() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(10);
    let width = 150;
    let mut nodes: Vec<N<F>> = (0..width)
        .map(|c| {
            N::Variable(SymbolicVariable::new(
                Entry::Main {
                    part_index: 0,
                    offset: 0,
                },
                c,
            ))
        })
        .collect();
    // sum of all columns, and its product with column 0.
    let mut sum = 0;
    for c in 1..width {
        nodes.push(N::Add {
            left_idx: sum,
            right_idx: c,
            degree_multiple: 1,
        });
        sum = nodes.len() - 1;
    }
    nodes.push(N::Mul {
        left_idx: sum,
        right_idx: 0,
        degree_multiple: 2,
    });
    let product = nodes.len() - 1;
    let dag = SymbolicConstraintsDag {
        constraints: SymbolicExpressionDag {
            nodes,
            constraint_idx: vec![sum, product],
        },
        interactions: vec![Interaction {
            message: vec![sum, 1],
            count: 0,
            bus_index: 0,
            count_weight: 1,
        }],
    };
    let (l_skip, log_height) = (4, 9);
    let height = 1usize << log_height;
    let n = log_height - l_skip;
    let ch = RoundsChallenges::<EF> {
        xi: (0..l_skip + n).map(|_| rng.random()).collect(),
        r: (0..=n).map(|_| rng.random()).collect(),
        lambda: rng.random(),
        beta: rng.random(),
        eq_3bs: vec![rng.random()],
    };
    let case = RoundsCase::<SC> {
        dag: &dag,
        public_values: vec![],
        parts: vec![RowMajorMatrix::new(
            (0..width * height).map(|_| rng.random::<F>()).collect(),
            width,
        )],
        has_preprocessed: false,
        needs_next: false,
        l_skip,
        sp_deg: 3,
        corrupt_gpu: false,
    };
    let rounds = check_gpu_rounds::<SC>(&case, &ch).unwrap();
    assert!(rounds.fused);
    assert_eq!(rounds.gpu_rounds, 0, "150 input registers do not fit the kernel");
    let round0 = check_gpu_round0::<SC>(&case, &ch).unwrap();
    assert!(round0.fused);
    assert!(!round0.gpu, "150 columns do not fit threadgroup memory");
}
