//! A job queue for the application stage and the aggregation tree.
//!
//! Segment jobs come from one producer. Aggregation nodes become ready when all their children
//! are done, so a leaf can start while later segments are still being proved. The tree is the one
//! `AggProver::prove_vm` builds: layer 1 holds the leaf proofs (`leaf` application proofs each),
//! layer 2 the internal-for-leaf proofs, layer 3 the first internal-recursive proofs, and every
//! further layer repeats the recursive step until one proof is left. Every other layer groups
//! `internal` children. Children are always taken in tree order, so the statement proved does not
//! depend on completion order.
//!
//! The scheduler is independent of the proof system: `Executor` supplies the work.

use std::{
    collections::VecDeque,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Condvar, Mutex},
};

use eyre::{eyre, Result};

/// How many children one aggregation node takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fanout {
    pub leaf: usize,
    pub internal: usize,
}

impl Fanout {
    pub fn validate(&self) -> Result<()> {
        if self.leaf == 0 || self.internal < 2 {
            return Err(eyre!(
                "The aggregation tree needs at least 1 leaf child and 2 internal children, got {} and {}",
                self.leaf,
                self.internal
            ));
        }
        Ok(())
    }

    fn of_layer(&self, layer: usize) -> usize {
        if layer == 1 {
            self.leaf
        } else {
            self.internal
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    /// Children are application proofs.
    Leaf,
    /// Children are leaf proofs.
    InternalForLeaf,
    /// Children are internal-for-leaf proofs (`first`) or recursive proofs.
    InternalRecursive { first: bool },
}

impl NodeKind {
    fn of_layer(layer: usize) -> Self {
        match layer {
            1 => Self::Leaf,
            2 => Self::InternalForLeaf,
            3 => Self::InternalRecursive { first: true },
            _ => Self::InternalRecursive { first: false },
        }
    }
}

/// An aggregation node whose children are done. The children are moved out of the scheduler.
pub struct Node<P> {
    pub layer: usize,
    pub idx: usize,
    pub kind: NodeKind,
    pub children: Vec<P>,
}

/// What `AggProver::prove_vm` reports besides the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeMeta {
    pub internal_recursive_layer: u32,
    /// Index of the last internal node, counting layer by layer in tree order.
    pub internal_node_idx: u32,
}

enum Slot<P> {
    Pending,
    Running,
    Done(P),
    Taken,
}

/// The aggregation tree as it fills in. `layers[0]` holds the application proofs.
pub struct AggState<P> {
    fan: Fanout,
    total: Option<usize>,
    layers: Vec<Vec<Slot<P>>>,
}

impl<P> AggState<P> {
    pub fn new(fan: Fanout) -> Self {
        Self {
            fan,
            total: None,
            layers: vec![Vec::new()],
        }
    }

    /// The number of application proofs. Until it is known only full chunks can run.
    pub fn set_total(&mut self, total: usize) {
        self.total = Some(total);
    }

    fn slot(&mut self, layer: usize, idx: usize) -> &mut Slot<P> {
        while self.layers.len() <= layer {
            self.layers.push(Vec::new());
        }
        let slots = &mut self.layers[layer];
        while slots.len() <= idx {
            slots.push(Slot::Pending);
        }
        &mut slots[idx]
    }

    pub fn input_done(&mut self, idx: usize, proof: P) {
        *self.slot(0, idx) = Slot::Done(proof);
    }

    pub fn node_done(&mut self, layer: usize, idx: usize, proof: P) {
        *self.slot(layer, idx) = Slot::Done(proof);
    }

    /// The size of `layer` once the number of application proofs is known.
    fn layer_size(&self, layer: usize) -> Option<usize> {
        let mut size = self.total?;
        for l in 1..=layer {
            size = size.div_ceil(self.fan.of_layer(l));
        }
        Some(size)
    }

    /// The layer holding the root: the first layer from the third on with a single proof.
    fn root_layer(&self) -> Option<usize> {
        self.total?;
        let mut layer = 3;
        while self.layer_size(layer)? > 1 {
            layer += 1;
        }
        Some(layer)
    }

    /// Nodes that became ready since the last call, lower layers first and by index within a
    /// layer. Marks them running.
    pub fn take_ready(&mut self) -> Vec<Node<P>> {
        let mut out = Vec::new();
        let mut layer = 1;
        while layer <= self.layers.len() {
            let fan = self.fan.of_layer(layer);
            let child_size = self.layer_size(layer - 1);
            let present = self.layers[layer - 1].len();
            let mut idx = 0;
            loop {
                let lo = fan * idx;
                let hi = match child_size {
                    Some(size) => {
                        // Layers from the fourth on exist only while the layer below has
                        // more than one proof.
                        if lo >= size || (layer >= 4 && size <= 1) {
                            break;
                        }
                        (lo + fan).min(size)
                    }
                    None => lo + fan,
                };
                if hi > present {
                    break;
                }
                let node_free = self
                    .layers
                    .get(layer)
                    .and_then(|slots| slots.get(idx))
                    .is_none_or(|slot| matches!(slot, Slot::Pending));
                let children_done = self.layers[layer - 1][lo..hi]
                    .iter()
                    .all(|slot| matches!(slot, Slot::Done(_)));
                if node_free && children_done {
                    let children = self.layers[layer - 1][lo..hi]
                        .iter_mut()
                        .map(|slot| match std::mem::replace(slot, Slot::Taken) {
                            Slot::Done(p) => p,
                            _ => unreachable!("checked done above"),
                        })
                        .collect();
                    *self.slot(layer, idx) = Slot::Running;
                    out.push(Node {
                        layer,
                        idx,
                        kind: NodeKind::of_layer(layer),
                        children,
                    });
                }
                idx += 1;
            }
            layer += 1;
        }
        out
    }

    /// The root proof and the tree's metadata, once the root is done.
    pub fn take_result(&mut self) -> Option<(P, TreeMeta)> {
        let root = self.root_layer()?;
        match self.layers.get_mut(root)?.first_mut()? {
            slot @ Slot::Done(_) => {
                let Slot::Done(proof) = std::mem::replace(slot, Slot::Taken) else {
                    unreachable!()
                };
                let internal_nodes: usize = (2..=root)
                    .map(|l| self.layer_size(l).expect("total is known"))
                    .sum();
                Some((
                    proof,
                    TreeMeta {
                        internal_recursive_layer: (root - 2) as u32,
                        internal_node_idx: (internal_nodes - 1) as u32,
                    },
                ))
            }
            _ => None,
        }
    }
}

/// The work a pool runs. Methods run on worker threads; any error stops the whole run.
pub trait Executor: Sync {
    /// A segment's input.
    type Seg: Send;
    type Proof: Send;
    /// Per-thread state, created on the thread that uses it.
    type Worker;

    fn new_worker(&self, worker: usize) -> Result<Self::Worker>;
    fn prove_segment(
        &self,
        worker: &mut Self::Worker,
        idx: usize,
        job: Self::Seg,
    ) -> Result<Self::Proof>;
    fn aggregate(&self, worker: &mut Self::Worker, node: &Node<Self::Proof>)
        -> Result<Self::Proof>;
}

struct Shared<E: Executor> {
    segs: VecDeque<(usize, E::Seg)>,
    ready: VecDeque<Node<E::Proof>>,
    /// Segments started since the last aggregation node.
    segs_since_node: usize,
    agg: AggState<E::Proof>,
    result: Option<(E::Proof, TreeMeta)>,
    error: Option<String>,
}

struct Queue<E: Executor> {
    shared: Mutex<Shared<E>>,
    cv: Condvar,
    pool: Pool,
}

/// How [`run`] schedules its work.
#[derive(Clone, Copy, Debug)]
pub struct Pool {
    pub workers: usize,
    /// Segment jobs that may be queued but not started.
    pub pending: usize,
    /// A ready aggregation node runs before the next segment once this many segments started since
    /// the last node. 0: nodes run only while no segment waits.
    pub node_every: usize,
}

impl<E: Executor> Shared<E> {
    /// The next piece of work, if any is ready.
    fn next(&mut self, node_every: usize) -> Option<Job<E>> {
        let node_due = node_every > 0 && self.segs_since_node >= node_every;
        if self.segs.is_empty() || node_due {
            if let Some(node) = self.ready.pop_front() {
                self.segs_since_node = 0;
                return Some(Job::Node(node));
            }
        }
        let (idx, job) = self.segs.pop_front()?;
        self.segs_since_node += 1;
        Some(Job::Seg(idx, job))
    }
}

impl<E: Executor> Queue<E> {
    fn lock(&self) -> std::sync::MutexGuard<'_, Shared<E>> {
        // A panic never happens while the lock is held, except in tests' own assertions.
        self.shared.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn fail(&self, message: String) {
        let mut shared = self.lock();
        shared.error.get_or_insert(message);
        drop(shared);
        self.cv.notify_all();
    }

    /// Records a finished unit of work and queues the nodes it unblocked.
    fn finish(&self, f: impl FnOnce(&mut AggState<E::Proof>)) {
        let mut shared = self.lock();
        f(&mut shared.agg);
        let ready = shared.agg.take_ready();
        shared.ready.extend(ready);
        if let Some(result) = shared.agg.take_result() {
            shared.result = Some(result);
        }
        drop(shared);
        self.cv.notify_all();
    }
}

/// Hands segment jobs to the pool. `submit` blocks while `pending` jobs wait, which bounds the
/// memory held by queued jobs.
pub struct Submitter<'a, E: Executor> {
    queue: &'a Queue<E>,
    count: usize,
}

impl<E: Executor> Submitter<'_, E> {
    /// Queues the next segment (indices count from 0 in submission order) and returns its index.
    pub fn submit(&mut self, job: E::Seg) -> Result<usize> {
        let mut shared = self.queue.lock();
        loop {
            if let Some(error) = &shared.error {
                return Err(eyre!("stopped: {error}"));
            }
            if shared.segs.len() < self.queue.pool.pending {
                break;
            }
            shared = self
                .queue
                .cv
                .wait(shared)
                .unwrap_or_else(|e| e.into_inner());
        }
        let idx = self.count;
        self.count += 1;
        shared.segs.push_back((idx, job));
        drop(shared);
        self.queue.cv.notify_all();
        Ok(idx)
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

enum Job<E: Executor> {
    Seg(usize, E::Seg),
    Node(Node<E::Proof>),
}

fn worker_loop<E: Executor>(exec: &E, queue: &Queue<E>, id: usize) {
    let mut worker = match catch_unwind(AssertUnwindSafe(|| exec.new_worker(id))) {
        Ok(Ok(worker)) => worker,
        Ok(Err(e)) => return queue.fail(format!("worker {id}: {e:#}")),
        Err(p) => return queue.fail(format!("worker {id} panicked: {}", panic_message(p))),
    };
    loop {
        let job = {
            let mut shared = queue.lock();
            loop {
                if shared.error.is_some() || shared.result.is_some() {
                    return;
                }
                if let Some(job) = shared.next(queue.pool.node_every) {
                    if matches!(job, Job::Seg(..)) {
                        // A slot opened for the producer.
                        queue.cv.notify_all();
                    }
                    break job;
                }
                shared = queue.cv.wait(shared).unwrap_or_else(|e| e.into_inner());
            }
        };
        match job {
            Job::Seg(idx, job) => {
                match catch_unwind(AssertUnwindSafe(|| {
                    exec.prove_segment(&mut worker, idx, job)
                })) {
                    Ok(Ok(proof)) => queue.finish(|agg| agg.input_done(idx, proof)),
                    Ok(Err(e)) => return queue.fail(format!("segment {idx}: {e:#}")),
                    Err(p) => {
                        return queue.fail(format!("segment {idx} panicked: {}", panic_message(p)))
                    }
                }
            }
            Job::Node(node) => {
                match catch_unwind(AssertUnwindSafe(|| exec.aggregate(&mut worker, &node))) {
                    Ok(Ok(proof)) => {
                        let (layer, idx) = (node.layer, node.idx);
                        queue.finish(|agg| agg.node_done(layer, idx, proof))
                    }
                    Ok(Err(e)) => {
                        return queue.fail(format!(
                            "aggregation layer {} node {}: {e:#}",
                            node.layer, node.idx
                        ))
                    }
                    Err(p) => {
                        return queue.fail(format!(
                            "aggregation layer {} node {} panicked: {}",
                            node.layer,
                            node.idx,
                            panic_message(p)
                        ))
                    }
                }
            }
        }
    }
}

/// Runs `producer` on the calling thread while `pool.workers` threads prove the segments it submits and
/// then the aggregation tree above them. Returns the root proof, the tree's metadata and the
/// producer's value. Fails with the first error from any thread; the other threads stop after
/// their current job.
pub fn run<E, T>(
    exec: &E,
    fan: Fanout,
    pool: Pool,
    producer: impl FnOnce(&mut Submitter<'_, E>) -> Result<T>,
) -> Result<(E::Proof, TreeMeta, T)>
where
    E: Executor,
{
    fan.validate()?;
    let queue = Queue::<E> {
        shared: Mutex::new(Shared {
            segs: VecDeque::new(),
            ready: VecDeque::new(),
            segs_since_node: 0,
            agg: AggState::new(fan),
            result: None,
            error: None,
        }),
        cv: Condvar::new(),
        pool: Pool {
            pending: pool.pending.max(1),
            ..pool
        },
    };
    let queue = &queue;
    let produced = std::thread::scope(|scope| {
        for id in 0..pool.workers.max(1) {
            scope.spawn(move || worker_loop(exec, queue, id));
        }
        let mut submitter = Submitter { queue, count: 0 };
        let produced = match catch_unwind(AssertUnwindSafe(|| producer(&mut submitter))) {
            Ok(r) => r,
            Err(p) => Err(eyre!("producer panicked: {}", panic_message(p))),
        };
        match &produced {
            Ok(_) if submitter.count == 0 => queue.fail("The guest produced no segments".into()),
            Ok(_) => {
                let total = submitter.count;
                queue.finish(|agg| agg.set_total(total));
            }
            Err(e) => queue.fail(format!("{e:#}")),
        }
        produced
    });
    let mut shared = queue.lock();
    if let Some(error) = shared.error.take() {
        return Err(eyre!(error));
    }
    let value = produced?;
    let (proof, meta) = shared
        .result
        .take()
        .ok_or_else(|| eyre!("The workers stopped before the root proof was done"))?;
    Ok((proof, meta, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    /// A proof is the tree it stands for: `a<i>` for application proofs, `(` children `)` above.
    struct Fake {
        fail_node: Option<(usize, usize)>,
        fail_seg: Option<usize>,
        panic_seg: Option<usize>,
        delay: bool,
        nodes_run: AtomicUsize,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                fail_node: None,
                fail_seg: None,
                panic_seg: None,
                delay: false,
                nodes_run: AtomicUsize::new(0),
            }
        }
    }

    impl Executor for Fake {
        type Seg = usize;
        type Proof = String;
        type Worker = ();

        fn new_worker(&self, _: usize) -> Result<()> {
            Ok(())
        }

        fn prove_segment(&self, _: &mut (), idx: usize, job: usize) -> Result<String> {
            assert_eq!(idx, job);
            if self.delay {
                std::thread::sleep(Duration::from_millis(((idx * 7) % 5) as u64));
            }
            if self.panic_seg == Some(idx) {
                panic!("segment boom");
            }
            if self.fail_seg == Some(idx) {
                return Err(eyre!("segment failed"));
            }
            Ok(format!("a{idx}"))
        }

        fn aggregate(&self, _: &mut (), node: &Node<String>) -> Result<String> {
            self.nodes_run.fetch_add(1, Ordering::SeqCst);
            if self.delay {
                std::thread::sleep(Duration::from_millis(((node.idx * 3) % 4) as u64));
            }
            if self.fail_node == Some((node.layer, node.idx)) {
                return Err(eyre!("node failed"));
            }
            Ok(format!("({})", node.children.join(",")))
        }
    }

    /// `AggProver::prove_vm`'s tree, built sequentially.
    fn reference(n: usize, fan: Fanout) -> (String, TreeMeta) {
        let mut idx = -1i64;
        let mut layer: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
        let group = |proofs: &[String], idx: &mut i64| {
            *idx += 1;
            format!("({})", proofs.join(","))
        };
        layer = layer
            .chunks(fan.leaf)
            .map(|c| format!("({})", c.join(",")))
            .collect();
        for _ in 0..2 {
            layer = layer
                .chunks(fan.internal)
                .map(|c| group(c, &mut idx))
                .collect();
        }
        let mut recursive = 1;
        while layer.len() > 1 {
            layer = layer
                .chunks(fan.internal)
                .map(|c| group(c, &mut idx))
                .collect();
            recursive += 1;
        }
        (
            layer.pop().unwrap(),
            TreeMeta {
                internal_recursive_layer: recursive,
                internal_node_idx: idx as u32,
            },
        )
    }

    fn pool(workers: usize, pending: usize) -> Pool {
        Pool {
            workers,
            pending,
            node_every: 0,
        }
    }

    fn run_fake(
        fake: &Fake,
        n: usize,
        fan: Fanout,
        workers: usize,
        pending: usize,
    ) -> Result<(String, TreeMeta)> {
        run(fake, fan, pool(workers, pending), |sub| {
            for i in 0..n {
                assert_eq!(sub.submit(i)?, i);
            }
            Ok(())
        })
        .map(|(p, m, ())| (p, m))
    }

    const FAN: Fanout = Fanout {
        leaf: 4,
        internal: 3,
    };

    #[test]
    fn the_tree_matches_the_sequential_construction() {
        for &n in &[1usize, 2, 3, 4, 5, 13, 171] {
            for fan in [
                FAN,
                Fanout {
                    leaf: 1,
                    internal: 2,
                },
                Fanout {
                    leaf: 2,
                    internal: 2,
                },
            ] {
                for workers in [1usize, 4] {
                    let mut fake = Fake::new();
                    fake.delay = workers > 1;
                    let got = run_fake(&fake, n, fan, workers, 2).unwrap();
                    assert_eq!(
                        got,
                        reference(n, fan),
                        "n={n} fan={fan:?} workers={workers}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_171_leaf_tree_has_the_known_shape() {
        let (_, meta) = reference(171, FAN);
        // 43 leaves, then 15, 5, 2 and 1 internal nodes: 23 in all, and 3 recursive layers.
        assert_eq!(meta.internal_node_idx, 22);
        assert_eq!(meta.internal_recursive_layer, 3);
        let fake = Fake::new();
        let (_, got) = run_fake(&fake, 171, FAN, 3, 4).unwrap();
        assert_eq!(got, meta);
        // 43 leaves and 23 internal nodes ran exactly once.
        assert_eq!(fake.nodes_run.load(Ordering::SeqCst), 66);
    }

    #[test]
    fn one_segment_still_runs_every_internal_layer() {
        let fake = Fake::new();
        let (proof, meta) = run_fake(&fake, 1, FAN, 2, 1).unwrap();
        assert_eq!(proof, "(((a0)))");
        assert_eq!(meta.internal_node_idx, 1);
        assert_eq!(meta.internal_recursive_layer, 1);
    }

    #[test]
    fn a_leaf_runs_before_the_last_segment_is_submitted() {
        let fake = Fake::new();
        let (proof, _, ran_early) = run(&fake, FAN, pool(1, 1), |sub| {
            for i in 0..4 {
                sub.submit(i)?;
            }
            // The first leaf is a full chunk: it runs without knowing how many segments follow.
            let start = std::time::Instant::now();
            while fake.nodes_run.load(Ordering::SeqCst) == 0 {
                if start.elapsed() > Duration::from_secs(30) {
                    return Err(eyre!("the leaf did not start"));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            sub.submit(4)?;
            Ok(true)
        })
        .unwrap();
        assert!(ran_early);
        assert_eq!(proof, reference(5, FAN).0);
    }

    #[test]
    fn a_partial_chunk_waits_for_the_total() {
        let mut state = AggState::<String>::new(FAN);
        for i in 0..4 {
            state.input_done(i, format!("a{i}"));
        }
        let ready = state.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].layer, ready[0].idx), (1, 0));
        assert_eq!(ready[0].kind, NodeKind::Leaf);
        state.input_done(4, "a4".into());
        assert!(state.take_ready().is_empty());
        state.set_total(5);
        let ready = state.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].layer, ready[0].idx), (1, 1));
        assert_eq!(ready[0].children, vec!["a4".to_string()]);
    }

    #[test]
    fn a_full_internal_chunk_starts_without_the_total() {
        let mut state = AggState::<String>::new(Fanout {
            leaf: 1,
            internal: 2,
        });
        for i in 0..4 {
            state.input_done(i, format!("a{i}"));
        }
        let leaves = state.take_ready();
        assert_eq!(leaves.len(), 4);
        for n in &leaves {
            state.node_done(n.layer, n.idx, format!("l{}", n.idx));
        }
        let ready = state.take_ready();
        let got: Vec<_> = ready.iter().map(|n| (n.layer, n.idx)).collect();
        assert_eq!(got, vec![(2, 0), (2, 1)]);
        assert_eq!(ready[1].children, vec!["l2".to_string(), "l3".to_string()]);
        assert_eq!(ready[0].kind, NodeKind::InternalForLeaf);
    }

    #[test]
    fn a_failing_node_stops_the_run_with_its_message() {
        let mut fake = Fake::new();
        fake.fail_node = Some((2, 1));
        fake.delay = true;
        let err = run_fake(&fake, 171, FAN, 4, 2).unwrap_err().to_string();
        assert!(
            err.contains("layer 2 node 1") && err.contains("node failed"),
            "{err}"
        );
        // The run stopped early: nowhere near the 66 nodes.
        assert!(fake.nodes_run.load(Ordering::SeqCst) < 66);
    }

    #[test]
    fn a_failing_or_panicking_segment_stops_the_run() {
        let mut fake = Fake::new();
        fake.fail_seg = Some(3);
        let err = run_fake(&fake, 40, FAN, 2, 1).unwrap_err().to_string();
        assert!(
            err.contains("segment 3") && err.contains("segment failed"),
            "{err}"
        );

        let mut fake = Fake::new();
        fake.panic_seg = Some(5);
        let err = run_fake(&fake, 40, FAN, 3, 1).unwrap_err().to_string();
        assert!(
            err.contains("segment 5 panicked") && err.contains("segment boom"),
            "{err}"
        );
    }

    #[test]
    fn a_failing_producer_does_not_hang_the_workers() {
        let fake = Fake::new();
        let err = run(&fake, FAN, pool(3, 1), |sub| {
            sub.submit(0)?;
            sub.submit(1)?;
            Err::<(), _>(eyre!("metering failed"))
        })
        .map(|_| ())
        .unwrap_err()
        .to_string();
        assert!(err.contains("metering failed"), "{err}");
    }

    #[test]
    fn a_worker_that_cannot_start_stops_a_producer_waiting_for_space() {
        // A worker that cannot be created stops a producer that waits for queue space.
        struct NoWorker;
        impl Executor for NoWorker {
            type Seg = usize;
            type Proof = String;
            type Worker = ();
            fn new_worker(&self, _: usize) -> Result<()> {
                Err(eyre!("no device"))
            }
            fn prove_segment(&self, _: &mut (), _: usize, _: usize) -> Result<String> {
                unreachable!()
            }
            fn aggregate(&self, _: &mut (), _: &Node<String>) -> Result<String> {
                unreachable!()
            }
        }
        let err = run(&NoWorker, FAN, pool(2, 1), |sub| {
            for i in 0..100 {
                sub.submit(i)?;
            }
            Ok(())
        })
        .map(|_| ())
        .unwrap_err()
        .to_string();
        assert!(err.contains("no device"), "{err}");
    }

    #[test]
    fn no_segments_is_an_error() {
        let fake = Fake::new();
        let err = run_fake(&fake, 0, FAN, 2, 1).unwrap_err().to_string();
        assert!(err.contains("no segments"), "{err}");
    }

    #[test]
    fn queued_segments_are_bounded() {
        // With one slow consumer, the producer never holds more than `pending` jobs queued.
        struct Slow {
            in_flight: AtomicUsize,
            peak: AtomicUsize,
        }
        impl Executor for Slow {
            type Seg = usize;
            type Proof = String;
            type Worker = ();
            fn new_worker(&self, _: usize) -> Result<()> {
                Ok(())
            }
            fn prove_segment(&self, _: &mut (), idx: usize, _: usize) -> Result<String> {
                std::thread::sleep(Duration::from_millis(2));
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(format!("a{idx}"))
            }
            fn aggregate(&self, _: &mut (), node: &Node<String>) -> Result<String> {
                Ok(format!("({})", node.children.join(",")))
            }
        }
        let slow = Slow {
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        };
        run(&slow, FAN, pool(2, 3), |sub| {
            for i in 0..30 {
                let now = slow.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                slow.peak.fetch_max(now, Ordering::SeqCst);
                sub.submit(i)?;
            }
            Ok(())
        })
        .unwrap();
        // Queued (3) plus running (2) plus the one being submitted.
        assert!(slow.peak.load(Ordering::SeqCst) <= 6);
    }

    /// One worker with every segment queued before it starts: the order of the work is the
    /// scheduler's choice alone.
    fn order(node_every: usize) -> Vec<String> {
        struct Log {
            queued: (Mutex<bool>, Condvar),
            done: Mutex<Vec<String>>,
        }
        impl Executor for Log {
            type Seg = usize;
            type Proof = ();
            type Worker = ();
            fn new_worker(&self, _: usize) -> Result<()> {
                let (queued, cv) = &self.queued;
                drop(cv.wait_while(queued.lock().unwrap(), |q| !*q).unwrap());
                Ok(())
            }
            fn prove_segment(&self, _: &mut (), idx: usize, _: usize) -> Result<()> {
                self.done.lock().unwrap().push(format!("s{idx}"));
                Ok(())
            }
            fn aggregate(&self, _: &mut (), node: &Node<()>) -> Result<()> {
                let name = format!("n{}.{}", node.layer, node.idx);
                self.done.lock().unwrap().push(name);
                Ok(())
            }
        }
        let log = Log {
            queued: (Mutex::new(false), Condvar::new()),
            done: Mutex::new(vec![]),
        };
        let pool = Pool {
            workers: 1,
            pending: 12,
            node_every,
        };
        run(&log, FAN, pool, |sub| {
            for i in 0..12 {
                sub.submit(i)?;
            }
            *log.queued.0.lock().unwrap() = true;
            log.queued.1.notify_all();
            Ok(())
        })
        .unwrap();
        log.done.into_inner().unwrap()
    }

    #[test]
    fn ready_nodes_take_turns_with_waiting_segments() {
        let leaf = |order: &[String]| order.iter().position(|j| j == "n1.0").unwrap();
        // Segments first: the first leaf waits for all twelve.
        assert_eq!(leaf(&order(0)), 12);
        // The first leaf is ready after four segments and due at once.
        assert_eq!(leaf(&order(4)), 4);
        // Every fifth segment: one more segment runs first.
        assert_eq!(leaf(&order(5)), 5);
        for every in [0, 1, 4, 5] {
            assert_eq!(order(every).len(), order(0).len());
        }
    }
}
