//! [CpuStackedPcsData] — CPU-backend PCS data with RowMajor Merkle tree backing.
//!
//! The eval matrix stays `ColMajor` because stacked reduction accesses it
//! column-by-column (each unstacked trace column maps to a contiguous slice
//! in a stacked column).
//!
//! The Merkle tree uses `RowMajor` backing for cache-friendly row hashing
//! and contiguous row access in query answering.

use openvm_stark_backend::prover::{
    error::StackedPcsError,
    metal::PcsStore,
    stacked_pcs::{StackedLayout, StackedSlice},
    ColMajorMatrix, MatrixDimensions,
};
use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;

use crate::merkle::CpuMerkleTree;

/// A dense matrix whose values are on the host or in a pooled Metal buffer (see [`PcsStore`]).
/// `values` starts at the buffer's first word, so a GPU step can bind it without a copy. Column-major
/// for the stacked matrix, row-major for a tree's codeword.
#[derive(Clone, Debug)]
pub struct StoredMatrix<F> {
    pub values: PcsStore<F>,
    width: usize,
}

impl<F> StoredMatrix<F> {
    pub fn new(values: PcsStore<F>, width: usize) -> Self {
        assert!(width > 0 && values.len() % width == 0);
        Self { values, width }
    }

    /// Column `col_idx` of a column-major matrix.
    pub fn column(&self, col_idx: usize) -> &[F] {
        let height = self.height();
        &self.values[col_idx * height..(col_idx + 1) * height]
    }
}

impl<F: Sync> StoredMatrix<F> {
    pub fn par_columns(&self) -> impl ParallelIterator<Item = &[F]> {
        self.values.par_chunks_exact(self.height())
    }
}

impl<F> MatrixDimensions for StoredMatrix<F> {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.values.len() / self.width
    }
}

impl<F> From<ColMajorMatrix<F>> for StoredMatrix<F> {
    fn from(m: ColMajorMatrix<F>) -> Self {
        let width = m.width();
        Self::new(PcsStore::Host(m.values), width)
    }
}

impl<F> From<RowMajorMatrix<F>> for StoredMatrix<F> {
    fn from(m: RowMajorMatrix<F>) -> Self {
        Self::new(PcsStore::Host(m.values), m.width)
    }
}

/// Row-major tile: rows of a trace and columns copied together.
const TILE_ROWS: usize = 256;
const TILE_COLS: usize = 16;

struct SendPtr<T>(*mut T);
// SAFETY: tasks write disjoint indices through it.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    // A method, so closures capture the whole wrapper rather than the raw pointer field.
    fn get(&self) -> *mut T {
        self.0
    }
}

/// `stacked_pcs::stacked_matrix` from row-major traces, in parallel: the same column-major
/// matrix, built tile by tile straight from the rows. `layout` must be `StackedLayout::new` of the
/// traces' `(width, log_height)`.
pub(crate) fn stack_row_major<F: Field>(
    layout: &StackedLayout,
    traces: &[(&[F], usize)],
) -> StoredMatrix<F> {
    let l_skip = layout.l_skip();
    let height = layout.height();
    let mut q = F::zero_vec(height * layout.width());
    let dst = SendPtr(q.as_mut_ptr());
    // The slices of trace `t` start at `starts[t]`, in the order of `layout.sorted_cols`.
    let mut jobs: Vec<(&[F], usize, usize, usize, usize)> = Vec::new();
    for (mat, &(values, width)) in traces.iter().enumerate() {
        if width == 0 {
            continue;
        }
        let rows = values.len() / width;
        let first: &StackedSlice = &layout.sorted_cols[layout.mat_starts[mat]].2;
        let start = first.col_idx * height + first.row_idx;
        let len = first.len(l_skip);
        let stride = first.stride(l_skip);
        debug_assert_eq!(first.log_height(), log2_strict_usize(rows));
        jobs.push((values, width, start, len, stride));
    }
    // Tiles of all traces in one parallel loop; `ends[j]` is the first tile of job j + 1.
    let mut ends = Vec::with_capacity(jobs.len());
    let mut acc = 0;
    for &(values, width, ..) in &jobs {
        acc += (values.len() / width).div_ceil(TILE_ROWS);
        ends.push(acc);
    }
    (0..acc).into_par_iter().for_each(|tile| {
        let j = ends.partition_point(|&e| e <= tile);
        let (values, width, start, len, stride) = jobs[j];
        let first_tile = if j == 0 { 0 } else { ends[j - 1] };
        let r0 = (tile - first_tile) * TILE_ROWS;
        let rows = values.len() / width;
        let r1 = (r0 + TILE_ROWS).min(rows);
        let dst = dst.get();
        for c0 in (0..width).step_by(TILE_COLS) {
            for c in c0..(c0 + TILE_COLS).min(width) {
                for r in r0..r1 {
                    // SAFETY: (c, r) of a trace is written by this tile only, and the index is
                    // inside the trace's slices of the stacked matrix (the layout's invariant).
                    unsafe { *dst.add(start + c * len + r * stride) = values[r * width + c] };
                }
            }
        }
    });
    StoredMatrix::new(PcsStore::Host(q), layout.width())
}

/// CPU-backend PCS data with RowMajor Merkle tree backing.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct CpuStackedPcsData<F, Digest> {
    /// Layout of the unstacked collection of matrices within the stacked matrix.
    pub layout: StackedLayout,
    /// Stacked evaluation matrix (ColMajor for column-oriented access in stacked reduction).
    pub matrix: StoredMatrix<F>,
    /// Merkle tree with RowMajor RS codeword backing.
    pub tree: CpuMerkleTree<F, Digest>,
}

impl<F, Digest: Clone> CpuStackedPcsData<F, Digest> {
    pub fn new(
        layout: StackedLayout,
        matrix: StoredMatrix<F>,
        tree: CpuMerkleTree<F, Digest>,
    ) -> Self {
        Self {
            layout,
            matrix,
            tree,
        }
    }

    /// Returns the root of the Merkle tree.
    pub fn commit(&self) -> Result<Digest, StackedPcsError> {
        self.tree.root()
    }
}

#[cfg(test)]
mod tests {
    use p3_matrix::dense::RowMajorMatrix;

    use super::*;

    /// Minimal smoke test: construct a CpuStackedPcsData and call `commit`.
    #[test]
    fn test_cpu_stacked_pcs_data_commit() {
        // Minimal StackedLayout (1 column, height 2)
        let layout = StackedLayout::new(0, 1, vec![(1, 1)]).unwrap();

        // ColMajor eval matrix: 1 column x 2 rows
        let matrix = ColMajorMatrix::new(vec![1u32, 2], 1).into();

        // Minimal CpuMerkleTree
        let rm = RowMajorMatrix::new(vec![10u32, 20], 1);
        let digest_layers = vec![vec![100u32], vec![42]];
        let tree = unsafe { CpuMerkleTree::from_raw_parts(rm, digest_layers, 2) };

        let data = CpuStackedPcsData::new(layout, matrix, tree);
        assert_eq!(data.commit().unwrap(), 42);
    }
}
