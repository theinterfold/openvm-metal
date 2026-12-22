//! Storage for PCS data that the GPU wrote: a plain `Vec`, or a pooled Metal buffer that the data
//! stays in. Both read as `&[T]`, so CPU code does not care which it has, and `buffer_view` on a
//! slice that starts a live pooled buffer is a zero-copy view of it.

use std::{
    fmt,
    ops::{Deref, Index},
};

#[cfg(all(feature = "metal", target_os = "macos"))]
use std::{marker::PhantomData, sync::Arc};

#[cfg(all(feature = "metal", target_os = "macos"))]
use openvm_metal_common::PooledBuffer;

/// `len` values of `T` in a pooled buffer, shared by every clone. The buffer goes back to the pool
/// when the last clone is dropped.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalSlice<T> {
    buf: Arc<PooledBuffer>,
    len: usize,
    _values: PhantomData<T>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<T> Clone for MetalSlice<T> {
    fn clone(&self) -> Self {
        Self {
            buf: Arc::clone(&self.buf),
            len: self.len,
            _values: PhantomData,
        }
    }
}

/// Values that are either on the host or in a pooled Metal buffer.
pub enum PcsStore<T> {
    Host(Vec<T>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(MetalSlice<T>),
}

impl<T> PcsStore<T> {
    /// Whether the values live in a pooled Metal buffer.
    pub fn is_metal(&self) -> bool {
        match self {
            Self::Host(_) => false,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(_) => true,
        }
    }

    /// The first `len` values of `buf`, which the GPU has finished writing.
    ///
    /// # Safety
    /// The first `len * size_of::<T>()` bytes of `buf` must be valid values of `T`, no GPU work
    /// may write the buffer from now on, and `T` must need no alignment beyond a page.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) unsafe fn from_pooled(buf: PooledBuffer, len: usize) -> Self {
        assert!(
            len.checked_mul(std::mem::size_of::<T>())
                .is_some_and(|bytes| bytes <= buf.len()),
            "openvm-metal: store longer than its buffer"
        );
        Self::Metal(MetalSlice {
            buf: Arc::new(buf),
            len,
            _values: PhantomData,
        })
    }

    /// The same values as another type of the same size.
    ///
    /// # Safety
    /// Every value must be a valid `U`, and `U` must have the size and alignment of `T`.
    pub unsafe fn cast<U>(self) -> PcsStore<U> {
        assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<U>());
        assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<U>());
        match self {
            Self::Host(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                // SAFETY: same size and alignment, so the allocation is valid for `U`.
                PcsStore::Host(unsafe {
                    Vec::from_raw_parts(v.as_mut_ptr().cast::<U>(), v.len(), v.capacity())
                })
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(s) => PcsStore::Metal(MetalSlice {
                buf: s.buf,
                len: s.len,
                _values: PhantomData,
            }),
        }
    }
}

impl<T> Deref for PcsStore<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Host(v) => v,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            // SAFETY: `from_pooled`'s contract: `len` valid values at the start of a page-aligned
            // buffer that nothing writes.
            Self::Metal(s) => unsafe {
                std::slice::from_raw_parts(s.buf.contents().cast::<T>(), s.len)
            },
        }
    }
}

impl<T: Clone> Clone for PcsStore<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Host(v) => Self::Host(v.clone()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(s) => Self::Metal(s.clone()),
        }
    }
}

impl<T> From<Vec<T>> for PcsStore<T> {
    fn from(v: Vec<T>) -> Self {
        Self::Host(v)
    }
}

impl<T> fmt::Debug for PcsStore<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PcsStore::{}({} values)",
            if self.is_metal() { "Metal" } else { "Host" },
            self.len()
        )
    }
}

/// The layers of a Merkle tree from the query-stride layer to the root, back to back in one
/// store; `spans[i] = (offset, len)` of layer `i`.
#[derive(Clone, Debug)]
pub struct DigestLayers<D> {
    store: PcsStore<D>,
    spans: Vec<(usize, usize)>,
}

impl<D> DigestLayers<D> {
    /// # Safety
    /// Every span must lie inside `store`.
    pub(crate) unsafe fn from_parts(store: PcsStore<D>, spans: Vec<(usize, usize)>) -> Self {
        debug_assert!(spans.iter().all(|&(o, n)| o + n <= store.len()));
        Self { store, spans }
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn last(&self) -> Option<&[D]> {
        self.spans.last().map(|&(o, n)| &self.store[o..o + n])
    }

    pub fn iter(&self) -> impl Iterator<Item = &[D]> {
        self.spans.iter().map(|&(o, n)| &self.store[o..o + n])
    }

    /// Host copies of the layers.
    pub fn to_vecs(&self) -> Vec<Vec<D>>
    where
        D: Clone,
    {
        self.iter().map(<[D]>::to_vec).collect()
    }

    /// The same digests as another type of the same size.
    ///
    /// # Safety
    /// As [`PcsStore::cast`].
    pub unsafe fn cast<U>(self) -> DigestLayers<U> {
        DigestLayers {
            store: unsafe { self.store.cast() },
            spans: self.spans,
        }
    }
}

impl<D: Copy> DigestLayers<D> {
    /// Layers held on the host.
    pub fn from_vecs(layers: Vec<Vec<D>>) -> Self {
        let mut spans = Vec::with_capacity(layers.len());
        let mut all = Vec::with_capacity(layers.iter().map(Vec::len).sum());
        for layer in &layers {
            spans.push((all.len(), layer.len()));
            all.extend_from_slice(layer);
        }
        Self {
            store: PcsStore::Host(all),
            spans,
        }
    }
}

impl<D> Index<usize> for DigestLayers<D> {
    type Output = [D];

    fn index(&self, i: usize) -> &[D] {
        let (o, n) = self.spans[i];
        &self.store[o..o + n]
    }
}
