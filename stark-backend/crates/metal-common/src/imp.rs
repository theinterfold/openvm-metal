use std::{
    collections::HashMap,
    ffi::c_void,
    marker::PhantomData,
    mem::ManuallyDrop,
    ptr::NonNull,
    sync::{Mutex, OnceLock},
};

use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::{NSObjectProtocol, ProtocolObject},
    sel,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary as _, MTLPurgeableState, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResource, MTLResourceOptions, MTLSize,
};

const SHADERS: &[&str] = &[
    include_str!("../shaders/babybear.metal"),
    include_str!("../shaders/gkr.metal"),
    include_str!("../shaders/poseidon2.metal"),
    include_str!("../shaders/poseidon2_bn254.metal"),
    include_str!("../shaders/ntt.metal"),
    include_str!("../shaders/whir.metal"),
    include_str!("../shaders/logup.metal"),
    include_str!("../shaders/stacked.metal"),
    include_str!("../shaders/stack.metal"),
    include_str!("../shaders/zerocheck.metal"),
    include_str!("../shaders/grind.metal"),
    include_str!("../shaders/tracegen.metal"),
];

/// Every kernel in [`SHADERS`]. All pipelines are built when the context starts, so a missing or
/// broken kernel turns Metal off instead of failing in the middle of a proof.
const KERNELS: &[&str] = &[
    "ef_mul_test",
    "gkr_tree_level",
    "gkr_round0",
    "gkr_fold_round",
    "p2_permute_test",
    "p2_hash_rows",
    "p2_compress_layer",
    "bn254_permute3_test",
    "bn254_permute2_test",
    "bn254_hash_rows",
    "bn254_compress_layer",
    "bn254_grind_search",
    "ntt_pass",
    "ple_rows",
    "mle_chunks",
    "zeta_pass",
    "eq_table",
    "w_accumulate",
    "logup_input",
    "logup_pad",
    "stacked_r0",
    "stacked_vt",
    "stacked_g",
    "stack_tile",
    "stack_zero",
    "zc_fold_ple",
    "zc_fold_mle",
    "whir_cm_partials",
    "whir_cm_fold",
    "whir_pow_table",
    "whir_eq_step",
    "grind_search",
    "zc_eval_tape_a",
    "zc_eval_tape_b",
    "zc_round0_l2_a",
    "zc_round0_l2_b",
    "zc_round0_l3_a",
    "zc_round0_l3_b",
    "zc_round0_l4_a",
    "zc_round0_l4_b",
    "tg_save",
    "tg_alu",
    "tg_lt",
    "tg_shift",
    "tg_loadstore",
    "tg_beq",
    "tg_blt",
    "tg_mul",
    "tg_mulh",
];

/// A Metal operation that failed. Callers fall back to the CPU code.
#[derive(Debug, Clone)]
pub struct MetalError(pub String);

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MetalError {}

/// Apple Silicon page size. `newBufferWithBytesNoCopy` needs page-aligned memory.
pub const PAGE: usize = 16 * 1024;

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: HashMap<&'static str, Pipeline>,
    pool: Mutex<Pool>,
    /// The largest buffer the device can allocate, in bytes.
    max_buffer_len: usize,
    /// The most threadgroup memory one threadgroup may use, in bytes.
    max_tg_memory: usize,
    /// Kernels below this many threads run on the CPU instead.
    pub min_gpu_len: usize,
}

/// An owned `MTLBuffer` handle. Releasing the last one frees the buffer, and Metal's cleanup
/// can leave autoreleased objects behind (they are flushed into the next pool the thread opens),
/// so every release happens inside an autorelease pool.
struct RawBuffer(ManuallyDrop<Retained<ProtocolObject<dyn MTLBuffer>>>);

impl RawBuffer {
    fn new(raw: Retained<ProtocolObject<dyn MTLBuffer>>) -> Self {
        Self(ManuallyDrop::new(raw))
    }
}

impl std::ops::Deref for RawBuffer {
    type Target = ProtocolObject<dyn MTLBuffer>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Clone for RawBuffer {
    fn clone(&self) -> Self {
        Self::new(Retained::clone(&self.0))
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        // SAFETY: the handle is dropped once, here, and never used again.
        autoreleasepool(|_| unsafe { ManuallyDrop::drop(&mut self.0) });
    }
}

/// Buffers kept between proofs. A new buffer costs a page fault per 16 KiB page on first use
/// (about 0.3 s per GiB), so each segment proof reuses the buffers of the one before.
struct Pool {
    /// Keeps every pool buffer mapped for the GPU, idle ones included. Without it Metal maps the
    /// pages of each command buffer's buffers before it runs and lets go of them afterwards, which
    /// takes longer than most of the kernels. `None` before macOS 15.
    residency: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    free: Vec<RawBuffer>,
    free_bytes: usize,
    /// Free buffers above this many bytes are released.
    limit: usize,
    /// Buffers handed out now, by start address, so `buffer_view` can find them.
    live: Vec<(usize, RawBuffer)>,
}

impl Pool {
    /// Adds a new buffer to the residency set.
    fn track(&self, raw: &RawBuffer) {
        if let Some(set) = &self.residency {
            let allocation: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**raw);
            set.addAllocation(allocation);
            set.commit();
            set.requestResidency();
        }
    }

    /// Takes a buffer that is about to be released out of the residency set.
    fn untrack(&self, raw: &RawBuffer) {
        if let Some(set) = &self.residency {
            let allocation: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**raw);
            set.removeAllocation(allocation);
            set.commit();
        }
    }
}

// Metal devices, queues, libraries and pipeline states are thread-safe. Command buffers and
// encoders are created and used inside one call.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

#[derive(Clone)]
struct Pipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

/// The shared Metal context, or `None` when Metal is off or unavailable.
pub fn context() -> Option<&'static MetalContext> {
    static CTX: OnceLock<Option<MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| {
        if std::env::var("OPENVM_METAL").is_ok_and(|v| v == "0") {
            tracing::info!("openvm-metal: off (OPENVM_METAL=0)");
            return None;
        }
        match MetalContext::new() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                tracing::warn!("openvm-metal: unavailable, using the CPU: {e}");
                None
            }
        }
    })
    .as_ref()
}

impl MetalContext {
    /// Device setup and shader compilation, inside an autorelease pool: Metal and Foundation
    /// return autoreleased temporaries, and the thread that first asks for the context may have no
    /// pool of its own.
    fn new() -> Result<Self, String> {
        autoreleasepool(|_| Self::new_in_pool())
    }

    fn new_in_pool() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        let residency = if device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:))
            && std::env::var("OPENVM_METAL_RESIDENT").map_or(true, |v| v != "0")
        {
            match device.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()) {
                Ok(set) => {
                    queue.addResidencySet(&set);
                    Some(set)
                }
                Err(e) => {
                    tracing::warn!(
                        "openvm-metal: no residency set, buffers are mapped per use: {}",
                        e.localizedDescription()
                    );
                    None
                }
            }
        } else {
            None
        };
        let source = NSString::from_str(&SHADERS.join("\n"));
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| format!("shader compile failed: {}", e.localizedDescription()))?;
        let mut pipelines = HashMap::new();
        for &name in KERNELS {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("no kernel named {name}"))?;
            let state = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| format!("pipeline {name}: {}", e.localizedDescription()))?;
            pipelines.insert(name, Pipeline(state));
        }
        let min_gpu_len = std::env::var("OPENVM_METAL_MIN_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1 << 14);
        tracing::info!(
            device = %device.name(),
            max_buffer_gib = device.maxBufferLength() as f64 / (1u64 << 30) as f64,
            working_set_gib = device.recommendedMaxWorkingSetSize() as f64 / (1u64 << 30) as f64,
            min_gpu_len,
            "openvm-metal: on"
        );
        let pool_limit = std::env::var("OPENVM_METAL_POOL_GIB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(12 << 30, |gib| (gib * (1u64 << 30) as f64) as usize);
        let max_buffer_len = device.maxBufferLength();
        let max_tg_memory = device.maxThreadgroupMemoryLength();
        Ok(Self {
            device,
            queue,
            pipelines,
            max_buffer_len,
            max_tg_memory,
            pool: Mutex::new(Pool {
                residency,
                free: Vec::new(),
                free_bytes: 0,
                limit: pool_limit,
                live: Vec::new(),
            }),
            min_gpu_len,
        })
    }

    fn pipeline(&self, name: &'static str) -> &Pipeline {
        // Every kernel name the crates use is in KERNELS; a typo is a bug, not a runtime state.
        self.pipelines
            .get(name)
            .unwrap_or_else(|| panic!("openvm-metal: kernel {name} is not in KERNELS"))
    }

    /// The largest buffer the device can allocate, in bytes.
    pub fn max_buffer_len(&self) -> usize {
        self.max_buffer_len
    }

    /// The most threadgroup memory one threadgroup may use, in bytes.
    pub fn max_tg_memory(&self) -> usize {
        self.max_tg_memory
    }

    /// SIMD-group width of `kernel`'s pipeline (32 on Apple Silicon GPUs).
    pub fn simd_width(&self, kernel: &'static str) -> usize {
        autoreleasepool(|_| self.pipeline(kernel).0.threadExecutionWidth())
    }

    /// The most threads one threadgroup of `kernel` may have.
    pub fn max_group_size(&self, kernel: &'static str) -> usize {
        autoreleasepool(|_| self.pipeline(kernel).0.maxTotalThreadsPerThreadgroup())
    }

    /// Bytes of threadgroup memory `kernel` declares statically (its `threadgroup` arrays). With
    /// the threadgroup memory set at dispatch, it must fit in [`Self::max_tg_memory`].
    pub fn static_tg_memory(&self, kernel: &'static str) -> usize {
        autoreleasepool(|_| self.pipeline(kernel).0.staticThreadgroupMemoryLength())
    }

    /// A new shared buffer of `bytes` bytes. Its contents are unspecified.
    pub fn buffer(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        autoreleasepool(|_| self.buffer_in_pool(bytes))
    }

    fn buffer_in_pool(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        let alloc = bytes.max(16);
        if alloc > self.max_buffer_len {
            return Err(MetalError(format!(
                "a {bytes}-byte buffer is larger than the device limit of {} bytes",
                self.max_buffer_len
            )));
        }
        let raw = self
            .device
            .newBufferWithLength_options(alloc, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MetalError(format!("cannot allocate a {bytes}-byte buffer")))?;
        Ok(MetalBuffer {
            raw: RawBuffer::new(raw),
            len: bytes,
        })
    }

    /// A shared buffer of at least `bytes` bytes from the pool. Its contents are unspecified (often
    /// an earlier proof's data). It goes back to the pool when dropped.
    pub fn pooled(&'static self, bytes: usize) -> Result<PooledBuffer, MetalError> {
        autoreleasepool(|_| self.pooled_in_pool(bytes))
    }

    fn pooled_in_pool(&'static self, bytes: usize) -> Result<PooledBuffer, MetalError> {
        let bytes = bytes.max(16);
        let mut pool = self.pool.lock().unwrap();
        // Smallest free buffer that fits, if it is not more than twice too large.
        let best = (pool.free.iter().enumerate())
            .filter(|(_, b)| b.length() >= bytes && b.length() <= 2 * bytes)
            .min_by_key(|(_, b)| b.length())
            .map(|(i, _)| i);
        let raw = match best {
            Some(i) => {
                let raw = pool.free.swap_remove(i);
                pool.free_bytes -= raw.length();
                // If the system purged it meanwhile, its pages come back zeroed; callers expect
                // unspecified contents anyway.
                if pool.residency.is_none() {
                    raw.setPurgeableState(MTLPurgeableState::NonVolatile);
                }
                raw
            }
            None => {
                drop(pool);
                let alloc = bytes
                    .checked_next_multiple_of(PAGE)
                    .ok_or_else(|| MetalError(format!("a {bytes}-byte buffer is too large")))?;
                let raw = self.buffer(alloc)?.raw;
                pool = self.pool.lock().unwrap();
                pool.track(&raw);
                raw
            }
        };
        pool.live
            .push((raw.contents().as_ptr() as usize, raw.clone()));
        Ok(PooledBuffer {
            buf: MetalBuffer { raw, len: bytes },
            ctx: self,
        })
    }

    fn give_back(&self, raw: RawBuffer) {
        autoreleasepool(|_| self.give_back_in_pool(raw))
    }

    fn give_back_in_pool(&self, raw: RawBuffer) {
        let mut pool = self.pool.lock().unwrap();
        let addr = raw.contents().as_ptr() as usize;
        pool.live.retain(|(a, _)| *a != addr);
        // Idle pool buffers hold no data anyone needs. Volatile lets the system drop their
        // pages under memory pressure instead of writing them to swap. Resident buffers stay
        // mapped instead; `limit` bounds them.
        if pool.residency.is_none() {
            raw.setPurgeableState(MTLPurgeableState::Volatile);
        }
        pool.free_bytes += raw.length();
        pool.free.push(raw);
        // Over the limit: release the smallest buffers first; large ones are the costly ones.
        while pool.free_bytes > pool.limit {
            let (i, _) = (pool.free.iter().enumerate())
                .min_by_key(|(_, b)| b.length())
                .unwrap();
            let raw = pool.free.swap_remove(i);
            pool.free_bytes -= raw.length();
            pool.untrack(&raw);
        }
    }

    /// The pooled buffer that starts at `ptr` and holds at least `bytes`, if one is handed out.
    fn live_buffer(&self, ptr: usize, bytes: usize) -> Option<MetalBuffer> {
        autoreleasepool(|_| {
            let pool = self.pool.lock().unwrap();
            pool.live
                .iter()
                .find(|(addr, raw)| *addr == ptr && raw.length() >= bytes)
                .map(|(_, raw)| MetalBuffer {
                    raw: raw.clone(),
                    len: bytes,
                })
        })
    }

    /// A buffer that holds `data`: the pooled buffer `data` lives in, if any; else an alias of
    /// `data` when it is page-aligned and a whole number of pages; else a pooled copy. The view
    /// borrows `data`, so `data` cannot change or go away while the view lives. Kernels must only
    /// read it (see [`Batch::dispatch`]).
    pub fn buffer_view<'a>(&'static self, data: &'a [u32]) -> Result<HostView<'a>, MetalError> {
        autoreleasepool(|_| self.buffer_view_in_pool(data))
    }

    fn buffer_view_in_pool<'a>(&'static self, data: &'a [u32]) -> Result<HostView<'a>, MetalError> {
        let bytes = std::mem::size_of_val(data);
        let ptr = data.as_ptr() as *mut c_void;
        if let Some(buf) = self.live_buffer(ptr as usize, bytes) {
            return Ok(HostView::new(ViewInner::Shared(buf)));
        }
        if bytes > 0
            && (ptr as usize).is_multiple_of(PAGE)
            && bytes.is_multiple_of(PAGE)
            && bytes <= self.max_buffer_len
        {
            // SAFETY: `ptr` is non-null, page-aligned and valid for `bytes` bytes for 'a, which
            // the returned view borrows.
            if let Some(raw) = unsafe {
                self.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::new_unchecked(ptr),
                        bytes,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            } {
                return Ok(HostView::new(ViewInner::Shared(MetalBuffer {
                    raw: RawBuffer::new(raw),
                    len: bytes,
                })));
            }
        }
        let buf = self.pooled(bytes)?;
        tracing::debug!(bytes, "openvm-metal: buffer_view copies its input");
        // SAFETY: `data` is valid for `bytes` bytes and the fresh pooled buffer holds at least
        // `bytes`; they do not overlap.
        unsafe { parallel_copy(data.as_ptr() as *const u8, buf.contents(), bytes) };
        Ok(HostView::new(ViewInner::Copied(buf)))
    }

    /// Encodes the dispatches that `f` records into one command buffer, runs it and waits.
    /// Dispatches run in order, each after the previous one finished. Returns the GPU time in
    /// seconds.
    ///
    /// Buffers bound in `f` must outlive this call (the `'b` of [`Arg::Buf`]), so a buffer made
    /// inside `f` cannot go back to the pool before the GPU is done with it.
    ///
    /// Everything from creating the command buffer to reading its status runs inside one
    /// autorelease pool: Metal autoreleases a compute context and other temporaries per command
    /// buffer, and the calling thread (a rayon worker, a test thread) may have no pool. The command
    /// buffer and encoder handles are owned (`Retained`) and live until after
    /// `waitUntilCompleted`; only Rust values leave the pool.
    pub fn run<'b>(&self, f: impl FnOnce(&mut Batch<'_, 'b>)) -> Result<f64, MetalError> {
        autoreleasepool(|_| self.run_in_pool(f))
    }

    fn run_in_pool<'b>(&self, f: impl FnOnce(&mut Batch<'_, 'b>)) -> Result<f64, MetalError> {
        let command_buffer = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError("no command buffer".into()))?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| MetalError("no compute encoder".into()))?;
        let mut batch = Batch {
            ctx: self,
            encoder: &encoder,
            _buffers: PhantomData,
        };
        // Metal aborts the process when an encoder is dropped before it ends, which would hide the
        // message of a panic in `f`.
        let recorded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut batch)));
        encoder.endEncoding();
        if let Err(panic) = recorded {
            std::panic::resume_unwind(panic);
        }
        let start = std::time::Instant::now();
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        if command_buffer.status() != MTLCommandBufferStatus::Completed {
            let error = command_buffer
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_default();
            return Err(MetalError(format!("command buffer failed: {error}")));
        }
        let gpu = command_buffer.GPUEndTime() - command_buffer.GPUStartTime();
        tracing::debug!(
            gpu_ms = gpu * 1e3,
            wall_ms = start.elapsed().as_secs_f64() * 1e3,
            "metal_run"
        );
        // The GPU is done: the encoder and command buffer may go now.
        drop(encoder);
        drop(command_buffer);
        Ok(gpu)
    }
}

/// A kernel argument, bound to the next buffer index. Buffers live for `'b`, the whole
/// [`MetalContext::run`] call; constant bytes are copied when the dispatch is encoded.
pub enum Arg<'b, 'c> {
    /// A buffer and a byte offset into it.
    Buf(&'b MetalBuffer, usize),
    /// Small constant data (at most 4 KiB).
    Bytes(&'c [u8]),
}

pub struct Batch<'e, 'b> {
    ctx: &'e MetalContext,
    encoder: &'e ProtocolObject<dyn MTLComputeCommandEncoder>,
    _buffers: PhantomData<&'b MetalBuffer>,
}

impl<'b> Batch<'_, 'b> {
    fn bind(&self, kernel: &'static str, args: &[Arg<'b, '_>]) -> usize {
        let pipeline = self.ctx.pipeline(kernel);
        self.encoder.setComputePipelineState(&pipeline.0);
        for (index, arg) in args.iter().enumerate() {
            // SAFETY: the buffer outlives the command buffer ('b); bytes are copied now.
            unsafe {
                match arg {
                    Arg::Buf(buf, offset) => {
                        assert!(*offset <= buf.len, "openvm-metal: offset past buffer end");
                        self.encoder
                            .setBuffer_offset_atIndex(Some(&*buf.raw), *offset, index)
                    }
                    Arg::Bytes(bytes) => {
                        assert!(
                            bytes.len() <= 4096,
                            "openvm-metal: constant data over 4 KiB"
                        );
                        self.encoder.setBytes_length_atIndex(
                            NonNull::new_unchecked(bytes.as_ptr() as *mut c_void),
                            bytes.len(),
                            index,
                        )
                    }
                }
            }
        }
        pipeline.0.maxTotalThreadsPerThreadgroup()
    }

    /// Runs `kernel` on `threads` threads (one per grid position).
    ///
    /// # Safety
    /// The kernel must only read and write inside the bound buffer ranges for this grid, and must
    /// not write buffers that alias host data ([`MetalContext::buffer_view`]).
    pub unsafe fn dispatch(&mut self, kernel: &'static str, args: &[Arg<'b, '_>], threads: usize) {
        if threads == 0 {
            return;
        }
        let max = self.bind(kernel, args);
        let width = max.min(256).min(threads.next_power_of_two());
        self.encoder.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Runs `kernel` on `groups` threadgroups of `group_size` threads (a multiple of 32).
    ///
    /// # Safety
    /// As [`Self::dispatch`].
    pub unsafe fn dispatch_groups(
        &mut self,
        kernel: &'static str,
        args: &[Arg<'b, '_>],
        groups: usize,
        group_size: usize,
    ) {
        let max = self.bind(kernel, args);
        assert!(group_size <= max && group_size.is_multiple_of(32));
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: group_size,
                height: 1,
                depth: 1,
            },
        );
    }
}

impl<'b> Batch<'_, 'b> {
    /// Runs `kernel` on a 2D grid of `groups` threadgroups of `group` threads each, with
    /// `tg_bytes` bytes of threadgroup memory at threadgroup index 0 (0 for none).
    ///
    /// # Safety
    /// As [`Self::dispatch`].
    pub unsafe fn dispatch_tiles(
        &mut self,
        kernel: &'static str,
        args: &[Arg<'b, '_>],
        groups: [usize; 2],
        group: [usize; 2],
        tg_bytes: usize,
    ) {
        if groups[0] == 0 || groups[1] == 0 {
            return;
        }
        let max = self.bind(kernel, args);
        assert!(group[0] >= 1 && group[1] >= 1 && group[0] * group[1] <= max);
        if tg_bytes > 0 {
            assert!(
                tg_bytes <= self.ctx.max_tg_memory,
                "openvm-metal: threadgroup memory"
            );
            // Metal wants a multiple of 16 bytes.
            self.encoder
                .setThreadgroupMemoryLength_atIndex(tg_bytes.next_multiple_of(16), 0);
        }
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups[0],
                height: groups[1],
                depth: 1,
            },
            MTLSize {
                width: group[0],
                height: group[1],
                depth: 1,
            },
        );
    }
}

/// A shared CPU/GPU buffer.
pub struct MetalBuffer {
    raw: RawBuffer,
    len: usize,
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn contents(&self) -> *mut u8 {
        self.raw.contents().as_ptr() as *mut u8
    }

    /// The buffer as `len / size_of::<T>()` values of `T`.
    ///
    /// # Safety
    /// No GPU work may write the buffer while the slice lives, and `T` must accept any bytes the
    /// buffer holds.
    pub unsafe fn as_slice<T>(&self) -> &[T] {
        std::slice::from_raw_parts(
            self.contents() as *const T,
            self.len / std::mem::size_of::<T>(),
        )
    }

    /// # Safety
    /// As [`Self::as_slice`], and no other view of the buffer may be used meanwhile.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice<T>(&self) -> &mut [T] {
        std::slice::from_raw_parts_mut(
            self.contents() as *mut T,
            self.len / std::mem::size_of::<T>(),
        )
    }
}

/// See [`MetalContext::buffer_view`]. It borrows the host data for `'a`, and only lends out its
/// buffer by reference, so the buffer cannot outlive the data or its pool lease.
pub struct HostView<'a> {
    inner: ViewInner,
    _data: PhantomData<&'a [u32]>,
}

enum ViewInner {
    /// The host memory itself (a no-copy alias or the pooled buffer it lives in).
    Shared(MetalBuffer),
    /// A copy in a pooled buffer.
    Copied(PooledBuffer),
}

impl HostView<'_> {
    fn new(inner: ViewInner) -> Self {
        Self {
            inner,
            _data: PhantomData,
        }
    }

    /// Whether the data was copied into a pooled buffer (not page-aligned, or no alias possible).
    pub fn is_copy(&self) -> bool {
        matches!(self.inner, ViewInner::Copied(_))
    }
}

impl std::ops::Deref for HostView<'_> {
    type Target = MetalBuffer;
    fn deref(&self) -> &MetalBuffer {
        match &self.inner {
            ViewInner::Shared(buf) => buf,
            ViewInner::Copied(buf) => buf,
        }
    }
}

/// `memcpy` on several threads: one thread copies about 10 GB/s, well below memory bandwidth.
///
/// # Safety
/// `src` must be valid for reads and `dst` for writes of `bytes` bytes, and the ranges must not
/// overlap.
pub unsafe fn parallel_copy(src: *const u8, dst: *mut u8, bytes: usize) {
    const CHUNK: usize = 64 << 20;
    if bytes <= CHUNK {
        // SAFETY: the caller passes valid, non-overlapping ranges of `bytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(8, |n| n.get())
        .min(16);
    let per = bytes.div_ceil(threads).next_multiple_of(PAGE);
    let (src, dst) = (src as usize, dst as usize);
    let copy = move |start: usize, len: usize| {
        // SAFETY: as above; the chunks do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping((src + start) as *const u8, (dst + start) as *mut u8, len)
        }
    };
    std::thread::scope(|scope| {
        for start in (0..bytes).step_by(per) {
            let len = per.min(bytes - start);
            // If the OS has no thread to spare, this chunk is copied here instead.
            if std::thread::Builder::new()
                .spawn_scoped(scope, move || copy(start, len))
                .is_err()
            {
                copy(start, len);
            }
        }
    });
}

/// A buffer on loan from the context's pool; see [`MetalContext::pooled`].
pub struct PooledBuffer {
    buf: MetalBuffer,
    ctx: &'static MetalContext,
}

impl std::ops::Deref for PooledBuffer {
    type Target = MetalBuffer;
    fn deref(&self) -> &MetalBuffer {
        &self.buf
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        self.ctx.give_back(self.buf.raw.clone());
    }
}

/// Plain data that can be sent to a kernel as bytes.
///
/// # Safety
/// The type has no padding bytes and no interior mutability, so every byte is initialized.
pub unsafe trait Pod: Copy + 'static {}

// SAFETY: integers have no padding.
unsafe impl Pod for u32 {}
// SAFETY: arrays of padding-free types have no padding.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Views a plain-data value as bytes, for [`Arg::Bytes`].
pub fn bytes_of<T: Pod>(value: &T) -> &[u8] {
    // SAFETY: `T: Pod` has no padding, so all `size_of::<T>()` bytes are initialized.
    unsafe { std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// A buffer that aliases host memory kernels may write; see [`MetalContext::buffer_alias_mut`].
pub struct HostAliasMut<'a> {
    buf: MetalBuffer,
    _data: PhantomData<&'a mut [u32]>,
}

impl std::ops::Deref for HostAliasMut<'_> {
    type Target = MetalBuffer;
    fn deref(&self) -> &MetalBuffer {
        &self.buf
    }
}

impl MetalContext {
    /// A buffer over `data` itself, without a copy, so kernels can write it. `data` must start on a
    /// page boundary and be a whole number of pages; otherwise (or if Metal refuses) this fails and
    /// the caller picks another route. `data` stays borrowed until the alias is dropped, so the
    /// host cannot touch it while kernels may write it.
    pub fn buffer_alias_mut<'a>(
        &'static self,
        data: &'a mut [u32],
    ) -> Result<HostAliasMut<'a>, MetalError> {
        autoreleasepool(|_| {
            let bytes = std::mem::size_of_val(data);
            let ptr = data.as_mut_ptr() as *mut c_void;
            if bytes == 0
                || !(ptr as usize).is_multiple_of(PAGE)
                || !bytes.is_multiple_of(PAGE)
                || bytes > self.max_buffer_len
            {
                return Err(MetalError(format!(
                    "cannot alias {bytes} bytes at {ptr:p}: not page-aligned pages within the device limit"
                )));
            }
            // SAFETY: `ptr` is non-null, page-aligned and valid for `bytes` bytes for 'a, which the
            // returned alias borrows mutably; no deallocator, so Metal never frees the memory.
            let raw = unsafe {
                self.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::new_unchecked(ptr),
                        bytes,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            }
            .ok_or_else(|| MetalError(format!("cannot alias {bytes} bytes of host memory")))?;
            Ok(HostAliasMut {
                buf: MetalBuffer {
                    raw: RawBuffer::new(raw),
                    len: bytes,
                },
                _data: PhantomData,
            })
        })
    }
}
