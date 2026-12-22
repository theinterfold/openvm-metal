// Stacking kernels: row-major traces into the column-major stacked matrix.

struct StackParams {
    uint height; // trace rows
    uint width;  // trace columns
    uint len;    // rows of each column's slice of the stacked matrix (the trace height)
    uint start;  // stacked-matrix word of the first column's first row
    uint tw;     // tile columns, at most 32
    uint th;     // tile rows, 1024 / tw
};

constant uint STACK_GROUP = 256;

// dst[start + c * len + r] = src[r * width + c] for one tile of th rows and tw columns per
// threadgroup. Both sides run along contiguous memory: the tile is loaded in source order and
// stored in destination order, through threadgroup memory with an odd pitch.
kernel void stack_tile(device const uint* src [[buffer(0)]],
                       device uint* dst [[buffer(1)]],
                       constant StackParams& p [[buffer(2)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tile[1536];
    uint r0 = group.x * p.th;
    uint c0 = group.y * p.tw;
    uint th = min(p.th, p.height - r0);
    uint tw = min(p.tw, p.width - c0);
    uint pitch = p.tw | 1u;
    uint n = th * tw;
    for (uint e = tid; e < n; e += STACK_GROUP) {
        uint tr = e / tw;
        uint tc = e - tr * tw;
        tile[tr * pitch + tc] = src[(ulong)(r0 + tr) * p.width + c0 + tc];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < n; e += STACK_GROUP) {
        uint tc = e / th;
        uint tr = e - tc * th;
        dst[(ulong)p.start + (ulong)(c0 + tc) * p.len + r0 + tr] = tile[tr * pitch + tc];
    }
}

// dst[start .. start + count) = 0; `range` is (start, count).
kernel void stack_zero(device uint* dst [[buffer(0)]],
                       constant uint2& range [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= range.y) return;
    dst[range.x + gid] = 0u;
}
