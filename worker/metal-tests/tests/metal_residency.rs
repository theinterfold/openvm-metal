//! openvm-metal: where does the wall time of a large GPU submit go? (bench; run with --ignored)
#![cfg(target_os = "macos")]

use std::time::Instant;

use openvm_metal_common::{bytes_of, context, Arg, MetalBuffer};

const N: usize = 1 << 27; // fractions, 32 bytes each: 4 GiB

fn fill(buf: &MetalBuffer, value: u32) -> f64 {
    let t = Instant::now();
    // SAFETY: no GPU work is pending.
    let words = unsafe { buf.as_mut_slice::<u32>() };
    std::thread::scope(|s| {
        for chunk in words.chunks_mut(words.len().div_ceil(12)) {
            s.spawn(move || chunk.fill(value));
        }
    });
    t.elapsed().as_secs_f64()
}

fn tree(leaves: &MetalBuffer, tree: &MetalBuffer) -> (f64, f64) {
    let ctx = context().unwrap();
    let t = Instant::now();
    let gpu = ctx.run(|batch| {
        for i in (14..27usize).rev() {
            let n = 1u32 << i;
            let child = if i == 26 { Arg::Buf(leaves, 0) } else { Arg::Buf(tree, (2usize << i) * 32) };
            // SAFETY: level i + 1 is read and level i written inside the two 4 GiB buffers.
            unsafe {
                batch.dispatch(
                    "gkr_tree_level",
                    &[child, Arg::Buf(tree, (1usize << i) * 32), Arg::Bytes(bytes_of(&n))],
                    n as usize,
                )
            };
        }
    })
    .expect("GPU run");
    (gpu, t.elapsed().as_secs_f64())
}

fn report(what: &str, (gpu, wall): (f64, f64)) {
    eprintln!("{what:<44} gpu {:7.1} ms  wall {:7.1} ms", gpu * 1e3, wall * 1e3);
}

#[test]
#[ignore]
fn residency_bench() {
    let ctx = context().expect("Metal");
    let leaves = ctx.pooled(N * 32).unwrap();
    let tr = ctx.pooled(N * 32).unwrap();
    eprintln!("cpu fill fresh leaves: {:.0} ms", fill(&leaves, 1) * 1e3);
    report("1 fresh buffers", tree(&leaves, &tr));
    report("2 again, no CPU writes", tree(&leaves, &tr));
    eprintln!("cpu fill leaves again: {:.0} ms", fill(&leaves, 2) * 1e3);
    report("3 after CPU rewrote leaves", tree(&leaves, &tr));
    drop((leaves, tr));
    let leaves = ctx.pooled(N * 32).unwrap();
    let tr = ctx.pooled(N * 32).unwrap();
    eprintln!("cpu fill pooled leaves: {:.0} ms", fill(&leaves, 3) * 1e3);
    report("4 pooled again (volatile round trip)", tree(&leaves, &tr));
    report("5 again", tree(&leaves, &tr));
    let plain = ctx.buffer(N * 32).unwrap();
    let plain_tree = ctx.buffer(N * 32).unwrap();
    eprintln!("cpu fill plain leaves: {:.0} ms", fill(&plain, 4) * 1e3);
    report("6 plain new buffers", tree(&plain, &plain_tree));
    report("7 plain again", tree(&plain, &plain_tree));
}

/// A panic while recording reaches the caller with its message; Metal would otherwise abort.
#[test]
fn a_panic_while_recording_unwinds() {
    let ctx = openvm_metal_common::context().unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ctx.run(|_| panic!("recording failed"));
    }))
    .unwrap_err();
    assert_eq!(*panic.downcast_ref::<&str>().unwrap(), "recording failed");
}
