//! Two CPU micro-benchmarks behind the trace generation numbers:
//!
//! - first touch: filling a fresh, zeroed 2 GiB trace matrix page by page, with 1 and N threads,
//!   against filling the same memory a second time, and against a recycled allocation;
//! - lookup counters: shared `AtomicU32` histogram adds against per-thread counters, on uniform
//!   bins and on a skewed distribution with one hot bin.
//!
//! Usage: cargo run --release --example microbench -- [touch|atomics]

use std::{
    sync::atomic::{AtomicU32, Ordering::Relaxed},
    time::Instant,
};

use openvm_stark_backend::p3_field::PrimeCharacteristicRing;
use openvm_stark_sdk::config::baby_bear_poseidon2::F;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;

const PAGE_WORDS: usize = 16 * 1024 / 4;

/// Writes one word per page, as the first write to every page of a new allocation does.
fn touch(words: &mut [u32], threads: usize) {
    let chunk = words.len().div_ceil(threads).next_multiple_of(PAGE_WORDS);
    words.par_chunks_mut(chunk).for_each(|c| {
        for page in c.chunks_mut(PAGE_WORDS) {
            page[0] = 1;
        }
    });
}

/// Writes every word, as a trace fill does.
fn fill(words: &mut [u32], threads: usize) {
    let chunk = words.len().div_ceil(threads).next_multiple_of(PAGE_WORDS);
    words.par_chunks_mut(chunk).for_each(|c| {
        for (i, w) in c.iter_mut().enumerate() {
            *w = i as u32;
        }
    });
}

fn bench_touch() {
    let gib = 2usize;
    let len = gib << 28; // words
    let total_threads = rayon::current_num_threads();
    println!("threads in the pool: {total_threads}");
    for threads in [1, 4, total_threads.min(16), total_threads] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        // zero_vec is what the record arena uses: a zeroed allocation.
        let mut v: Vec<F> = F::zero_vec(len);
        let aligned = (v.as_ptr() as usize) % (16 * 1024) == 0;
        let words: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u32, len) };
        let t = Instant::now();
        pool.install(|| touch(words, threads));
        let first_touch = t.elapsed().as_secs_f64();
        let t = Instant::now();
        pool.install(|| touch(words, threads));
        let second_touch = t.elapsed().as_secs_f64();
        let t = Instant::now();
        pool.install(|| fill(words, threads));
        let warm_fill = t.elapsed().as_secs_f64();
        drop(v);
        // A fresh allocation of the same size after the free: does the allocator hand back warm
        // pages?
        let mut v2: Vec<F> = F::zero_vec(len);
        let words2: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(v2.as_mut_ptr() as *mut u32, len) };
        let t = Instant::now();
        pool.install(|| touch(words2, threads));
        let retouch = t.elapsed().as_secs_f64();
        println!(
            "{threads:>3} threads: first touch of {gib} GiB {:>7.1} ms ({:.2} s/GiB per thread-set), \
             second touch {:>6.1} ms, full fill of warm pages {:>6.1} ms, \
             touch after free+realloc {:>7.1} ms; page aligned: {aligned}",
            first_touch * 1e3,
            first_touch / gib as f64,
            second_touch * 1e3,
            warm_fill * 1e3,
            retouch * 1e3,
        );
    }
    // How often a large allocation is page aligned.
    let aligned = (0..64)
        .filter(|_| {
            let v: Vec<F> = F::zero_vec(1 << 22);
            (v.as_ptr() as usize) % (16 * 1024) == 0
        })
        .count();
    println!("64 allocations of 16 MiB: {aligned} page aligned");
}

fn bench_atomics() {
    let bins = 1usize << 18;
    let total_threads = rayon::current_num_threads();
    let per_thread = 1usize << 24;
    for threads in [1, 4, total_threads.min(16), total_threads] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for (name, hot) in [
            ("uniform", 0.0f64),
            ("10% hot bin", 0.1),
            ("60% hot bin", 0.6),
        ] {
            let hist: Vec<AtomicU32> = (0..bins).map(|_| AtomicU32::new(0)).collect();
            let t = Instant::now();
            pool.install(|| {
                (0..threads).into_par_iter().for_each(|t| {
                    let mut rng = StdRng::seed_from_u64(t as u64);
                    for _ in 0..per_thread {
                        let bin = if rng.random_bool(hot) {
                            0
                        } else {
                            rng.random_range(0..bins)
                        };
                        hist[bin].fetch_add(1, Relaxed);
                    }
                })
            });
            let shared = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let merged: Vec<u32> = pool.install(|| {
                (0..threads)
                    .into_par_iter()
                    .map(|t| {
                        let mut rng = StdRng::seed_from_u64(t as u64);
                        let mut local = vec![0u32; bins];
                        for _ in 0..per_thread {
                            let bin = if rng.random_bool(hot) {
                                0
                            } else {
                                rng.random_range(0..bins)
                            };
                            local[bin] += 1;
                        }
                        local
                    })
                    .reduce(
                        || vec![0u32; bins],
                        |mut a, b| {
                            a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                            a
                        },
                    )
            });
            let local = t.elapsed().as_secs_f64();
            // The two must agree.
            assert!(hist.iter().zip(&merged).all(|(a, b)| a.load(Relaxed) == *b));
            let ops = (threads * per_thread) as f64;
            println!(
                "{threads:>3} threads {name:<12} shared atomics {:>6.2} ns/add/thread, per-thread counters {:>6.2} ns/add/thread",
                shared * 1e9 * threads as f64 / ops,
                local * 1e9 * threads as f64 / ops,
            );
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "touch".into());
    match mode.as_str() {
        "touch" => bench_touch(),
        "atomics" => bench_atomics(),
        _ => panic!("touch or atomics"),
    }
}
