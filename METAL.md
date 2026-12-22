# Integrate and measure OpenVM Metal

## How the prover runs

The OpenVM CPU prover coordinates the proof and verification. On macOS the Metal path handles trace stacking, Reed–Solomon transforms, Merkle trees, lookup fractions and GKR, constraint and lookup evaluation with its folds, the stacked opening reduction, the WHIR sumcheck and codewords, and large proof-of-work searches. The stacked matrix, the codeword and the WHIR state stay in GPU buffers between steps. The CPU runs the transcript, the last small rounds of each sumcheck, small traces and layouts the kernels do not support (for example, constraint round 0 of very wide traces). [`worker/metal-tracegen`](worker/metal-tracegen) also builds the traces of eight RV32IM chips on the GPU.

The Merkle trees use either digest of the SDK: BabyBear Poseidon2 (`[BabyBear; 8]`, the application, leaf and internal proofs) or BN254 Poseidon2 (`[Bn254; 1]`, the root proof). The BN254 kernels run the width-3 row hash over BabyBear values packed 8 to a BN254 element and the width-2 compression, in 32-bit Montgomery limbs, with the round constants of the configuration's hasher. A hasher without declared constants (`MerkleHasher::bn254_poseidon2`) has its trees hashed on the CPU, over codewords the GPU still made. The proof-of-work searches of the BN254 transcript (12 bits and more, set with `OPENVM_METAL_GRIND_MIN_BITS`) run on the GPU with the constants of the default permutation, which the SDK's BN254 CPU engine declares when it is built; the transcript checks every witness the GPU finds.

The shader sources ship with the Rust crates. The runtime compiles them on the Mac and uses shared GPU memory. The CPU can finish an operation if a kernel is unavailable. The verification example checks the execution counters so this behavior cannot produce a misleading GPU benchmark.

## Connect a local SDK application

The integration used OpenVM SDK v2.0.2 and stark-backend v2.0.1. For an application in a directory next to this checkout, merge the following entries into the application's workspace manifest. Change the relative paths if needed. Apply the patch at the workspace root. Keep the application’s other dependencies.

```toml
[dependencies]
openvm-stark-backend = { git = "https://github.com/openvm-org/stark-backend.git", tag = "v2.0.1", default-features = false, features = ["metal"] }

[patch."https://github.com/openvm-org/stark-backend.git"]
openvm-stark-backend = { path = "../openvm-metal/stark-backend/crates/stark-backend" }
openvm-codec-derive = { path = "../openvm-metal/stark-backend/crates/stark-backend/codec-derive" }
openvm-stark-sdk = { path = "../openvm-metal/stark-backend/crates/stark-sdk" }
openvm-cpu-backend = { path = "../openvm-metal/stark-backend/crates/cpu-backend" }
openvm-cuda-backend = { path = "../openvm-metal/stark-backend/crates/cuda-backend" }
openvm-cuda-builder = { path = "../openvm-metal/stark-backend/crates/cuda-builder" }
openvm-cuda-common = { path = "../openvm-metal/stark-backend/crates/cuda-common" }
```

Use the CPU prover with the `metal` feature. Leave `cuda` off for the Mac. The standalone test package also enables `metal-test-hooks` for fault injection. Keep those hooks out of application builds.

Run `cargo +1.91.1 tree -e features -i openvm-stark-backend` in the application. Confirm that it resolves to the local checkout and includes the `metal` feature. Build a release binary. Keep the usual application verification and public output checks.

## Controls

| Environment setting | Effect |
| --- | --- |
| `OPENVM_METAL=1` | Try the Metal kernels on supported inputs. |
| `OPENVM_METAL=0` | Run the CPU paths. Start a new process to switch backends. |
| `OPENVM_METAL_CHECK=1` | Compare accelerated results against CPU reference calculations, including the rows and lookup counts of GPU traces. Use this outside timed runs. |
| `OPENVM_METAL_POOL_GIB=48` | Retain up to 48 GiB of idle buffers for reuse. The default is 12 GiB. A limit below what one proof uses makes every proof allocate its buffers again: 32 GiB segments need about 48. This setting does not cap live allocations or total process memory. |
| `OPENVM_METAL_RESIDENT=0` | Let Metal map pooled buffers for each command buffer instead of keeping them mapped (macOS 15 and later). For timing comparisons. |
| `OPENVM_METAL_GRIND_MIN_BITS=16` | Proof-of-work searches with fewer bits stay on the CPU. |
| `OPENVM_METAL_TRACEGEN=0` | Keep trace generation on the CPU in workers that use `metal-tracegen`. |
| `OPENVM_METAL_BN254_HASH=0` | Hash BN254 Merkle trees (the root proof) on the CPU. The Reed–Solomon encodings and WHIR codewords stay on the GPU. For timing comparisons. |
| `OPENVM_METAL_ZEROCHECK=0` | Keep the batch-constraint sumcheck (round 0, the folds and the MLE rounds) on the CPU. For timing comparisons. |
| `OPENVM_METAL_ZEROCHECK_ROUND0=0`, `OPENVM_METAL_ZEROCHECK_EVAL=0` | Keep only round 0, or only the MLE-round evaluation (the folds stay on the GPU), on the CPU. For timing comparisons. |
| `OPENVM_METAL_ZEROCHECK_MIN_ROWS=16384` | Traces with fewer rows stay on the CPU in the batch-constraint sumcheck. |
| `OPENVM_METAL_ZEROCHECK_HANDOFF_LOG=7` | A trace with at most `2^7` rows left in the MLE rounds goes back to the CPU. |

If an application uses a tracing subscriber, enable `openvm_metal_common=debug` in its log filter. Look for `openvm-metal: on` and `metal_run`. The first message identifies a device. The second records executed GPU work. For a failed run, check that `uname -m` reports `arm64`, that the command line tools are installed and that no environment override disables Metal.

## What was measured

On an M5 Pro with 24 GB, the original Metal port and an intermediate build processed the same three 12-segment windows of a private OpenVM workload. Each window included 12 application proofs, three leaf proofs and two internal proofs. Both used a 4 GiB idle buffer pool. All proofs verified and the public values and trace metadata matched.

| Timed work | Original Metal | Updated Metal, run 1 | Updated Metal, run 2 |
| --- | ---: | ---: | ---: |
| Segments 0–11 and aggregation | 88.60 s | 48.67 s | 40.24 s |
| Segments 336–347 and aggregation | 88.07 s | 40.78 s | 40.39 s |
| Segments 6500–6511 and aggregation | 99.02 s | 47.42 s | 45.99 s |
| All 51 proofs | 275.69 s | 136.87 s | 126.62 s |

The two updated totals averaged 131.75 s, a **2.09× speedup** over the original Metal run. The build included CPU and GPU changes. The measurements preceded the final row-folding change. They exclude setup, guest metering, prefix execution, the full aggregation tree and the final wrapper. They establish neither a 10× speedup nor parity with CUDA.

A separate check on the final backend used the release worker and the middle 17 proofs. Proving and verification took 40.785 s, down from 86.136 s on the original release build (2.11×). Including startup, guest metering and prefix execution, the command took 117.66 s, down from 161.08 s (1.37×). All 17 proofs verified on both builds. These timings include host activity that can vary between runs.

### M5 Ultra, CRISP guest segments

On a Mac Studio with an M5 Ultra (64 GPU cores, 256 GB, macOS 27.2, commit `e23171b`), the first eight application segments of the public CRISP guest (OpenVM v2.0.2) were proved with the SDK's 8 GiB segment memory budget and the default Rayon pool. Each mode ran twice, in opposite order. The table gives medians per segment. Trace generation and proving exclude guest metering (5.7 s in every mode).

| Mode | Segments in the guest | Trace generation | Proving | Segment work for the guest, estimated |
| --- | ---: | ---: | ---: | ---: |
| Upstream stark-backend v2.0.1 | 407 | 0.40 s | 11.10 s | 78.0 min |
| This fork, `OPENVM_METAL=0` | 407 | 0.39 s | 8.89 s | 62.9 min |
| This fork, `OPENVM_METAL=1` | 740 | 0.26 s | 1.30 s | 19.2 min |

The estimate multiplies the segment count by the per-segment medians of trace generation and proving. It covers only that work. It excludes guest metering, aggregation and the final wrapper, so it is not a whole-guest or end-to-end speedup. On that segment work, Metal is about **4.1×** faster than upstream. The CPU changes alone give about 1.24×. Each Metal segment recorded NTT, Merkle, WHIR, GKR and GKR input steps on the GPU and no fallbacks.

With Metal on, the memory model charges the GPU working set, so the same budget cuts about 51% as many trace cells per segment and the guest needs 740 segments instead of 407. The aggregation tree grows with the segment count, so aggregation takes more proofs with Metal on. Its cost was not measured and can reduce the end-to-end gain.

#### Parallel segment workers

Proving several segments at once in one process also helps with Metal on: the CPU evaluates constraints for one segment while the GPU works on another. Each run proved the first 24 segments with a pipeline whose workers share the process's Rayon pool and Metal context. Metal runs used `OPENVM_METAL_POOL_GIB=4`. Each Metal worker count ran twice, up and then down, and upstream ran before and after them. The machine was not idle (load average 24–43). The wall-time column is the run's elapsed time divided by the 24 segments, with several segments in flight. It is not the latency of one segment proof, so it is not comparable to the per-segment medians in the table above.

| Mode | Workers | Wall time / segment count | Segment work for the guest, estimated | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Upstream stark-backend v2.0.1 | 4 | 7.22 s | 49.0 min | 116 GB |
| This fork, `OPENVM_METAL=1` | 1 | 1.72 s | 21.2 min | 12.5 GB |
| This fork, `OPENVM_METAL=1` | 2 | 1.25 s | 15.4 min | 17.7 GB |
| This fork, `OPENVM_METAL=1` | 3 | 1.21 s | 14.9 min | 22 GB |
| This fork, `OPENVM_METAL=1` | 4 | 1.16 s | 14.2 min | 26 GB |

The wall time includes trace generation and proving, because the pipeline overlaps preflight execution and trace generation with proving. On this segment work, four Metal workers are about 3.4× faster than four upstream workers. Most of the gain over one worker comes with the second. The same exclusions apply: metering, aggregation of 740 rather than 407 segments, and the wrapper. In a separate four-worker run, each of the 24 segment proofs passed the verifier against the application verifying key. That check does not cover the links between segments.

#### End to end with the production worker

The production worker proved the CRISP guest end to end: application proof, leaf and internal aggregation, root proof and Halo2 EVM proof. It then checked the EVM proof, the application identity and the journal. It was built twice from the same source, on upstream stark-backend v2.0.1 and on this fork, and ran once per build on the 3-ballot fixture. It proves segments one after another and aggregates sequentially. Load average was 22–32.

| Stage | Upstream | This fork, `OPENVM_METAL=1` |
| --- | ---: | ---: |
| Application proof (metering and every segment) | 78.3 min | 27.5 min |
| Aggregation (leaf, internal and root) | 10.9 min | 7.5 min |
| Halo2 EVM proof | 1.2 min | 1.2 min |
| **Total** | **90.4 min** | **36.2 min** |
| Peak RSS | 36.6 GB | 41.6 GB |

End to end, Metal was **2.5×** faster. Both runs produced a seal that the worker verified. The seals differ because the segment boundaries differ. Aggregation of 740 segments with Metal still took less time than aggregation of 407 segments on the CPU.

#### Parallel worker and larger segments

A variant of the worker, [`worker/parallel-prover`](worker/parallel-prover), changed only how it schedules work. One producer runs metering, preflight execution and trace generation in order, while N workers prove segments. The leaf aggregation layer is proved by N threads. The internal layers, root, Halo2 proof and final checks are unchanged. The segment memory budget is a prover setting. With 16 GiB and 32 GiB budgets, the worker's `check` still matched the application VM commitment, which covers the application verifying key, and the aggregation key.

First, the budget alone. With Metal on, the first eight segments at each budget ran twice, in opposite order. Load average was 26–36.

| Budget | Segments in the guest | Proving per segment | Trace generation per segment | Segment work, estimated | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 GiB | 740 | 1.48 s | 0.29 s | 21.7 min | 11 GB |
| 16 GiB | 349 | 2.32 s | 0.46 s | 16.1 min | 16 GB |
| 32 GiB | 171 | 3.89 s | 0.83 s | 13.5 min | 25 GB |

Then end to end with the production worker on the 3-ballot fixture, all with Metal on. Each run verified the EVM proof, the application identity and the journal. Load average was 25–39.

| Worker | Application proof | Aggregation | Halo2 EVM proof | Total | Peak RSS | Peak memory footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential, 8 GiB (table above) | 27.5 min | 7.5 min | 1.2 min | 36.2 min | 41.6 GB | — |
| Parallel, 8 GiB, 4 workers | 12.6 min | 5.0 min | 1.1 min | 18.7 min | 41.0 GB | 43.8 GB |
| Parallel, 32 GiB, 1 worker | 12.5 min | 2.2 min | 1.1 min | 15.8 min | 40.9 GB | 49.5 GB |
| Parallel, 32 GiB, 4 workers | 9.7 min | 1.7 min | 1.1 min | **12.5 min** | 79.5 GB | 142 GB |

With 32 GiB segments and four workers, the full proof took 12.5 minutes, against 90.4 minutes for the upstream worker. Part of this gain is not specific to Metal. Scheduling and segment size would also speed up a CPU worker, and that combination was not measured. Four upstream workers were about 3.4× slower than four Metal workers on segment work (see above). Watch the 142 GB peak memory footprint on smaller machines.

The run logs and per-segment JSON for these measurements are in [`benchmarks/m5-ultra`](benchmarks/m5-ultra). They contain no witness data.

#### Most of the prover on the GPU

Later changes moved the remaining large CPU steps of a segment proof to the GPU, kept buffers mapped between command buffers and rewrote the worker's scheduling. The first six segments with a 32 GiB budget and a 48 GiB pool, old and new build alternating, load average 31–57:

| Build | Proving per segment, run 1 | Run 2 |
| --- | ---: | ---: |
| Before | 5.26 s | 5.72 s |
| After | 0.93 s | 0.90 s |

On a quieter machine the older build took 3.7–3.9 s per segment. The GPU was busy for about 0.56 s of each new proof.

End to end on the same 3-ballot fixture, 32 GiB segments, load average 21–33 at the start of each run. Every run verified the EVM proof, the application identity and the journal. Each configuration ran once.

| Worker | Segment proofs | Aggregation, after the last segment | Root proof | Halo2 EVM proof | Total | Peak memory footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 workers, 4 proofs at once | 341 s | 41 s | 33 s | 67 s | 8.0 min | 177 GB |
| 3 workers, 3 proofs at once | 317 s | 50 s | 33 s | 58 s | 7.6 min | 146 GB |
| 3 workers, 1 proof at once | 264 s | 28 s | 25 s | 63 s | 6.4 min | 100 GB |
| The same, traces on the GPU | 189 s | 27 s | 25 s | 63 s | **5.1 min** | 101 GB |
| 4 workers, 2 proofs at once, traces on the GPU, 80 GiB pool | 165 s | 37 s | 33 s | 61 s | 4.9 min | 157 GB |

The first run also derived the root proving key, which the worker then caches. Segment proofs side by side evict each other's buffers, so `PROVE_PROOFS` defaults to 1 while `PROVE_WORKERS` threads build traces in parallel. The last two rows differ by less than runs vary.

The table predates the BN254 kernels. With them, the root proof took 3.7 s instead of 25–33 s in a full verified run of the final code. That run shared the machine with large builds (load average 27–62; the unchanged Halo2 stage took 473 s), so its total of 17.4 min is not comparable with the table.

#### Aggregating while segments wait

The worker proves segments first, so with a full queue the segment proofs stay in memory until the last one is done. `PROVE_NODE_EVERY=N` runs a ready aggregation node after every N segments instead. Two rounds in the order shown, 3 workers, 1 proof at once, 48 GiB pool, load average 23–36 at the start of each run. Every run verified, with no fallbacks to the CPU.

| `PROVE_NODE_EVERY` | First aggregation at | Segments and aggregation | Total | Peak memory footprint |
| ---: | ---: | ---: | ---: | ---: |
| 0 (default) | 266 s, 198 s | 328 s, 249 s | 408 s, 337 s | 100.6 GB, 100.9 GB |
| 2 | 9 s, 8 s | 323 s, 274 s | 398 s, 367 s | 110.1 GB, 109.2 GB |
| 4 | 7 s, 8 s | 254 s, 258 s | 347 s, 376 s | 108.8 GB, 109.2 GB |

Aggregating early raised the peak by 8–9 GB in every run: a node running beside a segment proof needs more memory than the waiting proofs. The times vary more between rounds than between settings, so the default stays 0. In these runs the root proof took 2.6–3.7 s.

#### Where more time can come from

- **Halo2.** The EVM proof takes about 60 s on the CPU and does not grow with the guest.
- **Leaf fan-in.** `num_children_leaf` sets how many segments each leaf proof covers. The SDK uses the aggregation tree configuration to fix the root proof's trace heights, so changing it probably changes the root and EVM keys. Check key equality before using it.

A single-threaded check (`RAYON_NUM_THREADS=1`) on segment 0 compared the fork with upstream. The application verifying key was byte-identical in all three modes. With Metal off, the segment proof was byte-identical to upstream. With Metal on, the segment boundaries differ, so the proof cannot be compared byte for byte. The stock v2.0.1 CPU verifier accepted it against the same verifying key and rejected a copy with one changed byte.

The standalone example uses synthetic traces. Its CPU and GPU modes share the updated host code. Its timings answer a different question from the table. No private workload or original deployment artifacts are required or included.

## Validation limits

On the M5 Ultra, `checked_gpu_proof_verifies` and the regular test suite (`--test-threads=1`) passed. The regular tests check the Metal paths against CPU calculations, verify complete test proofs and exercise CPU fallbacks. The optional Apple **Shader Validation** instrumentation intermittently produced a different Merkle leaf digest for some partial input widths on the test Mac. This was reproducible with the original shader under that instrumentation. The same tests passed without it and with Metal **API Validation** alone. Treat any mismatch as a failed run. Keep verification enabled and report the chip, macOS version, command and failing test without including witness data.
