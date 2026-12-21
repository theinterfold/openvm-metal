# Integrate and measure OpenVM Metal

## How the prover runs

The OpenVM CPU prover coordinates the proof and verification. On macOS the Metal path handles eligible Merkle trees, lookup fractions and GKR, Reed–Solomon transforms, WHIR codewords, multilinear conversion and weight updates. The CPU combines constraint and lookup evaluation and folds rows. Small inputs and unsupported layouts can stay on the CPU.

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
| `OPENVM_METAL_CHECK=1` | Compare accelerated results against CPU reference calculations. Use this outside timed runs. |
| `OPENVM_METAL_POOL_GIB=4` | Retain up to 4 GiB of idle buffers for reuse. The default is 12 GiB. This setting does not cap live allocations or total process memory. |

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

| Mode | Segments in the guest | Trace generation | Proving | Whole guest, estimated |
| --- | ---: | ---: | ---: | ---: |
| Upstream stark-backend v2.0.1 | 407 | 0.40 s | 11.10 s | 78.0 min |
| This fork, `OPENVM_METAL=0` | 407 | 0.39 s | 8.89 s | 62.9 min |
| This fork, `OPENVM_METAL=1` | 740 | 0.26 s | 1.30 s | 19.2 min |

The estimate multiplies the segment count by the per-segment medians. With Metal on, the whole guest is about **4.1×** faster than upstream. The CPU changes alone give about 1.24×. Each Metal segment recorded NTT, Merkle, WHIR, GKR and GKR input steps on the GPU and no fallbacks.

With Metal on, the memory model charges the GPU working set, so the same budget cuts about 51% as many trace cells per segment and the guest needs 740 segments instead of 407. The aggregation tree grows with the segment count. That cost is outside these numbers.

A single-threaded check (`RAYON_NUM_THREADS=1`) on segment 0 compared the fork with upstream. The application verifying key was byte-identical in all three modes. With Metal off, the segment proof was byte-identical to upstream. With Metal on, the segment boundaries differ, so the proof cannot be compared byte for byte. The stock v2.0.1 CPU verifier accepted it against the same verifying key and rejected a copy with one changed byte.

The standalone example uses synthetic traces. Its CPU and GPU modes share the updated host code. Its timings answer a different question from the table. No private workload or original deployment artifacts are required or included.

## Validation limits

On the M5 Ultra, `checked_gpu_proof_verifies` and the regular test suite (`--test-threads=1`) passed. The regular tests check the Metal paths against CPU calculations, verify complete test proofs and exercise CPU fallbacks. The optional Apple **Shader Validation** instrumentation intermittently produced a different Merkle leaf digest for some partial input widths on the test Mac. This was reproducible with the original shader under that instrumentation. The same tests passed without it and with Metal **API Validation** alone. Treat any mismatch as a failed run. Keep verification enabled and report the chip, macOS version, command and failing test without including witness data.
