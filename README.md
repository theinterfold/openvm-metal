# OpenVM Metal

Generate and verify an OpenVM STARK proof on an Apple silicon Mac. The Rust prover runs selected operations on the GPU through Metal. The examples create their own test data and keys locally. You do not need CUDA, a private guest, a proving service or a Halo2 setup.

## Quick start

Use a native `arm64` terminal on macOS. You need Xcode Command Line Tools and [rustup](https://rustup.rs/). If `xcode-select -p` fails, run `xcode-select --install` and finish the installer first.

```sh
git clone https://github.com/theinterfold/openvm-metal.git
cd openvm-metal/worker/metal-tests
rustup toolchain install 1.91.1 --profile minimal
OPENVM_METAL=1 cargo +1.91.1 run --release --locked --example prove
```

The first build downloads Rust dependencies. The runtime compiles the Metal shaders on your Mac. Look for `verification: all 4 proofs verified`, `GPU fallbacks to the CPU: 0` and `OK`. The example requires GPU work in NTT, Merkle and WHIR. A zero count for GKR input is normal for this workload.

The example uses 12 AIRs (constraint systems) with Fibonacci, interaction, cached and preprocessed traces. It generates keys locally, warms up once, then reports the median time to generate and verify a proof over three runs. Keep the test-only `OPENVM_METAL_FAULT` variable unset.

## Compare the same proof on CPU and Metal

Run these commands in the same terminal, one at a time. The process reads the backend settings once at startup.

```sh
OPENVM_METAL=0 OPENVM_METAL_CHECK=0 cargo +1.91.1 run --release --locked --example prove
OPENVM_METAL=1 OPENVM_METAL_CHECK=0 cargo +1.91.1 run --release --locked --example prove
```

Divide the CPU median by the Metal median. A ratio above one means Metal finished sooner. Small proofs can favor the CPU. This compares the two modes of the same checkout. It does not measure the gain over an earlier Metal revision.

### Mac Studio and larger workloads

The default largest trace has 65,536 rows. Use `--log-height 18` for 262,144 rows. The example accepts 16, 17 and 18.

```sh
OPENVM_METAL=0 OPENVM_METAL_CHECK=0 cargo +1.91.1 run --release --locked --example prove -- --log-height 18
OPENVM_METAL=1 OPENVM_METAL_CHECK=0 cargo +1.91.1 run --release --locked --example prove -- --log-height 18
```

On one M5 Pro with 24 GB, these commands gave the following results. These are sample measurements. They do not predict results on an Ultra.

| Largest trace | CPU | Metal | Speedup |
| --- | ---: | ---: | ---: |
| 65,536 rows | 733.88 ms | 440.79 ms | 1.66× |
| 262,144 rows | 2.18 s | 950.49 ms | 2.29× |

On one Mac Studio with an M5 Ultra (64 GPU cores, 256 GB, macOS 27.2, commit `e23171b`), two alternating passes gave the following medians. All proofs verified with no GPU fallbacks. The Ultra's CPU is faster, so the CPU column shrinks more than the Metal column on these small proofs.

| Largest trace | CPU | Metal | Speedup |
| --- | ---: | ---: | ---: |
| 65,536 rows | 680.78 ms | 577.73 ms | 1.18× |
| 131,072 rows | 967.37 ms | 704.91 ms | 1.37× |
| 262,144 rows | 1.46 s | 919.08 ms | 1.59× |

Record the chip, GPU core count, memory, macOS version, commit from `git rev-parse --short HEAD`, proof size and both medians. Use the same inputs and settings across machines. Leave the Mac on AC power and close other GPU workloads. Do not include serial numbers or private proof data.

## Check correctness

For an untimed check of the example, run `OPENVM_METAL=1 OPENVM_METAL_CHECK=1 cargo +1.91.1 run --release --locked --example prove`.

Run the following from `worker/metal-tests`. The first command generates a proof, compares accelerated values with the CPU and verifies the proof. The test asserts that the NTT, Merkle and WHIR kernels ran. The second runs the full set of regular tests, including forced CPU fallback and a negative control.

```sh
OPENVM_METAL=1 cargo +1.91.1 test --release --locked --test metal_prove checked_gpu_proof_verifies -- --exact
OPENVM_METAL=1 cargo +1.91.1 test --release --locked --tests -- --test-threads=1
```

For the first command, confirm that **one test passed**. A platform without macOS can compile out the Metal tests. The suite leaves large benchmarks disabled by default.

## Use the backend in a project

The [backend](stark-backend) is based on [OpenVM stark-backend v2.0.1](https://github.com/openvm-org/stark-backend/tree/362c7ad8c6b042b320471a137e3eadec7ec69a44). The example uses the row-major CPU prover with Metal enabled. See [integration and measurements](METAL.md) for the Cargo configuration, memory controls and limits.

This experimental build was tested on an M5 Pro with 24 GB and an M5 Ultra with 256 GB of unified memory. The sample is a backend proof with synthetic traces. It does not execute a RISC-V guest or produce an EVM receipt.

## Licenses

The backend retains the upstream [MIT](stark-backend/LICENSE-MIT) and [Apache 2.0](stark-backend/LICENSE-APACHE) license options. The example and test package specify [LGPL 3.0 only](worker/metal-tests/COPYING.LESSER), which incorporates [GPL 3.0](worker/metal-tests/COPYING).
