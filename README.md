# OpenVM Metal

Generate and verify an OpenVM STARK proof on an Apple silicon Mac. The Rust prover runs selected operations on the GPU through Metal. The examples create their own test data and keys locally. You do not need CUDA, a private guest, a proving service or a Halo2 setup.

## Quick start

Use a native `arm64` terminal on macOS. You need Xcode Command Line Tools and [rustup](https://rustup.rs/). If `xcode-select -p` fails, run `xcode-select --install` and finish the installer first.

```sh
git clone https://github.com/hmzakhalid/openvm-metal.git
cd openvm-metal/worker/metal-tests
rustup toolchain install 1.91.1 --profile minimal
OPENVM_METAL=1 cargo +1.91.1 test --release --locked --test metal_prove checked_gpu_proof_verifies -- --exact
```

The first build downloads Rust dependencies. During the test, the runtime compiles the Metal shaders. Confirm that **one test passed**. The test generates a proof, compares the accelerated values with CPU calculations and verifies the proof. It fails if the NTT, Merkle and WHIR kernels did not run.

## More tests

Run the suite from `worker/metal-tests`. It covers CPU comparisons, forced fallback and a negative control that checks whether a corrupt result is detected.

```sh
OPENVM_METAL=1 cargo +1.91.1 test --release --locked --tests -- --test-threads=1
```

The suite leaves large benchmarks disabled by default. On a Mac Studio with an Ultra chip, start with the same commands. Record the chip, GPU core count, memory, macOS version and commit from `git rev-parse --short HEAD`. Do not include serial numbers or private proof data.

## Use the backend in a project

The [backend](stark-backend) is based on [OpenVM stark-backend v2.0.1](https://github.com/openvm-org/stark-backend/tree/362c7ad8c6b042b320471a137e3eadec7ec69a44). The example uses the row-major CPU prover with Metal enabled. See [integration and measurements](METAL.md) for the Cargo configuration, memory controls and limits.

This experimental build was tested on an M5 Pro with 24 GB of unified memory. Mac Studio Ultra measurements are welcome. The sample is a backend proof with synthetic traces. It does not execute a RISC-V guest or produce an EVM receipt.

## Licenses

The backend retains the upstream [MIT](stark-backend/LICENSE-MIT) and [Apache 2.0](stark-backend/LICENSE-APACHE) license options. The example and test package specify [LGPL 3.0 only](worker/metal-tests/COPYING.LESSER), which incorporates [GPL 3.0](worker/metal-tests/COPYING).
