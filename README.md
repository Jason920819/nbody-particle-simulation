# CUDA N-Body Particle Simulation

A standalone release of the CUDA solver I contributed to the [team N-body project](https://github.com/daniellee0731/N-Body-Particle-Simulation/pull/1). It applies softened gravitational forces and advances the state with semi-implicit Euler integration.

## Implementation

The original GPU implementation supports naïve direct force, shared-memory tiling, packed and SoA layouts, register blocking, warp shuffles, a fused step, and a Morton-sorted Barnes–Hut traversal. The standalone harness keeps the GPU implementation and its license notice, and supplies a small particle-state adapter and an independent double-precision force reference.

## Build and test

A C++17 compiler is enough for the CPU reference check:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

For GPU comparisons, use a CUDA Toolkit, a compatible NVIDIA GPU, and that GPU's architecture in `CMAKE_CUDA_ARCHITECTURES`. For example, use `80` for A100.

```sh
cmake -S . -B build-cuda -DNBODY_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cuda
ctest --test-dir build-cuda --output-on-failure
./build-cuda/nbody_simulate packed-tiled 100 > trajectory.csv
```

The CUDA harness compares every direct-force variant against the CPU reference on 257 synthetic particles to exercise a partial tile. It also checks that Barnes–Hut with a zero opening angle agrees with direct force within floating-point tolerance. The CPU check exercises the analytic two-body force and momentum balance. GPU performance depends on device and launch configuration.

## Provenance

The CUDA engine came from my GPU integration contribution. The separate GPU engine notice preserves attribution to the MIT-licensed upstream identified in that source. This standalone repository uses generated inputs and a small local harness.
