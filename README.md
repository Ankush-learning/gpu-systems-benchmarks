# GPU & Parallel Systems Benchmarks

A curated collection of parallel computing, CUDA C++, and PyTorch GPU performance engineering experiments—benchmarked on multi-core CPUs, distributed 4-node Linux MPI clusters, and **NVIDIA GeForce RTX 4050 (`sm_89`)** hardware with CPU-verified outputs.

![Empirical GPU Speedups Across Modules](assets/benchmark-summary.svg)

---

## Key Findings

| Optimization / Experiment | Module | Baseline | Optimized | Measured Gain | Root Cause |
|---|---|---:|---:|---:|---|
| **Caching GPU Memory Pool (61 MB, 100 steps)** | [`08-gpu-memory-pools-ai-workloads`](./08-gpu-memory-pools-ai-workloads) | `698.3 ms` (`200` allocs) | `132.8 ms` (`2` allocs) | **5.26× faster** | Eliminated per-step driver alloc/free overhead (`99%` pool hit rate) |
| **Shared-Memory Coalesced Transpose (`N=1024`, L2)** | [`05-cuda-memory-optimization`](./05-cuda-memory-optimization) | `70.7 GB/s` (`0.119 ms`) | `335.1 GB/s` (`0.025 ms`) | **4.74× faster** | Coalesced global writes + padded `tile[32][33]` + L2 cache residency |
| **Shared-Memory Coalesced Transpose (`N=4096`, DRAM)** | [`05-cuda-memory-optimization`](./05-cuda-memory-optimization) | `70.6 GB/s` (`1.902 ms`) | `150.8 GB/s` (`0.890 ms`) | **2.14× faster** | Reached ~`78.5%` of RTX 4050 peak GDDR6 bandwidth (`192 GB/s`) |
| **Pinned Memory + 2 CUDA Streams (`--reps 1`)** | [`06-pytorch-gpu-profiling-streams`](./06-pytorch-gpu-profiling-streams) | `4.028 s` | `2.273 s` | **1.77× faster** | Overlapped DMA H2D transfers with GPU compute via double buffering |
| **Pinned Memory + 2 CUDA Streams (`--reps 3`)** | [`06-pytorch-gpu-profiling-streams`](./06-pytorch-gpu-profiling-streams) | `7.226 s` (`345.6 ms` CPU stall) | `5.123 s` (`12.2 ms` CPU stall) | **1.41× faster** | Non-blocking D2H cut CPU sync stalls **28.4×** (bit-identical checksum) |
| **Stream Pipelining under Windows WDDM** | [`08-gpu-memory-pools-ai-workloads`](./08-gpu-memory-pools-ai-workloads) | `47.11 ms` (1 stream) | `49.98 ms` (8 streams) | **0.94× (flat)** | WDDM command-queue batching serializes fine-grained stream launches |

Read the complete cross-module engineering analysis in [`docs/KEY_FINDINGS.md`](docs/KEY_FINDINGS.md).

---

## Testbed Hardware & Toolchain

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89` Ada Lovelace, 20 SMs, 6141 MiB GDDR6) |
| **Peak Throughput / Bandwidth** | ~`9.0 TFLOP/s` FP32 (70W) · `192 GB/s` GDDR6 · Ridge Point ≈ `46.9 FLOP/byte` |
| **Compilers & Runtime** | `nvcc 12.4` (`-O2 -arch=sm_89`), CUDA Driver `13.1`, PyTorch `2.6.0+cu124`, Open MPI, GCC OpenMP |
| **Verification** | Every CUDA & PyTorch optimization validated against CPU references (`max_abs_error <= 1.2e-7`) |

---

## Modules

| # | Directory | Focus | Key Highlights |
|---|---|---|---|
| 01 | [`01-matmul-openmp-mpi-cuda`](./01-matmul-openmp-mpi-cuda) | Multi-Paradigm Matrix Multiplication | Compares Sequential, OpenMP, distributed MPI (4 Ubuntu VMs), and CUDA GPU execution. |
| 02 | [`02-pthreads-openmp-sync`](./02-pthreads-openmp-sync) | Multithreading & Synchronization | POSIX Threads (Pthreads) and OpenMP work distribution, race conditions, barriers, and reductions. |
| 03 | [`03-cache-coherence`](./03-cache-coherence) | Multiprocessor Cache Coherence | Analysis of private caches, false sharing, and memory consistency impact on multi-core throughput. |
| 04 | [`04-cuda-neural-network`](./04-cuda-neural-network) | Custom CUDA C++ Neural Network | Two-layer feed-forward network built from scratch with custom CUDA kernels (matmul + bias, ReLU, sigmoid) validated against CPU. |
| 05 | [`05-cuda-memory-optimization`](./05-cuda-memory-optimization) | CUDA Memory Coalescing | Uncoalesced vs. shared-memory coalesced matrix transpose (**2.14× DRAM / 4.74× L2 speedup**) with bandwidth/GFLOPS analysis. |
| 06 | [`06-pytorch-gpu-profiling-streams`](./06-pytorch-gpu-profiling-streams) | PyTorch GPU Profiling & Streams | Overlapping H2D transfers with compute via pinned memory, dual CUDA streams, and double buffering (**1.41×–1.77× speedup**) with roofline analysis. |
| 07 | [`07-openmp-vector-scaling`](./07-openmp-vector-scaling) | OpenMP Thread Scaling | Vector multiplication scaling behavior across varying input sizes and thread counts. |
| 08 | [`08-gpu-memory-pools-ai-workloads`](./08-gpu-memory-pools-ai-workloads) | GPU-Aware Memory Management | Benchmarking pinned vs. unified memory, caching memory pools (**2.66×–5.26×** across 1M–16M elements), CUDA streams, and L2/VRAM scaling. |

## Regenerating the Summary Chart

```bash
python scripts/build_summary_chart.py
```

## Core Technologies
`CUDA C++` · `C / C++` · `Python` · `PyTorch` · `OpenMP` · `MPI` · `Pthreads`
