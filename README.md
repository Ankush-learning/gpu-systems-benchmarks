# GPU & Parallel Systems Benchmarks

A curated collection of parallel computing, CUDA C++, and PyTorch GPU performance engineering experiments—benchmarked on multi-core CPUs, distributed Linux clusters, and NVIDIA RTX 4050 hardware.

## Modules

| # | Directory | Focus | Key Highlights |
|---|---|---|---|
| 01 | [`01-matmul-openmp-mpi-cuda`](./01-matmul-openmp-mpi-cuda) | Multi-Paradigm Matrix Multiplication | Compares Sequential, OpenMP, distributed MPI (4 Ubuntu VMs), and CUDA GPU execution. |
| 02 | [`02-pthreads-openmp-sync`](./02-pthreads-openmp-sync) | Multithreading & Synchronization | POSIX Threads (Pthreads) and OpenMP work distribution, race conditions, barriers, and reductions. |
| 03 | [`03-cache-coherence`](./03-cache-coherence) | Multiprocessor Cache Coherence | Analysis of private caches, false sharing, and memory consistency impact on multi-core throughput. |
| 04 | [`04-cuda-neural-network`](./04-cuda-neural-network) | Custom CUDA C++ Neural Network | Two-layer feed-forward network built from scratch with custom CUDA kernels (matmul + bias, ReLU, sigmoid) validated against CPU. |
| 05 | [`05-cuda-memory-optimization`](./05-cuda-memory-optimization) | CUDA Memory Coalescing | Uncoalesced vs. shared-memory coalesced matrix transpose (**2.14× speedup** on RTX 4050) with bandwidth/GFLOPS analysis. |
| 06 | [`06-pytorch-gpu-profiling-streams`](./06-pytorch-gpu-profiling-streams) | PyTorch GPU Profiling & Streams | Overlapping H2D transfers with compute via pinned memory, dual CUDA streams, and double buffering (**1.77× speedup**) with roofline analysis. |
| 07 | [`07-openmp-vector-scaling`](./07-openmp-vector-scaling) | OpenMP Thread Scaling | Vector multiplication scaling behavior across varying input sizes and thread counts. |
| 08 | [`08-gpu-memory-pools-ai-workloads`](./08-gpu-memory-pools-ai-workloads) | GPU-Aware Memory Management | Benchmarking pinned vs. unified memory, caching memory pools (**21× speedup**), CUDA streams, and L2/VRAM scaling for AI workloads. |

## Core Technologies
`CUDA C++` · `C / C++` · `Python` · `PyTorch` · `OpenMP` · `MPI` · `Pthreads`
