# Key Findings & Cross-Module Analysis

All GPU experiments in this repository were executed on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`Compute Capability 8.9`, `20 SMs`, `6141 MiB GDDR6`, `192 GB/s` peak bandwidth, ~`9.0 TFLOP/s` FP32 boost, ridge point ≈ `46.9 FLOP/byte`) with deterministic CPU reference checks.

## 1. Global Memory Coalescing & Bank-Conflict-Free Tiling (Module 05)
- Strided writes in `transposeNaive` capped effective bandwidth at **`~70.6 GB/s`** regardless of matrix dimension (`N = 1024..8192`).
- Moving transposition into padded on-chip shared memory (`__shared__ float tile[32][33]`) eliminated both uncoalesced global writes and 32-way shared-memory bank conflicts:
  - **`N = 1024` (8 MB working set, L2-resident):** `70.7 → 335.1 GB/s` (**`4.74×`** speedup).
  - **`N = 4096` (128 MB working set, DRAM-bound):** `70.6 → 150.8 GB/s` (**`2.14×`** speedup, ~`78.5%` of peak GDDR6 bandwidth).
- Naive `matMulNaive` reached only **`675–764 GFLOPS`** (~8% of peak FP32), empirically confirming $O(N^3)$ memory-bandwidth saturation without shared-memory tiling.

## 2. Transfer-Compute Overlap & Roofline Classification (Module 06)
- Profiling 200 FP32 batches (`16384 × 1024`, `67 MB`/batch) revealed two dominant bottlenecks: pageable H2D copies (`118.97 ms` over 10 batches) and blocking per-batch `.cpu()` sync stalls (`345.6 ms` `Self CPU`).
- Applying `.pin_memory()`, dual CUDA streams (`copy_s`, `comp_s`), and double buffering cut CPU stall time **`28.4×`** (`345.6 ms → 12.2 ms`) and improved wall time across every compute intensity regime:
  - Copy-heavy (`--reps 1`): **`1.77×`** speedup (`4.028 s → 2.273 s`).
  - Balanced (`--reps 3`): **`1.41×`** speedup (`7.226 s → 5.123 s`).
  - Compute-heavy (`--reps 8`): **`1.09×`** speedup (`14.923 s → 13.692 s`).
- Roofline breakdown confirmed **`cuBLAS GEMM`** (`AI ≈ 249 FLOP/byte > 46.9`) is compute-bound (66.3% of kernel time), while `relu`/`mul_`/`add_` (`AI = 0.125 FLOP/byte`) are memory-bound (31.6% of kernel time)—identifying kernel fusion as the next optimization lever.

## 3. Caching GPU Memory Pools for Iterative AI Steps (Module 08)
- Reallocating device buffers every training step via raw driver alloc/free incurs severe WDDM/driver synchronization overhead (`200` driver allocations per 100 steps).
- A size-binned caching memory pool reduced driver allocations from **`200 → 2`** (`99%` cache hit rate), delivering **`2.66×`** speedup at `3.81 MB` tensors (`163.4 ms → 61.4 ms`) and **`5.26×`** speedup at `61.04 MB` tensors (`698.3 ms → 132.8 ms`), with CPU-verified accuracy (`max_abs_err = 1.19e-7`).
- Stream pipelining (`exp3_stream_pipelining.csv`) stayed flat (`1.00× → 0.94×` across 1–8 streams) on Windows WDDM due to command-queue serialization—demonstrating the importance of measuring rather than assuming stream scaling.

## 4. CPU Concurrency & Multi-Node Distribution (Modules 01–03, 07)
- Comparing Sequential CPU, OpenMP shared memory, 4-node Ubuntu MPI (`MPI_Scatter`/`MPI_Bcast`/`MPI_Gather`), and CUDA highlights how synchronization and communication overhead (false sharing in Module 03, TCP/VM scatter overhead in Module 01) bound scaling for smaller workloads while GPU throughput dominates at $N = 4000$.
