# Roadmap

## Completed

- **Tier 1 — Copy-and-Patch `jit_provider`** (`3bcbecc`):
  - 83 pre-compiled `-O3` machine-code stencils (`11 KB`, `1,362` verified patches), dual-OS W^X slab recycle cache, specialized fixed-width tuple deformer, exact `ereport`/`siglongjmp` unwinding.
  - **1.23×–1.36×** on 1M-row TPC-H Q1/Q6 at **1–5 µs** compile time; zero OLTP regression at `jit_above_cost = 0`.
- **Tier 2 — FPGA-Inspired ARM64 Dataflow Compiler** (`7beaa9c`):
  - Wire-routed DAG + hash-consing CSE + live-range register recycling, PC-relative literal pools, on-demand raw `HeapTupleHeader` slicing, branchless `FCCMP`/unsigned-range predicate fusion, and 3-phase transactional leaf `COUNT`/`SUM`/`AVG` (Youngs-Cramer) aggregate updates with 1-instruction atomic fallback to Tier 1.
  - **1.54×–2.83×** on 1M-row TPC-H Q1/Q6/Heavy/Wide at **9–13 µs** compile time.
- **Tier 3 — Page-Batch `CustomScan` + ARM64 NEON SIMD (`CpBatchAgg`)**:
  - Hooks `create_upper_paths_hook` (`UPPERREL_GROUP_AGG`), scans 8 KB heap pages under one `BUFFER_LOCK_SHARE` using `PageIsAllVisible(page)` (with exact `HeapTupleSatisfiesVisibility` on dirty pages), and runs columnar-per-page ARM64 NEON SIMD filters (with per-predicate `dep_mask` + cheap-predicate ordering), CSE vector DAGs, horizontal NEON reductions, and L1-resident hash aggregation — toggleable via `pg_cpjit.batch_scan`.
  - **6.05×–11.92×** on 1M-row analytics (**4.73 ms** TPC-H Q6, **20.36 ms** TPC-H Q1, **9.81 ms** Wide 13-col Agg, **13.59 ms** Heavy Expr), **34/34** live differential + MVCC tests passing, **127 KB** zero-LLVM binary.

## Future

- **x86-64 Tier 2 Dataflow + Tier 3 AVX2 SIMD Backend** + Linux PG 16/17/18 CI matrix + head-to-head crossover benchmarks against PostgreSQL's `llvmjit`.
- **Parallel Worker Support for `CpBatchAgg`** (`EstimateDSMCustomScan` / parallel block-range scanning) to scale linearly across all CPU cores (10M+ rows in single-digit milliseconds).
- **Nullable Bitmap Fast Paths & Scaled `int64` `NUMERIC` Arithmetic** (official TPC-H `DECIMAL` schema support).
- **PG `ResourceOwner` Integration & PGXS Extension Packaging (`pg_cpjit.control`)**.
