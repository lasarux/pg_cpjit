# Roadmap

## Completed

- **Tier 1 — Copy-and-Patch `jit_provider`** (`3bcbecc`):
  - 83 pre-compiled `-O3` machine-code stencils (`11 KB`, `1,362` verified patches), dual-OS W^X slab recycle cache, specialized fixed-width tuple deformer, exact `ereport`/`siglongjmp` unwinding.
  - **1.23×–1.36×** on 1M-row TPC-H Q1/Q6 at **1–5 µs** compile time; zero OLTP regression at `jit_above_cost = 0`.
- **Tier 2 — FPGA-Inspired ARM64 Dataflow Compiler** (`7beaa9c`):
  - Wire-routed DAG + hash-consing CSE + live-range register recycling, PC-relative literal pools, on-demand raw `HeapTupleHeader` slicing, branchless `FCCMP`/unsigned-range predicate fusion, and 3-phase transactional leaf `COUNT`/`SUM`/`AVG` (Youngs-Cramer) aggregate updates with 1-instruction atomic fallback to Tier 1.
  - **1.53×–2.85×** on 1M-row TPC-H Q1/Q6/Heavy/Wide at **9–13 µs** compile time; **99.4% `pgbench -S` parity**.

## In Progress — Tier 3: Page-Batch `CustomScan` + ARM64 NEON SIMD

PostgreSQL's `jit_provider` ABI still executes inside the tuple-at-a-time Volcano executor (`heap_getnextslot` + `ExecScan` + `HashAgg` per row), imposing a ~2–3× ceiling (~18 ns/row on TPC-H Q6).

**Tier 3** breaks past that ceiling **without forking PostgreSQL**, using PostgreSQL's extensible `create_upper_paths_hook` + `CustomScan` API:
- **Page-at-a-time Heap Scanning**: Pins one 8 KB buffer at a time (`ReadBuffer` + `LockBuffer(SHARE)`), uses `PageIsAllVisible(page)` on clean MVCC pages (and `HeapTupleSatisfiesVisibility()` per tuple on dirty pages) to scan ~80–120 tuples in a single tight L1-resident batch.
- **Compiled ARM64 NEON / Vectorized Filter + Aggregate Kernels**: Evaluates filter predicates and aggregates (`COUNT`, `SUM(int4/float8)`, `AVG(float8)`, `GROUP BY` small integer keys) directly over raw page tuples in one fused pass — emitting only the final summary rows back to PostgreSQL.
- **Clean A/B GUC**: `pg_cpjit.batch_scan = on/off` (loaded via `shared_preload_libraries = 'pg_cpjit'` or `LOAD 'pg_cpjit'`).
- **Target**: **5×–15×** over PostgreSQL 18.7 interpreter on 1M-row analytics while maintaining 100% MVCC visibility, exact `ereport` overflow semantics, and zero LLVM dependency.

## Future

- **x86-64 Tier 2 & Tier 3 Backend (AVX2)** + Linux PG 16/17/18 CI matrix + head-to-head crossover benchmarks against real `llvmjit`.
- **Nullable Bitmap & `NUMERIC` Fast Paths**: Inline `t_bits[]` null checks and exact scaled `int64` `NUMERIC` arithmetic.
- **PG `ResourceOwner` Integration & PGXS Packaging**.
