# Benchmarks & Methodology

All benchmarks are reproducible via `make bench` (`bench/bench_pg_cpjit.py`) locally, or via `docker build -t pg_cpjit . && docker run --rm pg_cpjit` (which runs on official `postgres:18` with `llvmjit` head-to-head crossover enabled).

---

## 1. Local Test Environment

- **PostgreSQL**: 18.7 (Homebrew, `aarch64-apple-darwin`, compiled with Apple Clang 21, `USE_LLVM` undefined)
- **Hardware**: Apple Silicon (ARM64, macOS)
- **Cluster Configuration**:
  - `shared_buffers = '512MB'`, `work_mem = '64MB'`
  - `shared_preload_libraries = 'pg_cpjit'`, `jit_provider = 'pg_cpjit'`, `jit_expressions = on`, `jit_tuple_deforming = on`
  - Parallel baseline explicitly enables 4 workers (`max_parallel_workers_per_gather = 4`, `parallel_setup_cost = 0`, `parallel_tuple_cost = 0`, `min_parallel_table_scan_size = 0`) so PostgreSQL always uses full 4-worker parallelism on the 1M-row table.
- **Methodology**:
  - Synthetic `bench_lineitem` (1,000,000 fixed-width `NOT NULL` rows, 13 columns, `float8`/`int4`/`date`) is `VACUUM ANALYZE`d and pre-scanned into `shared_buffers`.
  - Analytical queries run **interleaved** across all 4 modes in one warm session (1 warmup quadruple + 7 measured quadruples; medians from `EXPLAIN (ANALYZE)`).
  - `pgbench -S` runs **5 interleaved × 5s rounds** (`jit = off` vs `pg_cpjit` at `jit_above_cost = 0`) and reports **mean ± stddev**.

---

## 2. Analytical Results (1,000,000 rows, warmed, median of 7 interleaved runs)

| Query | 1c Interp | 4w Parallel PG | Tier 2 JIT (1c) | **Tier 3 NEON (1c)** | **vs 1c Interp** | **vs 4w Parallel** |
|---|---:|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 50.56 ms | 18.15 ms | 18.08 ms | **4.75 ms** | **10.65×** | **3.82×** |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 199.59 ms | 55.69 ms | 130.81 ms | **20.41 ms** | **9.78×** | **2.73×** |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.78 ms | 29.89 ms | 38.76 ms | **13.40 ms** | **6.18×** | **2.23×** |
| **Wide Deform 13-Col Aggregate** | 117.39 ms | 33.76 ms | 51.90 ms | **9.64 ms** | **12.17×** | **3.50×** |

### OLTP & Dynamic One-Shot SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Notes |
|---|---:|---:|---|
| **500 Dynamic Uncached Queries** | 10.0 µs/query | **9.0 µs/query** | **2.0 µs median / 3.0 µs p99** compile time (3 funcs/query) |
| **`pgbench -S`** (4 clients, 5 × 5s interleaved) | 70,110.3 ± 2,376.1 TPS | **68,642.8 ± 3,517.3 TPS** | **-2.1%** (within 1σ run-to-run noise) |

---

## 3. Reading the Numbers Honestly

- **Single-core vs. 4-worker parallel**: Against 1-core PostgreSQL, Tier 3 Page-Batch NEON reaches **6.18×–12.17×**. Against a 4-worker parallel PostgreSQL scan, single-core Tier 3 is still **2.23×–3.82×** faster because it amortizes page locking/visibility (`PageIsAllVisible`), uses 4-wide/2-wide NEON SIMD, and avoids `TupleHashTable` per-row overhead.
- **OLTP noise floor**: On `pgbench -S`, the `-2.1%` mean delta sits inside the `±3.4%–5.1%` round-to-round standard deviation. Non-aggregate OLTP queries exit `cpjit_upper_paths_hook` immediately (`!hasAggs && groupClause == NIL`) and skip Tier 2 when `steps_len <= 4`, keeping compilation at `2–3 µs`.
- **Head-to-head `llvmjit`**: Homebrew PostgreSQL 18.7 on macOS does not build `llvmjit`; run `docker build -t pg_cpjit . && docker run --rm pg_cpjit` to execute the built-in `run_llvm_crossover()` benchmark (`100 → 10K → 100K → 1M` rows) on Linux `postgres:18`.
