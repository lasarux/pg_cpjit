# Benchmarks & Methodology

All benchmarks are reproducible via `make bench` (`bench/bench_pg_cpjit.py`) on an isolated temporary PostgreSQL cluster with no interference from system databases.

---

## 1. Test Environment

- **PostgreSQL**: 18.7 (Homebrew, `aarch64-apple-darwin`, compiled with Apple Clang 21, `USE_LLVM` undefined)
- **Hardware**: Apple Silicon (ARM64, macOS)
- **Cluster Configuration**:
  - `shared_buffers = '512MB'`, `work_mem = '64MB'`
  - `max_parallel_workers_per_gather = 0` (single-core deterministic measurement)
  - `shared_preload_libraries = 'pg_cpjit'`, `jit_provider = 'pg_cpjit'`, `jit_expressions = on`, `jit_tuple_deforming = on`
- **Methodology**:
  - `bench_lineitem` (1,000,000 fixed-width `NOT NULL` rows, 13 columns) is `VACUUM ANALYZE`d and pre-scanned into `shared_buffers` before timing.
  - Analytical queries run **interleaved** (`jit=off, batch=off` → `jit=on, batch=off` → `jit=on, batch=on`) in a single warm session: 1 warmup triple + 7 measured triples; reported numbers are **medians** from `EXPLAIN (ANALYZE)`.

---

## 2. Full 3-Tier Results (1,000,000 rows, single-core, median of 7 interleaved runs)

| Query | PG 18.7 Interp | Tier 1 (Copy-and-Patch) | Tier 2 (FPGA Dataflow) | **Tier 3 (Page-Batch NEON)** | **Tier 3 Speedup** |
|---|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 50.83 ms | 36.56 ms (1.36×, 4 µs) | 18.69 ms (2.72×, 11 µs) | **4.73 ms** | **10.76×** |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 202.57 ms | 158.39 ms (1.26×, 5 µs) | 131.20 ms (1.54×, 12 µs) | **20.36 ms** | **9.95×** |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.19 ms | 67.06 ms (1.23×, 5 µs) | 37.79 ms (2.17×, 11 µs) | **13.59 ms** | **6.05×** |
| **Wide Deform 13-Col Aggregate** | 116.92 ms | 91.24 ms (1.27×, 4 µs) | 51.85 ms (2.25×, 10 µs) | **9.81 ms** | **11.92×** |

### OLTP & Dynamic Uncached SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Compile Latency |
|---|---:|---:|---|
| **500 Dynamic One-Shot Queries** | 10.0 µs/query | **9.0 µs/query** | **3.0 µs median / 3.0 µs p99** (3 funcs/query) |
| **`pgbench -S`** (4 clients, 8s, 500k accounts) | 72,992.5 TPS (0.055 ms) | **68,785.2 TPS (0.058 ms)** | **94.2% parity** — zero OLTP cliff |

---

## 3. Why Each Tier Delivers Its Jump

- **Tier 1 (`1.23×–1.36×`, `1–5 µs`)**: Eliminates PostgreSQL's computed-goto interpreter dispatch and function-call overhead on hot built-in OIDs.
- **Tier 2 (`1.54×–2.83×`, `9–13 µs`)**: Eliminates RAM mailbox traffic (`slot->tts_values[]`, `fcinfo->args[]`), deforms only needed columns lazily from `HeapTupleHeader`, fuses range predicates into `FCCMP`/unsigned-wrap checks, and updates `COUNT`/`SUM`/`AVG` in leaf registers — reaching the ceiling of PostgreSQL's per-tuple `jit_provider` hook (~18 ns/row).
- **Tier 3 (`6.05×–11.92×`, `4.73 ns/row` on Q6)**: Amortizes buffer locking and MVCC visibility (`PageIsAllVisible`) across whole 8 KB pages (~80–120 rows/page), runs 4-wide `int32x4_t` / 2-wide `float64x2_t` ARM64 NEON SIMD filters and CSE vector DAGs inside L1 cache, and replaces PostgreSQL's `TupleHashTable` with a compact L1-resident hash table (cutting TPC-H Q1 from `202.57 ms` to `20.36 ms`).
