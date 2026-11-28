# Benchmarks & Methodology

All benchmarks are reproducible via `make bench` (`bench/bench_pg_cpjit.py`) on an isolated temporary PostgreSQL cluster with no interference from system databases.

---

## 1. Test Environment

- **PostgreSQL**: 18.7 (Homebrew, `aarch64-apple-darwin`, compiled with Apple Clang 21, `USE_LLVM` undefined)
- **Hardware**: Apple Silicon (ARM64, macOS)
- **Cluster Configuration**:
  - `shared_buffers = '512MB'`, `work_mem = '64MB'`
  - `max_parallel_workers_per_gather = 0` (single-core deterministic measurement)
  - `jit_provider = 'pg_cpjit'`, `jit_expressions = on`, `jit_tuple_deforming = on`
- **Methodology**:
  - `bench_lineitem` (1,000,000 fixed-width `NOT NULL` rows, 13 columns) is `VACUUM ANALYZE`d and pre-scanned into `shared_buffers` before timing.
  - Analytical queries run **interleaved** (`jit = off`, `jit = on; jit_above_cost = 0`) in a single warm session: 1 warmup pair + 7 measured pairs; reported times are **medians** from `EXPLAIN (ANALYZE)`.

---

## 2. Tier 1 Results (1-to-1 Copy-and-Patch, Commit `3bcbecc`)

### Analytical Queries (1,000,000 rows, single-core, median of 7 interleaved runs)

| Query | PG 18.7 Interp (ms) | `pg_cpjit` (ms) | Speedup | JIT Compile Time | Compiled Funcs |
|---|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 49.86 | **36.56** | **1.36×** | **4.0 µs** | 3 |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 199.98 | **158.39** | **1.26×** | **5.0 µs** | 3 |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.42 | **67.06** | **1.23×** | **5.0 µs** | 3 |
| **Wide Deform 13-Col Aggregate** | 115.99 | **91.24** | **1.27×** | **4.0 µs** | 3 |

### OLTP & Dynamic Uncached SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Compile Latency |
|---|---:|---:|---|
| **500 Dynamic One-Shot Queries** | 10.0 µs/query | **8.0 µs/query** | **1.0 µs median / 2.0 µs p99** (3 funcs/query) |
| **`pgbench -S`** (4 clients, 8s, 500k accounts) | 69,045.9 TPS (0.058 ms) | **73,906.6 TPS (0.054 ms)** | Zero OLTP regression (~parity; +7% within run variance) |

---

## 3. Reading the Numbers Honestly

- **Why analytical speedup is 1.23×–1.36× in Tier 1**: PostgreSQL's `SeqScan` (`heap_getnextslot`, MVCC visibility, buffer access) remains in C, and Tier 1 stencils still pass intermediate values through `slot->tts_values[]`, `fcinfo->args[]`, and `state->resvalue`.
- **Why OLTP doesn't regress at `jit_above_cost = 0`**: With the 4-slab backend W^X recycle cache, compiling 3 short OLTP functions takes **1–2 µs** (~10,000× faster than LLVM's 15–80 ms), eliminating the latency cliff that forces production Postgres deployments to disable JIT for OLTP.
- **Tier 2 target**: Replacing memory-mailbox Copy-and-Patch on hot scalar DAGs with register-routed dataflow compilation + on-demand tuple slicing + branchless `CCMP` predicates + `FMADD` aggregate fusion targets **1.5×–2.2×** on Q6/Q1 while preserving ~5–20 µs compile latency.
