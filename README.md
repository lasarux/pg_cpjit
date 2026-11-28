# pg_cpjit — Three-Tier Microsecond JIT & Page-Batch NEON Engine for PostgreSQL

**`pg_cpjit`** is a standalone, **127 KB**, **zero-LLVM** PostgreSQL 16–18 extension (`jit_provider` + `CustomScan`) tested live on **PostgreSQL 18.7** (Apple Silicon ARM64, with Linux ELF ARM64 & x86-64 Copy-and-Patch support).

Instead of embedding a ~100 MB LLVM toolchain that spends **10–100 ms** compiling SQL expressions, `pg_cpjit` layers three zero-LLVM execution tiers:

1. **Tier 1 — Copy-and-Patch `jit_provider` (`1–5 µs`)**: 83 pre-compiled `-O3` machine-code stencils (`11 KB`) stitched linearly into recycled W^X slabs — accelerates general SQL expressions, joins, `CASE`, `ScalarArrayOp`, PL/pgSQL, and `ereport` unwinding with zero OLTP regression at `jit_above_cost = 0`.
2. **Tier 2 — FPGA-Inspired ARM64 Dataflow Compiler (`9–13 µs`)**: Lifts hot `QUAL` and `Agg` `ExprState` pipelines into a wire-routed register DAG with hash-consing CSE, live-range register recycling, on-demand raw `HeapTupleHeader` slicing, branchless `FCCMP`/unsigned-range predicates, and 3-phase transactional leaf `COUNT`/`SUM`/`AVG` (Youngs-Cramer) updates — using Tier 1 as a 1-instruction atomic fallback (**1.54×–2.83×** inside PG's `jit_provider` hook).
3. **Tier 3 — Page-Batch `CustomScan` + ARM64 NEON SIMD (`CpBatchAgg`)**: Breaks PostgreSQL's tuple-at-a-time Volcano ceiling without forking Postgres. Hooks `create_upper_paths_hook` (`UPPERREL_GROUP_AGG`), scans whole 8 KB heap pages under one `BUFFER_LOCK_SHARE` using `PageIsAllVisible(page)` (with exact per-tuple `HeapTupleSatisfiesVisibility` on dirty pages), and runs columnar-per-page ARM64 NEON SIMD filters + CSE vector DAGs + L1 hash aggregation (**6.05×–11.92×** on 1M-row analytics).

---

## Verified Benchmarks (PostgreSQL 18.7, macOS Apple Silicon ARM64)

Measured on an isolated local PostgreSQL 18.7 cluster (`shared_buffers = 512MB`, `max_parallel_workers_per_gather = 0`, single-core, warmed buffers, interleaved median of 7 runs per mode via `bench/bench_pg_cpjit.py`):

### 1. Analytical Queries (1,000,000 rows, single-core, `jit_above_cost = 0`)

| Query | PG 18.7 Interp | Tier 1 (Copy-and-Patch) | Tier 2 (FPGA Dataflow) | **Tier 3 (Page-Batch NEON)** | **Tier 3 Speedup** |
|---|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 50.83 ms | 36.56 ms (1.36×) | 18.69 ms (2.72×, 11 µs) | **4.73 ms** | **10.76×** |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 202.57 ms | 158.39 ms (1.26×) | 131.20 ms (1.54×, 12 µs) | **20.36 ms** | **9.95×** |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.19 ms | 67.06 ms (1.23×) | 37.79 ms (2.17×, 11 µs) | **13.59 ms** | **6.05×** |
| **Wide Deform 13-Col Aggregate** | 116.92 ms | 91.24 ms (1.27×) | 51.85 ms (2.25×, 10 µs) | **9.81 ms** | **11.92×** |

### 2. OLTP & Dynamic One-Shot SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Notes |
|---|---:|---:|---|
| **500 Dynamic Uncached Queries** | 10.0 µs/query | **9.0 µs/query** | **3.0 µs median / 3.0 µs p99** compile time (3 funcs/query) |
| **`pgbench -S`** (4 clients, 8s, 500k rows) | 72,993 TPS (0.055 ms) | **68,785 TPS (0.058 ms)** | **94.2% parity** even with JIT + planner hook on every lookup |

### 3. Binary Footprint & Dependencies

```text
$ ls -lh pg_cpjit.dylib
-rwxr-xr-x  127K  pg_cpjit.dylib

$ otool -L pg_cpjit.dylib
pg_cpjit.dylib:
	/usr/lib/libSystem.B.dylib
```

---

## Key Components & Documentation

| File | Role |
|---|---|
| `src/pg_cpjit.c` | `PG_MODULE_MAGIC`, `_PG_init` (Tier 3 hook/GUC), `_PG_jit_provider_init` (Tier 1+2 provider) |
| `src/stencils.c` | 83 pure-C Tier 1 stencils (`musttail` + inline-asm hole barriers) |
| `tools/extract_stencils.py` | Mach-O ARM64 & ELF ARM64/x86-64 stencil extractor with balanced `hw=0..3` integrity checks |
| `src/patcher.c` | Two-pass O(N) Tier 1 compiler, built-in OID matcher, `ereport` overflow helpers, Tier 2 handoff |
| `src/dataflow.c` | Tier 2 FPGA-inspired ARM64 Dataflow DAG compiler (CSE, reg recycling, raw tuple slicing, `FCCMP`, transactional leaf aggs) |
| `src/batch_scan.c` | Tier 3 Page-Batch `CustomScan` (`CpBatchAgg`) + columnar-per-page ARM64 NEON SIMD filter/agg engine |
| `src/deform.c` | Specialized fixed-width `NOT NULL` heap-tuple deformer with seamless resume into `slot_getsomeattrs_int()` |
| `src/jit_mem.c` | Dual-OS W^X slab manager (`MAP_JIT` / `mprotect`) with 4-slab backend recycle cache |
| `tests/run_pg_tests.py` | 34 live PostgreSQL 18.7 differential tests across all 3 tiers + MVCC dirty pages + `ereport` unwinding |
| `bench/bench_pg_cpjit.py` | Interleaved 1M-row TPC-H Q6/Q1, heavy expr, wide deform, dynamic OLTP, and `pgbench -S` suite |

### Documentation
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep dive into Tier 1 (Copy-and-Patch), Tier 2 (FPGA Dataflow), and Tier 3 (Page-Batch `CustomScan` + NEON SIMD).
- [`docs/STENCILS.md`](docs/STENCILS.md) — Stencil inventory (83 stencils), sentinel hole barrier, and extraction integrity checks.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Full 3-tier PostgreSQL 18.7 numbers and honest performance ceiling analysis.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Completed Tiers 1–3 and future directions (x86-64 AVX2, `NUMERIC`, `llvmjit` crossover).

---

## Build, Install & Usage

```bash
make
make install   # copies pg_cpjit.dylib / pg_cpjit.so into $(pg_config --pkglibdir)
```

Enable all three tiers in `postgresql.conf` (and restart PostgreSQL):

```ini
shared_preload_libraries = 'pg_cpjit'   # enables Tier 3 Page-Batch CustomScan + GUC
jit = on
jit_provider = 'pg_cpjit'               # enables Tier 1 Copy-and-Patch + Tier 2 Dataflow
jit_above_cost = 0
jit_expressions = on
jit_tuple_deforming = on
```

Toggle Tier 3 at runtime per session with `SET pg_cpjit.batch_scan = on | off;`.

```bash
make test    # spins up isolated temporary PG cluster, runs 34 live 3-tier differential tests
make bench   # runs 1M-row 3-tier TPC-H Q6/Q1, dynamic OLTP, and pgbench -S benchmarks
```
