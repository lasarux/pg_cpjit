# pg_cpjit — A 127 KB, Zero-LLVM Postgres JIT + Page-Batch NEON Engine

**`pg_cpjit`** is a standalone **127 KB**, **zero-LLVM** PostgreSQL 16–18 extension (PostgreSQL License) combining a microsecond `jit_provider` with a page-at-a-time ARM64 NEON `CustomScan`.

Instead of embedding a ~100 MB LLVM toolchain that spends 10–100 ms compiling expressions, `pg_cpjit` uses three layers:

1. **Tier 1 — Copy-and-Patch `jit_provider` (`1–5 µs`)**: 83 pre-compiled `-O3` machine-code stencils (`11 KB`) stitched linearly into recycled 64 KB W^X slabs — handles general SQL expressions, joins, `CASE`, `ScalarArrayOp`, PL/pgSQL, and `ereport`/`siglongjmp` unwinding.
2. **Tier 2 — Register-Routed Dataflow Compiler (`9–13 µs`, ARM64)**: Lifts hot `QUAL` and `Agg` `ExprState` pipelines into a CSE register DAG with live-range register recycling, on-demand `HeapTupleHeader` loads, branchless `FCCMP`/unsigned-range predicates, and 3-phase transactional leaf `COUNT`/`SUM`/`AVG` (Youngs-Cramer) updates — using Tier 1 as a 1-instruction atomic fallback for NULLs, NaN, group init, and overflow.
3. **Tier 3 — Page-Batch `CustomScan` + ARM64 NEON SIMD (`CpBatchAgg`)**: Hooks `create_upper_paths_hook` (`UPPERREL_GROUP_AGG`) when the base relation's cheapest path is a sequential scan, scans whole 8 KB heap pages under one `BUFFER_LOCK_SHARE` using `PageIsAllVisible(page)` (with exact per-tuple `HeapTupleSatisfiesVisibility` on dirty pages), enforces `work_mem` on the group hash table, updates `pg_stat_user_tables`, and executes columnar-per-page ARM64 NEON filters + CSE vector DAGs.

---

## Verified Benchmarks (PostgreSQL 18.7, Apple Silicon ARM64)

Measured on an isolated local PostgreSQL 18.7 cluster (`shared_buffers = 512MB`, `work_mem = 64MB`, warmed buffers, synthetic 1M-row 13-column `NOT NULL` table, interleaved median of 7 runs per mode via `bench/bench_pg_cpjit.py`). Both **single-core** and **4-worker parallel PostgreSQL** baselines are reported explicitly:

### 1. Analytical Queries (1,000,000 rows, `jit_above_cost = 0`)

| Query | 1c Interp | 4w Parallel PG | Tier 2 JIT (1c) | **Tier 3 NEON (1c)** | **vs 1c Interp** | **vs 4w Parallel** |
|---|---:|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 50.56 ms | 18.15 ms | 18.08 ms | **4.75 ms** | **10.65×** | **3.82×** |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 199.59 ms | 55.69 ms | 130.81 ms | **20.41 ms** | **9.78×** | **2.73×** |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.78 ms | 29.89 ms | 38.76 ms | **13.40 ms** | **6.18×** | **2.23×** |
| **Wide Deform 13-Col Aggregate** | 117.39 ms | 33.76 ms | 51.90 ms | **9.64 ms** | **12.17×** | **3.50×** |

### 2. OLTP & Dynamic One-Shot SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Notes |
|---|---:|---:|---|
| **500 Dynamic Uncached Queries** | 10.0 µs/query | **9.0 µs/query** | **2.0 µs median / 3.0 µs p99** compile time (3 funcs/query) |
| **`pgbench -S`** (4 clients, 5 interleaved × 5s rounds) | 70,110 ± 2,376 TPS | **68,643 ± 3,517 TPS** | **-2.1%** (within 1σ run-to-run noise; planner hook fast-exits on non-agg queries) |

### 3. Footprint & Verification

```text
$ ls -lh pg_cpjit.dylib && otool -L pg_cpjit.dylib
-rwxr-xr-x  127K  pg_cpjit.dylib
	/usr/lib/libSystem.B.dylib
```

- **42/42** deterministic tests (`make test`): differential checks across Interp, Tier 1+2, and Tier 3; index non-hijack guard (`WHERE id = 42` uses `Index Only Scan`); `work_mem = 64kB` group hash cap; `pg_stat_user_tables` accounting; 2-session concurrent MVCC writer + mid-scan `VACUUM` invariant check; `GROUPING SETS` / `ROLLUP` / `FILTER` / `DISTINCT` / `NaN`; and 8 exact `ereport`/`siglongjmp` overflow & div-by-zero traps.
- **200/200** randomized differential fuzz queries (`make fuzz`): 20 random schemas (0%–100% NULLs, dropped columns, `NaN`, `-0.0`, dirty & `VACUUM`ed pages) × 10 random SQL queries verified byte-for-byte across all 3 tiers.

---

## One-Command Repro (Docker — Includes `llvmjit` Head-to-Head)

Stock Homebrew PostgreSQL 18.7 ships without LLVM (`USE_LLVM` undefined). To reproduce tests, fuzzing, and an automated **head-to-head `jit = off` vs `llvmjit` vs `pg_cpjit` crossover benchmark** on official `postgres:18`:

```bash
docker build -t pg_cpjit .
docker run --rm pg_cpjit
```

### Local Build & Install (macOS ARM64 / Linux ARM64 & x86-64)

```bash
make
make install   # copies pg_cpjit.dylib / pg_cpjit.so into $(pg_config --pkglibdir)
make test      # 42 live PG differential + MVCC + cost-model tests
make fuzz      # 200 randomized differential fuzz queries
make bench     # 1M-row 1-core / 4-worker parallel / OLTP + llvmjit crossover (if installed)
```

Enable in `postgresql.conf` (restart required for `shared_preload_libraries` and `jit_provider`):

```ini
shared_preload_libraries = 'pg_cpjit'
jit = on
jit_provider = 'pg_cpjit'
jit_above_cost = 0
jit_expressions = on
jit_tuple_deforming = on
```

Toggle Tier 3 per session with `SET pg_cpjit.batch_scan = on | off;`.

---

## Honest Limitations & Caveats

- **ARM64-only for Tier 2 & Tier 3 SIMD**: Tier 1 Copy-and-Patch works on Linux x86-64 and ARM64; Tier 2 (`src/dataflow.c`) is ARM64-only, and Tier 3 (`src/batch_scan.c`) uses explicit ARM64 NEON (`<arm_neon.h>`) with a scalar C loop on x86-64 (AVX2 is not yet implemented).
- **No `NUMERIC` fast path yet**: Official TPC-H uses `DECIMAL`/`NUMERIC` columns, whereas the benchmark table uses `float8` and `int4`/`date`. Queries on `NUMERIC` columns cleanly fall back to PostgreSQL's interpreter/Tier 1.
- **Fast path targets `!HEAP_HASNULL` fixed-width prefixes**: Nullable tables work correctly (and are fuzzed at 0%–100% NULL density), but individual rows with `HEAP_HASNULL` take the `heap_deform_tuple()` scalar path rather than NEON SIMD.
- **Tier 3 is single-worker (non-parallel)**: `CpBatchAgg` does not yet implement parallel DSM block-range scanning; on huge tables with many parallel workers, parallel PostgreSQL narrows the gap (reported explicitly in the `vs 4w Parallel` column above).
- **No index scans in Tier 3**: `CpBatchAgg` intentionally declines whenever an index scan beats a sequential scan (`cheapest_total_path->pathtype != T_SeqScan`) and uses `seq_page_cost * pages` so index plans are never hijacked.
- **`work_mem`-bounded group hash table**: High-cardinality `GROUP BY` queries whose estimated hash table exceeds `work_mem` decline to PostgreSQL's disk-spilling `HashAggregate`/`GroupAggregate` (with a hard runtime `work_mem` guard if stats are stale).
- **Local benchmark caveats**: Numbers above are from a single Apple Silicon machine on a synthetic 1M-row 13-column `NOT NULL` table, without a local macOS `llvmjit` comparison (Homebrew PG 18.7 omits LLVM; use the included `Dockerfile` for Linux `llvmjit` head-to-head numbers).

---

## Documentation & License

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Tier 1/2/3 internals, cost model, `work_mem` bounds, MVCC locking, and `ereport` unwinding.
- [`docs/STENCILS.md`](docs/STENCILS.md) — 83 Tier 1 stencils, inline-asm hole barrier, and extraction integrity checks.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Full 1-core, 4-worker parallel, and 5-round `pgbench` methodology and results.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Completed milestones and next steps.
- Licensed under the [PostgreSQL License](LICENSE).
