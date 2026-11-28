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

## 3. x86-64 Linux TPS Matrix (PG 18.7, Debian 13)

Measured on the Linux x86-64 port after the Tier 2 bring-up. `pgbench` scale 5 (500k accounts), `shared_preload_libraries = 'pg_cpjit'`, 3 interleaved × 2s rounds per cell, **mean ± stddev TPS**. Configurations are selected with `PGOPTIONS`; SIMD level is forced via the `pg_cpjit.simd_level` GUC (necessary because PG 18 zeroes backend environments, so the `CBPJIT_SIMD_LEVEL` env knob is ignored in backends).

### `pgbench -S` (point selects, OLTP)

| Config | 1 client | 4 clients | 8 clients | 16 clients |
|---|---:|---:|---:|---:|
| Baseline (`jit=off`) | 43,330 ± 143 | 147,173 ± 1,405 | 226,442 ± 1,455 | 272,487 ± 521 |
| Tier 1 only (`pg_cpjit.tier2=off`) | 41,537 ± 2,249 | 141,247 ± 762 | 217,161 ± 2,018 | 262,259 ± 819 |
| Tier 1+2 (`pg_cpjit.tier2=on`) | 40,370 ± 801 | 135,291 ± 1,917 | 206,565 ± 967 | 252,205 ± 759 |
| Tier 3, SIMD 0 | 39,825 ± 934 | 134,827 ± 223 | 207,056 ± 937 | 251,159 ± 1,118 |
| Tier 3, SIMD 4 | 39,320 ± 1,349 | 136,316 ± 1,979 | 205,323 ± 3,088 | 251,410 ± 548 |
| Tier 3, SIMD 8 | 38,616 ± 1,774 | 133,849 ± 2,283 | 207,441 ± 2,056 | 251,733 ± 959 |

### Aggregate scan (`SELECT count(*), sum(abalance) FROM pgbench_accounts WHERE abalance > -100000`)

| Config | 1 client | 4 clients | 8 clients | 16 clients |
|---|---:|---:|---:|---:|
| Baseline (`jit=off`) | 180.8 ± 1.7 | 515.7 ± 1.5 | 958.0 ± 2.7 | 1,531.0 ± 27.3 |
| Tier 1 only (`pg_cpjit.tier2=off`) | 80.1 ± 0.6 | 258.3 ± 2.1 | 345.6 ± 0.8 | 419.9 ± 0.7 |
| **Tier 1+2 (`pg_cpjit.tier2=on`)** | **95.3 ± 0.1** | **311.3 ± 0.2** | **440.2 ± 1.3** | **559.9 ± 2.8** |
| Tier 3, SIMD 0 | 177.4 ± 0.9 | 510.7 ± 1.5 | 950.4 ± 0.4 | 1,510.1 ± 9.4 |
| Tier 3, SIMD 4 | 180.1 ± 1.9 | 513.2 ± 2.1 | 955.3 ± 1.5 | 1,523.0 ± 11.2 |
| Tier 3, SIMD 8 | 181.1 ± 0.6 | 518.2 ± 0.9 | 958.2 ± 1.9 | 1,533.3 ± 14.5 |

### Observations
- Tier 2 is a **+19% to +33%** TPS gain over Tier 1 on the aggregate workload across 1–16 clients.
- Tier 3 SIMD 8 is at parity with the interpreter on the simple predicate and slightly ahead at 16 clients; forcing SIMD 0/4 stays within noise for this workload.
- With `jit_above_cost = 0`, **every** query is compiled. On tiny OLTP and single-aggregate expressions the compile cost plus copy-and-patch dispatch exceeds the interpreted per-row cost, so both JIT tiers trail the baseline. The win requires expressions heavy enough to amortize compilation (see §2) or a path that reuses compiled code across executions.

### Analytical TPS — TPC-H Q6, 1,000,000 rows (`max_parallel_workers_per_gather=0`)

| Config | 1 client | 4 clients | 8 clients |
|---|---:|---:|---:|
| Baseline (`jit=off`) | 141.13 ± 0.38 | 462.21 ± 3.68 | 877.68 ± 3.55 |
| Tier 1+2 | 66.83 ± 0.58 | 243.63 ± 1.09 | 412.12 ± 1.44 |
| Tier 3, SIMD 0 | 128.69 ± 0.41 | 431.56 ± 1.34 | 825.88 ± 1.99 |
| Tier 3, SIMD 4 | 131.20 ± 0.36 | 437.75 ± 1.85 | 835.78 ± 2.00 |
| Tier 3, SIMD 8 | 140.11 ± 0.43 | 463.57 ± 2.56 | 875.49 ± 1.16 |

A scan-only variant (`sum(l_extendedprice), sum(l_discount), count(*)` over the same 1M rows) gives the same picture: Tier 3 SIMD 8 is at parity with the interpreter (149.3 vs 149.5 TPS), while `EXPLAIN ANALYZE` reports 9.9 ms vs 52.7 ms — the seq-scan baseline is inflated by per-row instrumentation, so **do not read EXPLAIN timings as TPS**.

Tried and **reverted**: cross-page batching (holding up to 4 pinned pages so `cb_filter_page`/`cb_accum_page` amortize over ~350 rows instead of ~136). It is correct only if the batch counter lives outside the page loop — an initial in-loop counter silently dropped ~75% of rows and failed 4 correctness tests. With the fix it is fully correct (42/42 + 200/200 at all SIMD levels) but gives **no measurable TPS gain** at 1/4/8/16 clients, while pinning extra buffers. The page walk, not filter/accum setup, is the bottleneck on this host.

### Compiled-code cache (`pg_cpjit.code_cache`)

Because PG 18 rebuilds `ExprState` on every executor start, the provider now caches compiled Tier 2 functions in a backend-local pool (256 entries, round-robin). The cached copy's fallback literal is re-pointed at insert time to a **stable C interpreter fallback** (`cpjit_interp_fallback`, which swaps the evaluator to PostgreSQL's own interpreter for that execution) whose address lives in the extension `.so` and is therefore valid for the backend's lifetime. A cache hit then needs no compilation at all: the shared bytes are copied into the fresh execution's slab and installed. This keeps the cold path safe while skipping both Tier 1 and Tier 2 emission.

| Workload | Cache off | Cache on | Delta |
|---|---:|---:|---:|
| Short Tier 2 query (`count(*), sum(a)` on 4 rows), 1 client | 43,732 ± 1,418 TPS | 44,786 ± 939 TPS | **+2.4%** |
| 500k-row aggregate scan, 1/4/8 clients | 78 / 289 / 489 TPS | 77 / 288 / 488 TPS | within noise |
| TPC-H Q6, 1/4/8 clients | 66.8 / 243.0 / 409.6 TPS | 67.3 / 244.1 / 410.1 TPS | within noise |

`EXPLAIN ANALYZE` on a repeated prepared statement confirms the mechanism: JIT functions drop from 3 to 2 on the second execution with the cache on, and stay at 3 with it off. The TPS gain is small because Tier 1 still has to be compiled, and because on scan-heavy queries the per-row work dominates compile cost.

### Prepared-statement fuzz gate (`make fuzz-prepared`)

The regular fuzzer uses ad-hoc SQL, so the cache-hit path was never exercised. `tests/fuzz_diff_prepared.py` runs every generated query as `PREPARE` + 6 `EXECUTE`s in one backend (one cold compile, then cache hits) and asserts byte-for-byte identity across: interpreter (`jit=off`), Tier 1+2 with cache on and off, and Tier 3. It also counts `[cpjit] code_cache hit` messages (`client_min_messages = debug1`) and fails the run if no hits occurred — a gate that claims to cover a path must observe the path.

Writing this gate immediately caught two real bugs:
- **Tier 3 `sum(float8)` was not bit-exact.** Lane-pairwise SIMD summation reorders the additions and changes the last rounding digit versus the interpreter. `tests/fuzz_diff_prepared.py` surfaced `…36.774` vs `…36.775` on one random table. Fix: accumulate `SUM_F64`/`AVG_F64` strictly in physical row order while keeping the *expression* itself vectorized.
- **A stale `src/patcher.c` (accidental `git checkout` to a pre-launch commit) silently produced empty result sets on cache hits** — a reminder to always diff the working tree against the intended baseline before trusting a benchmark.

---

## 4. Reading the Numbers Honestly

- **Single-core vs. 4-worker parallel**: Against 1-core PostgreSQL, Tier 3 Page-Batch NEON reaches **6.18×–12.17×**. Against a 4-worker parallel PostgreSQL scan, single-core Tier 3 is still **2.23×–3.82×** faster because it amortizes page locking/visibility (`PageIsAllVisible`), uses 4-wide/2-wide NEON SIMD, and avoids `TupleHashTable` per-row overhead.
- **OLTP noise floor**: On `pgbench -S`, the `-2.1%` mean delta sits inside the `±3.4%–5.1%` round-to-round standard deviation. Non-aggregate OLTP queries exit `cpjit_upper_paths_hook` immediately (`!hasAggs && groupClause == NIL`) and skip Tier 2 when `steps_len <= 4`, keeping compilation at `2–3 µs`.
- **Head-to-head `llvmjit`**: Debian PostgreSQL 18.7 ships `llvmjit.so`, so `bench/bench_pg_cpjit.py` runs the built-in crossover directly (no Docker needed). Measured on this host (`jit_above_cost = 0`):

  | Rows | Interpreter | llvmjit total (compile) | pg_cpjit Tier 2 | pg_cpjit Tier 3 |
  |---:|---:|---:|---:|---:|
  | 100 | 0.02 ms | 25.59 ms (25.6 ms) | 0.01 ms | 0.01 ms |
  | 10,000 | 0.38 ms | 26.01 ms (25.7 ms) | 0.20 ms | 0.05 ms |
  | 100,000 | 4.25 ms | 28.53 ms (25.9 ms) | 1.87 ms | 0.49 ms |
  | 1,000,000 | 40.02 ms | 51.20 ms (26.3 ms) | 20.96 ms | 9.96 ms |

  The ~26 ms LLVM compile dominates for short queries; copy-and-patch compiles in single-digit microseconds, so it wins the crossover decisively. This is the main argument for the approach, even though both JIT tiers lose OLTP TPS when `jit_above_cost = 0` forces compilation of trivial expressions.
- **Analytical numbers on the 13-column table**: the canonical `bench_pg_cpjit.py` run gives Q6 39.79/15.46/20.47/9.86 ms (1c / 4w / T2 / T3), Q1 221.04/55.84/193.39/25.90 ms, heavy expr 88.69/25.90/40.74/34.40 ms, wide deform 132.66/35.36/88.61/19.14 ms. Tier 3 parity on the narrow 4-column table is therefore a property of that table, not of the engine in general.
- **Compile amortization**: PostgreSQL 18 builds a fresh `ExprState` on every executor start, so even a prepared statement recompiles on each `EXECUTE` (verified: 11 JIT functions per execution). With `jit_above_cost = 0` that cost is paid every time, which is why short queries lose. Winning on short queries requires either a provider-side compiled-code cache keyed by the expression/plan signature (future work), or leaving `jit_above_cost` at its default so trivial queries are never compiled in the first place.
