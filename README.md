# pg_cpjit — Microsecond Copy-and-Patch JIT Provider for PostgreSQL

**`pg_cpjit`** is a standalone, **75 KB**, **zero-LLVM** pluggable `jit_provider` for PostgreSQL 16–18 (tested live on **PostgreSQL 18.7** on Apple Silicon ARM64, with Linux ELF ARM64 & x86-64 extractor/patcher support).

Instead of embedding a ~100 MB LLVM toolchain that spends **10–100 ms** compiling SQL expressions, `pg_cpjit` compiles PostgreSQL's `ExprState` bytecode (`ExprEvalStep[]`) into native machine code in **1–5 microseconds** using **Copy-and-Patch** — pre-compiled `-O3` machine-code stencils concatenated linearly and patched in two O(N) passes with zero IR construction, zero register allocation at query time, and zero external runtime dependencies.

> **Why this matters**: Stock Homebrew PostgreSQL 18.7 doesn't even ship with LLVM (`USE_LLVM` is undefined), yet exports the pluggable `jit_provider` hook. `pg_cpjit` brings JIT compilation to builds without LLVM and lowers the safe `jit_above_cost` threshold all the way down to `0` — eliminating LLVM's catastrophic OLTP latency spikes on dynamic/one-shot SQL.

---

## Verified Benchmarks (PostgreSQL 18.7, macOS Apple Silicon ARM64)

Measured on an isolated local PostgreSQL 18.7 cluster (`shared_buffers = 512MB`, `max_parallel_workers_per_gather = 0`, single-core, warmed buffers, interleaved median of 7 runs per query via `bench/bench_pg_cpjit.py`):

### 1. Analytical Queries (1,000,000 rows, `jit_above_cost = 0`)

| Query | PG 18.7 Interp (ms) | `pg_cpjit` (ms) | Speedup | JIT Compile Time | Functions |
|---|---:|---:|---:|---:|---:|
| **TPC-H Q6** (filter + `float8` mul + `SUM`) | 49.86 | **36.56** | **1.36×** | **4.0 µs** | 3 |
| **TPC-H Q1** (filter + 7 aggs + `GROUP BY`) | 199.98 | **158.39** | **1.26×** | **5.0 µs** | 3 |
| **Heavy Expr Filter + Int4/Float8 Arith** | 82.42 | **67.06** | **1.23×** | **5.0 µs** | 3 |
| **Wide Deform 13-Col Aggregate** | 115.99 | **91.24** | **1.27×** | **4.0 µs** | 3 |

### 2. OLTP & Dynamic One-Shot SQL (`jit_above_cost = 0`)

| Workload | `jit = off` | `pg_cpjit` (`jit_above_cost = 0`) | Notes |
|---|---:|---:|---|
| **500 Dynamic Uncached Queries** (varying literals) | 10.0 µs/query | **8.0 µs/query** | **1.0 µs median / 2.0 µs p99** compile time (3 funcs/query) |
| **`pgbench -S`** (4 clients, 8s, 500k rows) | 69,046 TPS (0.058 ms) | **73,907 TPS (0.054 ms)** | Zero OLTP regression (~parity; LLVM collapses TPS at `jit_above_cost=0`) |

### 3. Binary Footprint & Dependencies

```text
$ ls -lh pg_cpjit.dylib
-rwxr-xr-x  75K  pg_cpjit.dylib

$ otool -L pg_cpjit.dylib
pg_cpjit.dylib:
	/usr/lib/libSystem.B.dylib
```

---

## Architecture

```
Build time (offline, once):
  src/stencils.c  ──(clang -O3 -c)──▶  build/stencils.o
                                              │
                     tools/extract_stencils.py (with hole integrity checks)
                                              ▼
                                      build/stencils_gen.h  (83 stencils, 11 KB)

Query time (per ExprState, ~1–5 µs):
  ExprState (steps[0..N-1])
        │
        ├── Pass 1 (src/patcher.c): Map ExprEvalOp + hot built-in OIDs -> Stencil ID + holes
        │                           Build CpDeformPlan for leading fixed-width NOT NULL columns
        │
        └── Pass 2 (src/patcher.c + src/jit_mem.c):
              Pop recycled 64 KB W^X slab (zero per-query mmap/munmap syscalls)
              memcpy stencils linearly (trailing `b __cp_next` stripped -> fall-through!)
              Patch 64-bit holes (MOVZ/MOVK on ARM64, imm64 on x86-64) & jumps (B26 / rel32)
              Flip W^X + flush I-cache -> install as state->evalfunc
```

### Key Components

| File | Role |
|---|---|
| `src/pg_cpjit.c` | `PG_MODULE_MAGIC`, `_PG_jit_provider_init`, `CpJitContext` lifecycle, `JitInstrumentation` |
| `src/stencils.c` | 83 pure-C stencils (`musttail`, opaque `asm` hole barriers preventing constant-folding) |
| `tools/extract_stencils.py` | Mach-O ARM64 & ELF ARM64/x86-64 extractor, strips fall-through tail jumps, asserts balanced `hw=0..3` holes |
| `src/patcher.c` | Two-pass O(N) compiler, hot built-in OID matcher (`int4`/`int8`/`float8`/`date`/`timestamp`, `COUNT`/`SUM`), exact `ereport` overflow helpers, clean fallback to `ExecInterpExpr` |
| `src/deform.c` | Specialized fixed-width `NOT NULL` heap-tuple deformer with seamless resume into `slot_getsomeattrs_int()` |
| `src/jit_mem.c` | Dual-OS W^X slab manager (`MAP_JIT` + `pthread_jit_write_protect_np` on macOS; `mprotect` on Linux) with 4-slab backend recycle cache |
| `tests/run_pg_tests.py` | 29 live PostgreSQL 18.7 differential tests (`jit=off` vs `pg_cpjit`) + `ereport` unwinding + `EXPLAIN (ANALYZE)` |
| `bench/bench_pg_cpjit.py` | Interleaved TPC-H Q1/Q6, wide deform, dynamic OLTP, and `pgbench -S` benchmarks |

### Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep dive into the PostgreSQL `jit_provider` ABI, two-pass patching, W^X slab recycling, `ereport` unwinding, and Tier 2 dataflow design.
- [`docs/STENCILS.md`](docs/STENCILS.md) — Stencil inventory (83 stencils), sentinel hole barrier, extraction integrity checks, and guide to adding new stencils.
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Benchmark setup, full PostgreSQL 18.7 numbers, and honest ceiling analysis.

---

## Build, Install & Usage

### Prerequisites
- PostgreSQL 16, 17, or 18 development headers (`pg_config --includedir-server`)
- `clang` and Python 3 (build-time only; zero runtime dependencies)

### Build & Install

```bash
make
make install   # copies pg_cpjit.dylib / pg_cpjit.so into $(pg_config --pkglibdir)
```

### Enable in PostgreSQL

Add to `postgresql.conf` (and restart PostgreSQL, since `jit_provider` is a postmaster setting):

```ini
jit = on
jit_provider = 'pg_cpjit'
jit_above_cost = 0
jit_expressions = on
jit_tuple_deforming = on
```

Verify with `EXPLAIN (ANALYZE)`:

```sql
EXPLAIN (ANALYZE)
SELECT count(*), sum(a), sum(d * e)
FROM my_table
WHERE dt >= DATE '1994-03-01' AND a > 0;
```

```text
JIT:
  Functions: 3
  Options: Inlining false, Optimization false, Expressions true, Deforming true
  Timing: Generation 0.001 ms (Deform 0.000 ms), Inlining 0.000 ms, Optimization 0.000 ms, Emission 0.003 ms, Total 0.004 ms
```

### Run Tests & Benchmarks

```bash
make test    # spins up isolated temporary PG cluster, runs 29 differential + error tests
make bench   # runs 1M-row TPC-H Q6/Q1, dynamic OLTP, and pgbench -S benchmarks
```

---

## Honest Limitations

- **Expression & deform ceiling**: Like PostgreSQL's own LLVM provider, `pg_cpjit` compiles `ExprState` pipelines and tuple deforming — it does not replace PostgreSQL's Volcano/tuple-at-a-time executor (`SeqScan`, `HashJoin`, `Agg` loops remain in C). Expect **1.2×–1.4×** speedups on expression/deform-heavy scans (or higher on very wide/deep expressions), not 10× columnar/vectorized speedups.
- **No cross-step register allocation or LLVM-style `O3` inlining**: Copy-and-Patch trades LLVM's 10–100 ms cross-step register allocation for 1–5 µs compile latency. For multi-second OLAP queries where LLVM's `-O3` shines, LLVM can generate slightly tighter loop bodies; for everything under ~50 ms (and any dynamic/OLTP/serverless workload), `pg_cpjit` wins cleanly.
- **Partial opcode coverage**: Covers the common expression, filter, projection, comparison, arithmetic, join, and aggregate steps (~83 stencils). Any unimplemented exotic opcode cleanly returns `false` from `compile_expr`, falling back transparently to PostgreSQL's `ExecInterpExpr`.
