# pg_cpjit — a zero-LLVM, three-tier PostgreSQL JIT (ARM64 + x86-64)

`pg_cpjit` is a small (~140 KB) PostgreSQL 16–18 extension (PostgreSQL License) that replaces LLVM-based JIT with three progressively faster execution tiers. It runs on **ARM64 (NEON)** and **x86-64 (AVX-512 / AVX2)**.

Instead of embedding a ~100 MB LLVM toolchain that spends 10–100 ms compiling an expression, it stitches pre-compiled machine code in microseconds:

1. **Tier 1 — Copy-and-Patch `jit_provider` (1–5 µs).** 83 `-O3` stencils (~11 KB) are copied into recycled 64 KB W^X slabs and relocated with inline patches. Handles general SQL expressions, joins, `CASE`, `ScalarArrayOp`, PL/pgSQL, and `ereport`/`siglongjmp` unwinding.
2. **Tier 2 — Register-routed dataflow compiler (9–13 µs).** Lifts hot `QUAL` and `Agg` `ExprState` pipelines into a CSE register DAG with live-range recycling, on-demand `HeapTupleHeader` loads, branchless range predicates, and transactional `COUNT`/`SUM`/`AVG` updates. Tier 1 remains as a per-row cold fallback for NULLs, NaN, group init, and overflow. Implemented twice: ARM64 (`FCCMP`) and x86-64 (byte-level encoder, RIP-relative literal pool, `ucomisd` + condition decomposition for PG's total float order).
3. **Tier 3 — Page-batch `CustomScan` (`CpBatchAgg`).** Scans whole 8 KB heap pages under one `BUFFER_LOCK_SHARE`, uses `PageIsAllVisible()` with exact per-tuple MVCC checks on dirty pages, and runs columnar-per-page SIMD filters + a vector aggregate DAG (NEON on ARM64, AVX-512/AVX2 on x86-64). Respects `work_mem`, updates `pg_stat_user_tables`, and declines index scans.

---

## Why this is interesting (the honest version)

The useful result is not "10× faster". It is the crossover behaviour:

- **LLVM JIT compile cost dominates short queries.** On this host, `llvmjit` spends ~26 ms compiling even a 100-row query; copy-and-patch compiles in single-digit microseconds. The 1M-row crossover: interpreter 40.0 ms, `llvmjit` 51.2 ms, pg_cpjit Tier 2 21.0 ms, Tier 3 10.0 ms.
- **Compile-per-query still loses OLTP TPS.** With `jit_above_cost = 0`, `pgbench -S` is 3.7 % *slower* than the interpreter. PG 18 rebuilds `ExprState` on every executor start, so even a prepared statement recompiles (11 JIT functions on each `EXECUTE`). A compiled-code cache helps only marginally (+2.4 % on a short Tier 2 query).
- **Tier 3 wins on wide/deform-heavy tables and is parity on narrow ones.** On the 13-column synthetic table it is 4.03× faster than 1-core PostgreSQL and 1.57× faster than 4-worker parallel on Q6; on a 4-column table it is at parity. `EXPLAIN ANALYZE` timings exaggerate the interpreter baseline because of per-row instrumentation — use TPS for OLTP claims.
- **The x86 port was found by chasing crashes**, not by writing code: a missing REX.W on `movsxd` silently zero-extended negative int4 (sum off by 2³² per row), a wrong REX bit on `xorps` broke AVG's first-row guard, and a fallback trampoline that skipped its stack restore returned into the heap.

That is the path this README documents, so others can reproduce it.

---

## Verified benchmarks

### x86-64 Linux, PG 18.7 Debian 13, 1M-row synthetic 13-column table (median of 7 interleaved runs)

| Query | 1c Interp | 4w parallel PG | Tier 2 JIT | **Tier 3 SIMD** | vs 1c | vs 4w |
|---|---:|---:|---:|---:|---:|---:|
| TPC-H Q6 | 39.79 ms | 15.46 ms | 20.47 ms | **9.86 ms** | 4.03× | 1.57× |
| TPC-H Q1 (7 aggs) | 221.04 ms | 55.84 ms | 193.39 ms | **25.90 ms** | 8.53× | 2.16× |
| Heavy expr + int arith | 88.69 ms | 25.90 ms | 40.74 ms | **34.40 ms** | 2.58× | 0.75× |
| Wide 13-col deform agg | 132.66 ms | 35.36 ms | 88.61 ms | **19.14 ms** | 6.93× | 1.85× |

### Head-to-head vs PostgreSQL's LLVM JIT (same host, `jit_above_cost = 0`)

| Rows | Interpreter | llvmjit (total / compile) | pg_cpjit Tier 2 | pg_cpjit Tier 3 |
|---:|---:|---:|---:|---:|
| 100 | 0.02 ms | 25.59 ms (25.6 ms) | 0.01 ms | 0.01 ms |
| 10,000 | 0.38 ms | 26.01 ms (25.7 ms) | 0.20 ms | 0.05 ms |
| 100,000 | 4.25 ms | 28.53 ms (25.9 ms) | 1.87 ms | 0.49 ms |
| 1,000,000 | 40.02 ms | 51.20 ms (26.3 ms) | 20.96 ms | 9.96 ms |

### TPS matrix (pgbench, scale 5, 3 interleaved × 2 s rounds, mean ± sd)

`pgbench -S`, 4 clients: interpreter 147,173 ± 1,405 TPS; Tier 1+2 135,291 ± 1,917 TPS (−8 %); Tier 3 SIMD 8 133,849 ± 2,283 TPS. Full matrix across 1/4/8/16 clients and SIMD levels 0/4/8 is in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

Correctness gates on every commit: **42/42** differential tests and **200/200** fuzz queries, each at SIMD levels **0, 4, 8**.

---

## Quick start

```bash
make
make install      # installs pg_cpjit.so into $(pg_config --pkglibdir)
make test         # 42 live PostgreSQL differential + MVCC + cost-model tests
make fuzz         # 200 randomized differential fuzz queries
make fuzz-prepared # prepared-statements fuzz (covers the compiled-code cache path)
make bench        # analytical + llvmjit crossover + pgbench (needs llvmjit installed)
```

`postgresql.conf`:

```ini
shared_preload_libraries = 'pg_cpjit'
jit = on
jit_provider = 'pg_cpjit'
jit_above_cost = 0
jit_expressions = on
jit_tuple_deforming = on
```

Session knobs (all `PGC_USERSET`):

| GUC | Default | Meaning |
|---|---|---|
| `pg_cpjit.batch_scan` | `on` | Enable/disable Tier 3 `CpBatchAgg` |
| `pg_cpjit.tier2` | `on` | Enable/disable Tier 2 dataflow upgrade (`nsteps >= 5`) |
| `pg_cpjit.simd_level` | `-1` | Force Tier 3 ISA: `0` scalar, `4` AVX2/NEON, `8` AVX-512; `-1` auto |
| `pg_cpjit.code_cache` | `on` | Cache compiled Tier 2 functions across executions of a cached plan |

`simd_level` is a GUC because PostgreSQL 18 clears backend environments, so the older `CBPJIT_SIMD_LEVEL` environment knob is ignored inside backends.

---

## How to follow this path

1. **Read the design docs**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/STENCILS.md`](docs/STENCILS.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/ROADMAP.md`](docs/ROADMAP.md).
2. **Commit sequence that built the x86 port**: `4062800` Linux support → `e92dc1a` AVX-512/AVX2 engine → `bd55c2f` quick wins → `c5b5a4f` RWX slab → `7bbad49` x86 Tier 2 → `e5d87af` compiled-code cache.
3. **Keep the gates green on every step**: `make test && make fuzz` with `CBPJIT_SIMD_LEVEL` set to 0/4/8. The fuzzer compares byte-for-byte against the interpreter.
4. **Encoder lessons (x86-64)**: `movsxd` needs REX.W even for low registers; `xorps xmmN,xmmN` needs REX.R; a cold-fallback trampoline must restore `rdi`/`rsi` and `rsp` *before* the indirect jump; a literal pool plus RIP-relative `disp32` fixups replaces ARM literal pools and branch patching.
5. **Measure TPS, not just EXPLAIN time**: `bench/tps_matrix.py` drives a pre-initialized cluster through all tier/ISA/client combinations using `PGOPTIONS`.

---

## Honest limitations & caveats

- **OLTP with `jit_above_cost = 0` regresses** (~4–8 % on `pgbench -S`). Leave `jit_above_cost` at its default for short queries; the JIT path is for expensive expressions.
- **No `NUMERIC` fast path**: those queries fall back to the interpreter/Tier 1.
- **Fast path targets `!HEAP_HASNULL` fixed-width prefixes**; nullable rows correctly take the scalar path.
- **Tier 3 is single-worker** (`CpBatchAgg` has no parallel DSM scan yet); 4-worker PostgreSQL can beat it on narrow tables.
- **Tier 3 declines index scans** so plans are never hijacked.
- **Group hash is `work_mem`-bounded** with a hard runtime guard for stale stats.
- **x86 Tier 3 parity on narrow tables**: the SIMD engine is +63 % over scalar level 0, but the interpreter is already as fast on 4-column scans. Cross-page batching was tried and reverted — it was correct but gave no TPS gain while pinning extra buffers.
- **Benchmarks are from one shared host**; treat sub-10 % deltas as noise.

Licensed under the [PostgreSQL License](LICENSE).
