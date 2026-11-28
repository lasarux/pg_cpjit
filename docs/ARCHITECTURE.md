# `pg_cpjit` Architecture

`pg_cpjit` is a pluggable PostgreSQL 16–18 JIT provider (`jit_provider = 'pg_cpjit'`) engineered for **microsecond compilation latency** and **zero external runtime dependencies** (75 KB shared library, no LLVM).

---

## 1. Design Philosophy: Compile Latency as a First-Class Constraint

PostgreSQL's built-in `llvmjit` provider pays **10–100 ms** of LLVM IR construction, optimization, and MCJIT codegen overhead per query. That forces PostgreSQL to default to `jit_above_cost = 100000`, leaving short queries, dynamic ORM SQL, serverless connections, and OLTP workloads permanently interpreted.

`pg_cpjit` targets the opposite point on the Pareto frontier:

| Property | PostgreSQL `llvmjit` | `pg_cpjit` |
|---|---|---|
| Binary footprint | ~80–120 MB (`libLLVM`) | **~75 KB** (`libSystem` / `libc` only) |
| Compile time (3 funcs) | 10,000–100,000 µs | **1–5 µs** (Copy-and-Patch) / **~5–20 µs** (Dataflow Tier) |
| Safe `jit_above_cost` | `100000` (analytics only) | **`0`** (safe on OLTP & dynamic SQL) |
| Works on stock Homebrew PG 18 | No (`USE_LLVM` undefined) | **Yes** (uses PG's native `jit_provider` hook) |

---

## 2. Integration Surface with PostgreSQL 16–18

PostgreSQL exposes a clean 3-callback provider ABI in `src/include/jit/jit.h`:

```c
PGDLLEXPORT void _PG_jit_provider_init(JitProviderCallbacks *cb)
{
    cb->reset_after_error = cpjit_reset_after_error;
    cb->release_context   = cpjit_release_context;
    cb->compile_expr      = cpjit_compile_expr;
}
```

- **Discovery**: PostgreSQL's `provider_init()` probes `<pkglibdir>/<jit_provider><DLSUFFIX>` once per backend session.
- **Context lifecycle**: On the first compilable `ExprState` in an `EState`, `cpjit_compile_expr()` allocates a `CpJitContext` (embedding `JitContext` as its first field) in `TopMemoryContext` and attaches it to `estate->es_jit`. When the executor finishes, `jit_release_context()` calls `cpjit_release_context()` (which recycles executable slabs and deletes `deform_mcxt`) and then `pfree()`s the `JitContext` itself.
- **Instrumentation**: `cpjit_compile_expr_impl()` populates `JitInstrumentation` (`created_functions`, `generation_counter`, `deform_counter`, `emission_counter`), so standard `EXPLAIN (ANALYZE)` prints exact microsecond compilation timings automatically.
- **Clean fallback**: Returning `false` from `compile_expr` leaves `state->evalfunc` pointing to PostgreSQL's `ExecInterpExpr` — guaranteeing 100% SQL compatibility even for exotic or extension-defined opcodes.

---

## 3. Execution Pipeline

```
                   ┌───────────────────────────────────────────┐
                   │   BUILD TIME (offline, once via `make`)   │
                   └───────────────────────────────────────────┘
                                         │
               src/stencils.c ──(clang -O3 -c)──▶ build/stencils.o
                                                        │
                              tools/extract_stencils.py (hole integrity checks)
                                                        ▼
                                             build/stencils_gen.h
                                         (83 stencils, 11 KB, 1362 patches)

                   ┌───────────────────────────────────────────┐
                   │     QUERY TIME (~1–5 µs per ExprState)    │
                   └───────────────────────────────────────────┘
                                         │
                        ExprState (steps[0..steps_len-1])
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   │  Pass 1 (src/patcher.c: plan_step)        │
                   │   • Decode opcodes via ExecEvalStepOp()   │
                   │   • Match hot built-in OIDs (int4/8/f8)   │
                   │   • Build CpDeformPlan for fixed prefixes │
                   │   • Compute exact byte offset of each step│
                   └─────────────────────┬─────────────────────┘
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   │  Pass 2 (src/patcher.c + src/jit_mem.c)   │
                   │   • Pop recycled 64 KB W^X slab (0 mmap!) │
                   │   • Flip W^X -> writable                  │
                   │   • Linear memcpy + apply_patch()         │
                   │   • Flip W^X -> executable + flush I-cache│
                   │   • Install code ptr as state->evalfunc   │
                   └───────────────────────────────────────────┘
```

---

## 4. Core Subsystems

### 4.1 W^X Executable Slab Manager (`src/jit_mem.c`)
- **macOS Apple Silicon (ARM64)**: Allocates 64 KB slabs via `mmap(..., PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANON|MAP_JIT)` and toggles per-thread write protection with `pthread_jit_write_protect_np(0/1)` + `sys_icache_invalidate()`.
- **Linux (ARM64 & x86-64)**: Allocates RW slabs via `mmap`, flips to `PROT_READ|PROT_EXEC` via `mprotect`, and clears I-cache via `__builtin___clear_cache()`.
- **Backend Slab Recycle Cache**: Since PostgreSQL backends are single-threaded processes, `cpjit_mem_free_all()` retains up to 4 × 64 KB slabs in a process-local free list rather than calling `munmap()` after every query. This eliminates kernel TLB shootdowns and cuts warm compile latency from ~16–20 µs to **1–5 µs**.

### 4.2 Specialized Tuple Deforming (`src/deform.c`)
- During Pass 1, `cpjit_build_deform_plan()` inspects `op->d.fetch.known_desc` and precomputes exact aligned byte offsets (`col_off[]`, `col_len[]`) for the leading fixed-width by-value prefix (1/2/4/8-byte non-dropped columns).
- At runtime, `cpjit_deform_fast()` checks `TTS_IS_BUFFERTUPLE || TTS_IS_HEAPTUPLE`, `!HEAP_HASNULL`, and `tup_natts >= fast_prefix`, unpacks `slot->tts_nvalid .. fast_prefix - 1` in a tight loop, and **always updates `hslot->off`** so any downstream node (`HashJoin`, `Agg`, `SubPlan`) requesting more columns resumes cleanly in `slot_getsomeattrs_int()`.

### 4.3 `ereport` / `siglongjmp` Error Safety
- Compiled code preserves the platform ABI frame pointer (`-fno-omit-frame-pointer` on ARM64, standard frame linkage on x86-64) and never mutates global provider state mid-execution.
- Signed integer overflow (`int4`/`int8`) and IEEE 754 edge cases (`float8` div-by-zero, overflow, NaN) branch to cold C helpers (`cpjit_err_int4_ovf`, `cpjit_err_int8_ovf`, or PostgreSQL's original `fn_addr`), which invoke `ereport(ERROR, ...)` and unwind cleanly through `PG_CATCH` / `siglongjmp`.
- `cpjit_reset_after_error()` ensures Apple Silicon W^X protection is restored to execute mode after any abort.

---

## 5. Tier 2 Architecture: FPGA-Inspired Dataflow Compilation (Next Tier)

1-to-1 Copy-and-Patch still routes intermediate values through PostgreSQL's memory mailboxes (`slot->tts_values[]`, `fcinfo->args[]`, `state->resvalue`/`resnull`) and materializes 64-bit pointers per step.

The Tier 2 **Dataflow Backend** (`src/dataflow.c`) applies four hardware-synthesis techniques inspired by PyFabric directly to PostgreSQL's `ExprState` DAG:

1. **Wire Routing (Dataflow DAG → Registers + CSE)**: Treats `op->resvalue` / `fcinfo->args[]` pointers as DAG wires, deduplicates common subexpressions (e.g., `l_extendedprice * (1.0 - l_discount)` in TPC-H Q1), and routes values through ARM64 registers (`x9–x15`, `d0–d7`, `d16–d31`) instead of RAM.
2. **On-Demand Direct Tuple Slicing**: Loads only the columns actually referenced directly from `HeapTupleHeader + t_hoff` guarded by a single upfront `!HEAP_HASNULL` check — skipping all unused columns on rows rejected by a filter.
3. **Branchless MUX / LUT Predicates**: Compiles multi-predicate `AND` filter chains into branchless `CCMP` / `FCCMP` / `CSET` + `AND` sequences to eliminate branch misprediction stalls on mid-selectivity predicates.
4. **DSP / FMA Fusion**: Fuses `mul + add` and `mul + agg_sum` (e.g., `sum(l_extendedprice * l_discount)`) into hardware `FMADD` / `MADD` instructions updating `pergroup->transValue` directly in place.

Any expression outside the fast dataflow subset falls back transparently to the Tier 1 Copy-and-Patch compiler (and from there to `ExecInterpExpr`), preserving 100% PostgreSQL SQL compatibility.
