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

## 5. Tier 2 Architecture: FPGA-Inspired Dataflow Compiler (`src/dataflow.c`)

1-to-1 Copy-and-Patch still routes intermediate values through PostgreSQL's memory mailboxes (`slot->tts_values[]`, `fcinfo->args[]`, `state->resvalue`/`resnull`) and materializes 64-bit pointers per step.

The Tier 2 **Dataflow Backend** (`src/dataflow.c`, ARM64) applies four hardware-synthesis techniques inspired by PyFabric directly to PostgreSQL's `ExprState` DAG, upgrading hot `QUAL` and `Agg` expressions in **~5–10 µs** on top of Tier 1:

1. **Wire Routing + Hash-Consing CSE + Live-Range Register Recycling**:
   - Treats `op->resvalue` and `fcinfo->args[]` addresses as DAG wires (automatically capturing PostgreSQL's pre-folded `fc->args[]` constants from `ExecInitFunc`).
   - Interns `(op, subop, lhs, rhs, imm64)` to deduplicate shared column loads and subexpressions (e.g., `l_extendedprice * (1.0 - l_discount)` in TPC-H Q1 is computed once and fanned out across multiple aggregates).
   - Tracks per-node consumer refcounts (`uses`) and recycles dead registers into caller-saved bitmasks (`x6–x13`, `d0–d7`, `d16–d27`) — keeping both `QUAL` and `AGG` functions **100% leaf (zero stack frame, zero spills)**!
   - Hoists constants and pointers into an 8-byte-aligned PC-relative literal pool (`LDR Xt/Dt, #pc_rel` = 1 instruction instead of 4 `MOVZ`/`MOVK` instructions).
2. **On-Demand Direct Tuple Slicing (BRAM-Style)**:
   - Emits one upfront fast-path guard checking `TTSOpsBufferHeapTuple || TTSOpsHeapTuple`, `tup != NULL`, `!HEAP_HASNULL`, and `tup_natts >= max_attnum`.
   - Loads each column lazily from `[tp, #col_off]` right before its first consuming predicate. In TPC-H Q6, ~85% of rows fail the `l_shipdate` range check after loading **4 bytes**, skipping the remaining 12 columns and all `slot->tts_values[]` writes completely.
3. **Branchless MUX / LUT Range Fusion**:
   - `df_fuse_qual_ranges()` fuses adjacent same-column range checks into single-branch forms: `int4`/`date` `[lo, hi)` becomes a 2-instruction unsigned wrap check `(uint32)(x - lo) < (hi - lo)`, and `float8` `[lo, hi]` becomes a branchless `FCMP` + `FCCMP` pair (with `b.vs` fallback for PostgreSQL's exact NaN total order).
4. **Transactional DSP / PerGroup Aggregate Fusion (3-Phase Clock Model)**:
   - **Phase 1 (Guard)**: Verifies tuple header, `all_pergroups[setoff] != NULL`, and that every `pergroup[transno]` is initialized (`transValueIsNull == 0 && noTransValue == 0`, plus uncompressed 1D `ArrayType` with `N > 0.0` for `AVG(float8)`). Row #1 of each group falls back cleanly to Tier 1.
   - **Phase 2 (Compute)**: Evaluates the CSE wire DAG and computes every aggregate's new state (`COUNT`, `SUM(int4)`, `SUM(float8)`, and exact Youngs-Cramer `{N, Sx, Sxx}` for `AVG`/`STDDEV`/`VARIANCE`) purely in registers, checking all signed overflows and `!isfinite` before touching memory.
   - **Phase 3 (Commit)**: Atomically writes all updated `pergroup` states and returns `0`.
   - Because `x0, x1, x2` (`state, econtext, isNull`) are never clobbered on the fast path and no mutations occur before Phase 3, **any** edge case (NULLs, first row of group, virtual/minimal slots, NaN, overflow) executes a 1-instruction atomic tail-jump to the Tier 1 Copy-and-Patch fallback with zero partial state corruption!

---

## 6. Tier 3 Architecture: Page-Batch `CustomScan` + ARM64 NEON SIMD (`src/batch_scan.c`)

Even with optimal expression codegen, PostgreSQL's `jit_provider` hook executes inside the tuple-at-a-time Volcano executor (`heap_getnextslot` + `ExecScan` + `HashAgg` per row), capping single-core speedups around ~2–3× (~18 ns/row on TPC-H Q6).

**Tier 3 (`CpBatchAgg`)** breaks past that ceiling as a pure extension (zero PostgreSQL fork):

1. **Planner Hook (`create_upper_paths_hook` at `UPPERREL_GROUP_AGG`)**:
   - Registered in `_PG_init()` (via `shared_preload_libraries = 'pg_cpjit'` or `LOAD 'pg_cpjit'`), controlled at runtime by GUC `pg_cpjit.batch_scan` (`on`/`off`).
   - Fast-exits immediately on non-aggregate OLTP queries (`!parse->hasAggs && parse->groupClause == NIL`).
   - **Never hijacks index plans**: requires `input_rel->cheapest_total_path->pathtype == T_SeqScan` and uses PostgreSQL's real sequential I/O cost (`seq_page_cost * input_rel->pages`) plus measured batch CPU cost (`tuples * (cpu_tuple_cost * 0.15 + cpu_operator_cost * 0.10 * npreds)`).
   - **Respects `work_mem`**: estimates group cardinality via `estimate_num_groups()` and declines high-cardinality `GROUP BY` queries whose hash table would exceed `work_mem`, plus enforces a hard runtime `work_mem` bound in `cb_ht_grow()`.
   - Matches single-table plain heap scans (`relkind == RELKIND_RELATION`, `relam == HEAP_TABLE_AM_OID`, no RLS, no `HAVING`/grouping sets/SRFs) with bare-`Var` `GROUP BY` keys (0–4 cols, tracked with per-group `null_mask` for `NULL` group keys) and `COUNT`/`SUM(int4/float8)`/`AVG(float8)`/`MIN`/`MAX` aggregates.
   - Extracts bare `Var`s and `Aggref`s via `pull_var_clause()` into `custom_scan_tlist`, letting PostgreSQL's `setrefs.c` wire `ORDER BY`, `LIMIT`, and outer expressions (e.g., `round(sum(...)::numeric, 4)`) automatically.
2. **Page-at-a-Time MVCC-Safe Heap Scanning & Stats Accounting**:
   - Calls `pgstat_count_heap_scan(rel)`, updates `tuples_returned` per page, and updates `ps.instrument->nfiltered1` so `pg_stat_user_tables` and `EXPLAIN (ANALYZE)` remain accurate.
   - Reads 8 KB heap pages sequentially via `ReadBufferExtended(..., BAS_BULKREAD)` + `LockBuffer(buf, BUFFER_LOCK_SHARE)`.
   - Uses `PageIsAllVisible(page)` on clean MVCC pages (`snapshot_type == SNAPSHOT_MVCC && !takenDuringRecovery`) to skip per-tuple visibility checks, and falls back to exact `HeapTupleSatisfiesVisibility(&loctup, snapshot, buf)` on every dirty/unvacuumed page.
   - Collects up to `MaxHeapTuplesPerPage` visible `!HEAP_HASNULL` raw tuple pointers into an L1-resident batch (`ptrs[0..nbatch-1]`), routing any individual `HEAP_HASNULL` or short tuple to exact `heap_deform_tuple()` scalar evaluation.
   - Releases each buffer lock and calls `CHECK_FOR_INTERRUPTS()` at every page boundary.
3. **Columnar-per-Page ARM64 NEON SIMD Execution**:
   - **Selection-vector filtering**: Orders cheap direct-column NEON predicates (`int32x4_t` unsigned range/compare, `float64x2_t` range/compare with 4-row all-zero fast skip) ahead of compound DAG predicates. Each compound predicate evaluates only its reachable dependency bitmask (`dep_mask`) over surviving `sel[]` rows.
   - **Vectorized CSE DAG + exact traps**: Evaluates shared aggregate subexpressions (e.g., `l_extendedprice * (1.0 - l_discount)`) into L1-resident 2 KB stack vectors using ARM64 NEON (`vaddl_s32`/`vsubl_s32`/`vmull_s32` with SIMD `[INT32_MIN, INT32_MAX]` overflow checks; `vaddq_f64`/`vsubq_f64`/`vmulq_f64`/`vdivq_f64` with SIMD `Inf`/`NaN`/`div0`/underflow checks matching exact PG `ereport` errors).
   - **Aggregation**: Plain aggregates use horizontal NEON reductions (`vaddw_s32`, `vaddq_f64`, `cnt += nsel`); grouped aggregates scatter into a compact L1-resident open-addressed hash table (`CbGroupEntry`).
