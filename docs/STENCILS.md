# Stencil Library & Extraction Reference

This document explains how `pg_cpjit`'s build-time Copy-and-Patch stencil pipeline works (`src/stencils.c` → `tools/extract_stencils.py` → `build/stencils_gen.h`) and how to safely add new stencils or built-in OID fast paths.

---

## 1. Stencil Calling Convention

Every stencil in `src/stencils.c` uses PostgreSQL's exact `ExprStateEvalFunc` ABI:

```c
STENCIL Datum
st_example(ExprState *state, ExprContext *econtext, bool *isNull)
{
    ...
    NEXT();
}
```

- `NEXT()`, `JUMP0()`, and `JUMP1()` expand to `__attribute__((musttail)) return __cp_next/jump0/jump1(state, econtext, isNull)`.
- Because every stencil ends in a sibling tail call, `clang -O3` restores all callee-saved registers and stack frame adjustments **before** the branch.
- `tools/extract_stencils.py` strips any trailing unconditional `b __cp_next` (ARM64) or `jmp __cp_next` (x86-64), allowing adjacent stencils to **fall straight through** with zero branch overhead. Internal (non-trailing) branches to `__cp_next`, `__cp_jump0`, or `__cp_jump1` are retained as `PATCH_ARM64_B26` / `PATCH_X86_REL32` relocations.

---

## 2. Sentinel Holes & the Opaque Inline-ASM Barrier

Runtime addresses and constants are encoded as 8 distinct 64-bit magic sentinels (`HOLE_U64_0` .. `HOLE_U64_7`) whose 16-bit chunks are pairwise disjoint (`0x5A116B117C118D11` through `0x5A886B887C888D88`).

### Why the Inline-ASM Barrier Is Mandatory

Without a compiler barrier, `clang -O3` folds struct field offsets and array scaling directly into magic constants — for example turning `fcinfo->args[0]` (`HOLE_U64_0 + 0x20`) into `0x...8D31`, or `slot->tts_values[HOLE_U64_0]` into `HOLE_U64_0 * 8`. That breaks sentinel detection on the low 16-bit `MOVZ` chunk.

`src/stencils.c` prevents this permanently with a zero-cost barrier:

```c
static __attribute__((always_inline)) inline uint64_t
cp_hole_u64(uint64_t magic)
{
    __asm__("" : "+r"(magic));
    return magic;
}
```

- Emits **0 bytes** of extra machine code.
- Forces `clang -O3` to materialize all 64 bits intact (`MOVZ` + 3 × `MOVK` on ARM64; `movabs imm64` on x86-64) before applying any offset or truncation.
- `tools/extract_stencils.py` enforces a **build-time integrity assertion**: for every stencil and every referenced hole ID, all four 16-bit chunks (`hw=0, 1, 2, 3`) must appear in equal counts, and zero unexpected external relocations (`ADRP`, literal pool loads, direct symbol calls) are permitted.

---

## 3. Stencil Inventory (83 Stencils, 11,152 B Code, 1,362 Patches)

| Category | Stencils | Notes |
|---|---|---|
| **Termination** | `st_done_return`, `st_done_no_return` | Returns `state->resvalue` / `resnull` or `(Datum) 0` |
| **Constants & Vars** | `st_const_val`, `st_const_null`, `st_{scan,inner,outer}_var`, `st_assign_{scan,inner,outer}_var`, `st_assign_tmp` | Uses pre-scaled byte offsets (`idx * sizeof(Datum)`) |
| **Tuple Fetch / Deform** | `st_{scan,inner,outer}_fetchsome` | Fast-check `slot->tts_nvalid < last_var`, calls `cpjit_deform_fast` |
| **Control Flow & Booleans** | `st_qual`, `st_jump`, `st_jump_if_{null,not_null,not_true}`, `st_bool_not`, `st_bool_{and,or}_{first,step,last}`, `st_nulltest_{is,isnot}null` | Exact PostgreSQL 3-valued SQL boolean semantics |
| **Inlined `int4` / `date`** | `st_int4_{eq,ne,lt,le,gt,ge,pl,mi,mul}` | Hardware `adds`/`subs`/`smull` + cold `cpjit_err_int4_ovf` trap |
| **Inlined `int8` / `timestamp`** | `st_int8_{eq,ne,lt,le,gt,ge,pl,mi,mul}` | Hardware 64-bit overflow check + cold `cpjit_err_int8_ovf` trap |
| **Cross-Width `int4`/`int8`** | `st_int48_{eq,lt,le,gt,ge}`, `st_int84_{eq,lt,le,gt,ge}` | Zero-call sign-extending comparisons |
| **Inlined `float8`** | `st_float8_{eq,ne,lt,le,gt,ge,pl,mi,mul,div}` | Fast finite IEEE 754 path; cold fallback to PG `fn_addr` for NaN/Inf/div0/overflow |
| **Universal Functions & Subroutines** | `st_funcexpr`, `st_funcexpr_strict{,_1,_2}`, `st_case_testval_{ptr,ecxt}`, `st_aggref`, `st_call_sub2`, `st_call_sub3` | Covers PL/pgSQL, extensions, `ParamExec`, `ParamExtern`, `ScalarArrayOp`, `MinMax` |
| **Aggregates** | `st_agg_strict_check_{args_1,args,nulls}`, `st_agg_pergroup_nullcheck`, `st_agg_trans_{int8inc,int4_sum,float8_sum,generic}` | Inlined `COUNT(*)`, `COUNT(col)`, `SUM(int4)`, `SUM(float8)` + universal `BYVAL`/`BYREF` transition helper |

---

## 4. Adding a New Stencil

1. Add `STENCIL Datum st_my_op(...)` in `src/stencils.c` using `HOLE_PTR(k, T)` / `HOLE_U64(k)` and ending with `NEXT()` (never call external C functions by name — pass their function pointer through a hole!).
2. Wire the opcode or built-in OID in `src/patcher.c` (`match_hot_strict2_oid()` or `plan_step()`).
3. Run `make` — `tools/extract_stencils.py` automatically regenerates `build/stencils_gen.h` and verifies all hole chunks and relocations.
4. Add a differential test case to `tests/run_pg_tests.py` and run `make test`.
