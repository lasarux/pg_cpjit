/* ============================================================================
 * pg_cpjit — Copy-and-Patch Stencil Library (Compiled Offline with clang -O3)
 *
 * Every stencil has the exact PostgreSQL ExprStateEvalFunc signature:
 *   Datum st_*(ExprState *state, ExprContext *econtext, bool *isNull)
 * and tail-calls __cp_next(state, econtext, isNull) so tools/extract_stencils.py
 * can strip the trailing jump for straight-line zero-branch fall-through!
 * ============================================================================ */
#include "postgres.h"
#include "executor/execExpr.h"
#include "executor/nodeAgg.h"
#include "executor/tuptable.h"
#include "fmgr.h"
#include "nodes/execnodes.h"
#include <math.h>
#include <stdint.h>

/* Distinct 64-bit magic sentinel holes (zero shared 16-bit chunks!) */
#define HOLE_U64_0  0x5A116B117C118D11ULL
#define HOLE_U64_1  0x5A226B227C228D22ULL
#define HOLE_U64_2  0x5A336B337C338D33ULL
#define HOLE_U64_3  0x5A446B447C448D44ULL
#define HOLE_U64_4  0x5A556B557C558D55ULL
#define HOLE_U64_5  0x5A666B667C668D66ULL
#define HOLE_U64_6  0x5A776B777C778D77ULL
#define HOLE_U64_7  0x5A886B887C888D88ULL

/* Opaque inline-asm barrier prevents clang -O3 from folding struct offsets,
 * index scaling, or 32-bit truncations into the 64-bit magic sentinel holes. */
static __attribute__((always_inline)) inline uint64_t
cp_hole_u64(uint64_t magic)
{
    __asm__("" : "+r"(magic));
    return magic;
}

#define HOLE_PTR(n, T) ((T)(uintptr_t) cp_hole_u64(HOLE_U64_##n))
#define HOLE_U64(n)    (cp_hole_u64(HOLE_U64_##n))

/* Continuation / branch targets patched by src/patcher.c */
extern Datum __cp_next(ExprState *state, ExprContext *econtext, bool *isNull);
extern Datum __cp_jump0(ExprState *state, ExprContext *econtext, bool *isNull);
extern Datum __cp_jump1(ExprState *state, ExprContext *econtext, bool *isNull);

#define NEXT()  __attribute__((musttail)) return __cp_next(state, econtext, isNull)
#define JUMP0() __attribute__((musttail)) return __cp_jump0(state, econtext, isNull)
#define JUMP1() __attribute__((musttail)) return __cp_jump1(state, econtext, isNull)

#define STENCIL __attribute__((noinline, used))

typedef void (*CpDeformFn)(TupleTableSlot *slot, int natts, void *plan);
typedef void (*CpOvfFn)(void);
typedef void (*CpSub2Fn)(ExprState *state, ExprEvalStep *op);
typedef void (*CpSub3Fn)(ExprState *state, ExprEvalStep *op, ExprContext *econtext);
typedef void (*CpAggTransFn)(ExprState *state, ExprEvalStep *op, ExprContext *econtext);

/* ============================================================================
 * 1. Termination
 * ============================================================================ */
STENCIL Datum
st_done_return(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *isNull = state->resnull;
    return state->resvalue;
}

STENCIL Datum
st_done_no_return(ExprState *state, ExprContext *econtext, bool *isNull)
{
    return (Datum) 0;
}

/* ============================================================================
 * 2. Constants, Vars & Projections
 * ============================================================================ */
STENCIL Datum
st_const_val(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *HOLE_PTR(0, Datum *) = (Datum) HOLE_U64(1);
    *HOLE_PTR(2, bool *)  = false;
    NEXT();
}

STENCIL Datum
st_const_null(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *HOLE_PTR(0, Datum *) = (Datum) 0;
    *HOLE_PTR(2, bool *)  = true;
    NEXT();
}

STENCIL Datum
st_scan_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_scantuple;
    *HOLE_PTR(1, Datum *) = *(Datum *)((char *) slot->tts_values + HOLE_U64(0));
    *HOLE_PTR(2, bool *)  = *(bool *)((char *) slot->tts_isnull + HOLE_U64(3));
    NEXT();
}

STENCIL Datum
st_inner_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_innertuple;
    *HOLE_PTR(1, Datum *) = *(Datum *)((char *) slot->tts_values + HOLE_U64(0));
    *HOLE_PTR(2, bool *)  = *(bool *)((char *) slot->tts_isnull + HOLE_U64(3));
    NEXT();
}

STENCIL Datum
st_outer_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_outertuple;
    *HOLE_PTR(1, Datum *) = *(Datum *)((char *) slot->tts_values + HOLE_U64(0));
    *HOLE_PTR(2, bool *)  = *(bool *)((char *) slot->tts_isnull + HOLE_U64(3));
    NEXT();
}

STENCIL Datum
st_assign_scan_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *in  = econtext->ecxt_scantuple;
    TupleTableSlot *out = state->resultslot;
    *(Datum *)((char *) out->tts_values + HOLE_U64(1)) = *(Datum *)((char *) in->tts_values + HOLE_U64(0));
    *(bool *)((char *) out->tts_isnull + HOLE_U64(3))  = *(bool *)((char *) in->tts_isnull + HOLE_U64(2));
    NEXT();
}

STENCIL Datum
st_assign_inner_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *in  = econtext->ecxt_innertuple;
    TupleTableSlot *out = state->resultslot;
    *(Datum *)((char *) out->tts_values + HOLE_U64(1)) = *(Datum *)((char *) in->tts_values + HOLE_U64(0));
    *(bool *)((char *) out->tts_isnull + HOLE_U64(3))  = *(bool *)((char *) in->tts_isnull + HOLE_U64(2));
    NEXT();
}

STENCIL Datum
st_assign_outer_var(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *in  = econtext->ecxt_outertuple;
    TupleTableSlot *out = state->resultslot;
    *(Datum *)((char *) out->tts_values + HOLE_U64(1)) = *(Datum *)((char *) in->tts_values + HOLE_U64(0));
    *(bool *)((char *) out->tts_isnull + HOLE_U64(3))  = *(bool *)((char *) in->tts_isnull + HOLE_U64(2));
    NEXT();
}

STENCIL Datum
st_assign_tmp(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *out = state->resultslot;
    *(Datum *)((char *) out->tts_values + HOLE_U64(0)) = state->resvalue;
    *(bool *)((char *) out->tts_isnull + HOLE_U64(1))  = state->resnull;
    NEXT();
}

/* ============================================================================
 * 3. Tuple Fetch / Specialized Deforming
 * ============================================================================ */
STENCIL Datum
st_scan_fetchsome(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_scantuple;
    int last_var = (int) HOLE_U64(0);
    if (__builtin_expect(slot->tts_nvalid < last_var, 0))
        HOLE_PTR(1, CpDeformFn)(slot, last_var, HOLE_PTR(2, void *));
    NEXT();
}

STENCIL Datum
st_inner_fetchsome(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_innertuple;
    int last_var = (int) HOLE_U64(0);
    if (__builtin_expect(slot->tts_nvalid < last_var, 0))
        HOLE_PTR(1, CpDeformFn)(slot, last_var, HOLE_PTR(2, void *));
    NEXT();
}

STENCIL Datum
st_outer_fetchsome(ExprState *state, ExprContext *econtext, bool *isNull)
{
    TupleTableSlot *slot = econtext->ecxt_outertuple;
    int last_var = (int) HOLE_U64(0);
    if (__builtin_expect(slot->tts_nvalid < last_var, 0))
        HOLE_PTR(1, CpDeformFn)(slot, last_var, HOLE_PTR(2, void *));
    NEXT();
}

/* ============================================================================
 * 4. Quals, Jumps, 3-Valued SQL Booleans & Null Tests
 * ============================================================================ */
STENCIL Datum
st_qual(ExprState *state, ExprContext *econtext, bool *isNull)
{
    if (*HOLE_PTR(0, bool *) || !DatumGetBool(*HOLE_PTR(1, Datum *)))
    {
        *HOLE_PTR(2, bool *)  = false;
        *HOLE_PTR(3, Datum *) = (Datum) 0;
        JUMP0();
    }
    NEXT();
}

STENCIL Datum
st_jump(ExprState *state, ExprContext *econtext, bool *isNull)
{
    JUMP0();
}

STENCIL Datum
st_jump_if_null(ExprState *state, ExprContext *econtext, bool *isNull)
{
    if (*HOLE_PTR(0, bool *))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_jump_if_not_null(ExprState *state, ExprContext *econtext, bool *isNull)
{
    if (!*HOLE_PTR(0, bool *))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_jump_if_not_true(ExprState *state, ExprContext *econtext, bool *isNull)
{
    if (*HOLE_PTR(0, bool *) || !DatumGetBool(*HOLE_PTR(1, Datum *)))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_bool_not(ExprState *state, ExprContext *econtext, bool *isNull)
{
    if (!*HOLE_PTR(0, bool *))
        *HOLE_PTR(1, Datum *) = BoolGetDatum(!DatumGetBool(*HOLE_PTR(2, Datum *)));
    NEXT();
}

STENCIL Datum
st_bool_and_first(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *anynull = HOLE_PTR(0, bool *);
    *anynull = false;
    if (*HOLE_PTR(1, bool *))
        *anynull = true;
    else if (!DatumGetBool(*HOLE_PTR(2, Datum *)))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_bool_and_step(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *anynull = HOLE_PTR(0, bool *);
    if (*HOLE_PTR(1, bool *))
        *anynull = true;
    else if (!DatumGetBool(*HOLE_PTR(2, Datum *)))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_bool_and_last(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool  *rn = HOLE_PTR(1, bool *);
    Datum *rv = HOLE_PTR(2, Datum *);
    if (!*rn && DatumGetBool(*rv) && *HOLE_PTR(0, bool *))
    {
        *rn = true;
        *rv = (Datum) 0;
    }
    NEXT();
}

STENCIL Datum
st_bool_or_first(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *anynull = HOLE_PTR(0, bool *);
    *anynull = false;
    if (*HOLE_PTR(1, bool *))
        *anynull = true;
    else if (DatumGetBool(*HOLE_PTR(2, Datum *)))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_bool_or_step(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *anynull = HOLE_PTR(0, bool *);
    if (*HOLE_PTR(1, bool *))
        *anynull = true;
    else if (DatumGetBool(*HOLE_PTR(2, Datum *)))
        JUMP0();
    NEXT();
}

STENCIL Datum
st_bool_or_last(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool  *rn = HOLE_PTR(1, bool *);
    Datum *rv = HOLE_PTR(2, Datum *);
    if (!*rn && !DatumGetBool(*rv) && *HOLE_PTR(0, bool *))
    {
        *rn = true;
        *rv = (Datum) 0;
    }
    NEXT();
}

STENCIL Datum
st_nulltest_isnull(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *rn = HOLE_PTR(0, bool *);
    *HOLE_PTR(1, Datum *) = BoolGetDatum(*rn);
    *rn = false;
    NEXT();
}

STENCIL Datum
st_nulltest_isnotnull(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *rn = HOLE_PTR(0, bool *);
    *HOLE_PTR(1, Datum *) = BoolGetDatum(!*rn);
    *rn = false;
    NEXT();
}

/* ============================================================================
 * 5. Inlined Hot Built-in Operators (Zero fmgr Call Overhead!)
 *    HOLE 0 = fcinfo, HOLE 1 = resvalue, HOLE 2 = resnull, HOLE 3 = cold fn/ovf
 * ============================================================================ */
#define DEF_INT4_CMP(NAME, OP)                                                  \
STENCIL Datum st_int4_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int32 a = DatumGetInt32(fc->args[0].value);                             \
        int32 b = DatumGetInt32(fc->args[1].value);                             \
        *HOLE_PTR(1, Datum *) = BoolGetDatum(a OP b);                           \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT4_CMP(eq, ==)
DEF_INT4_CMP(ne, !=)
DEF_INT4_CMP(lt, <)
DEF_INT4_CMP(le, <=)
DEF_INT4_CMP(gt, >)
DEF_INT4_CMP(ge, >=)

#define DEF_INT4_ARITH(NAME, BUILTIN)                                           \
STENCIL Datum st_int4_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int32 a = DatumGetInt32(fc->args[0].value);                             \
        int32 b = DatumGetInt32(fc->args[1].value);                             \
        int32 r;                                                                \
        if (__builtin_expect(BUILTIN(a, b, &r), 0))                             \
            HOLE_PTR(3, CpOvfFn)();                                             \
        *HOLE_PTR(1, Datum *) = Int32GetDatum(r);                               \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT4_ARITH(pl,  __builtin_add_overflow)
DEF_INT4_ARITH(mi,  __builtin_sub_overflow)
DEF_INT4_ARITH(mul, __builtin_mul_overflow)

#define DEF_INT8_CMP(NAME, OP)                                                  \
STENCIL Datum st_int8_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int64 a = DatumGetInt64(fc->args[0].value);                             \
        int64 b = DatumGetInt64(fc->args[1].value);                             \
        *HOLE_PTR(1, Datum *) = BoolGetDatum(a OP b);                           \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT8_CMP(eq, ==)
DEF_INT8_CMP(ne, !=)
DEF_INT8_CMP(lt, <)
DEF_INT8_CMP(le, <=)
DEF_INT8_CMP(gt, >)
DEF_INT8_CMP(ge, >=)

#define DEF_INT8_ARITH(NAME, BUILTIN)                                           \
STENCIL Datum st_int8_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int64 a = DatumGetInt64(fc->args[0].value);                             \
        int64 b = DatumGetInt64(fc->args[1].value);                             \
        int64 r;                                                                \
        if (__builtin_expect(BUILTIN(a, b, &r), 0))                             \
            HOLE_PTR(3, CpOvfFn)();                                             \
        *HOLE_PTR(1, Datum *) = Int64GetDatum(r);                               \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT8_ARITH(pl,  __builtin_add_overflow)
DEF_INT8_ARITH(mi,  __builtin_sub_overflow)
DEF_INT8_ARITH(mul, __builtin_mul_overflow)

#define DEF_INT48_CMP(NAME, OP)                                                 \
STENCIL Datum st_int48_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int64 a = (int64) DatumGetInt32(fc->args[0].value);                     \
        int64 b = DatumGetInt64(fc->args[1].value);                             \
        *HOLE_PTR(1, Datum *) = BoolGetDatum(a OP b);                           \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT48_CMP(eq, ==)
DEF_INT48_CMP(lt, <)
DEF_INT48_CMP(le, <=)
DEF_INT48_CMP(gt, >)
DEF_INT48_CMP(ge, >=)

#define DEF_INT84_CMP(NAME, OP)                                                 \
STENCIL Datum st_int84_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        int64 a = DatumGetInt64(fc->args[0].value);                             \
        int64 b = (int64) DatumGetInt32(fc->args[1].value);                     \
        *HOLE_PTR(1, Datum *) = BoolGetDatum(a OP b);                           \
        *HOLE_PTR(2, bool *)  = false;                                          \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_INT84_CMP(eq, ==)
DEF_INT84_CMP(lt, <)
DEF_INT84_CMP(le, <=)
DEF_INT84_CMP(gt, >)
DEF_INT84_CMP(ge, >=)

/* Float8 comparisons: fast inline IEEE-754 + cold NaN fallback to PG fn_addr */
#define DEF_FLOAT8_CMP(NAME, OP)                                                \
STENCIL Datum st_float8_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        double a = DatumGetFloat8(fc->args[0].value);                           \
        double b = DatumGetFloat8(fc->args[1].value);                           \
        if (__builtin_expect(isnan(a) || isnan(b), 0)) {                        \
            fc->isnull = false;                                                 \
            *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);                \
            *HOLE_PTR(2, bool *)  = fc->isnull;                                 \
        } else {                                                                \
            *HOLE_PTR(1, Datum *) = BoolGetDatum(a OP b);                       \
            *HOLE_PTR(2, bool *)  = false;                                      \
        }                                                                       \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_FLOAT8_CMP(eq, ==)
DEF_FLOAT8_CMP(ne, !=)
DEF_FLOAT8_CMP(lt, <)
DEF_FLOAT8_CMP(le, <=)
DEF_FLOAT8_CMP(gt, >)
DEF_FLOAT8_CMP(ge, >=)

/* Float8 arithmetic: fast inline IEEE-754 + cold Inf/NaN/div0 fallback to PG */
#define DEF_FLOAT8_ARITH(NAME, OP)                                              \
STENCIL Datum st_float8_##NAME(ExprState *state, ExprContext *econtext, bool *isNull) \
{                                                                               \
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);                        \
    if (fc->args[0].isnull | fc->args[1].isnull) {                              \
        *HOLE_PTR(2, bool *) = true;                                            \
    } else {                                                                    \
        double a = DatumGetFloat8(fc->args[0].value);                           \
        double b = DatumGetFloat8(fc->args[1].value);                           \
        double r = a OP b;                                                      \
        if (__builtin_expect(!isfinite(r) || (r == 0.0 && a != 0.0 && b != 0.0), 0)) { \
            fc->isnull = false;                                                 \
            *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);                \
            *HOLE_PTR(2, bool *)  = fc->isnull;                                 \
        } else {                                                                \
            *HOLE_PTR(1, Datum *) = Float8GetDatum(r);                          \
            *HOLE_PTR(2, bool *)  = false;                                      \
        }                                                                       \
    }                                                                           \
    NEXT();                                                                     \
}

DEF_FLOAT8_ARITH(pl,  +)
DEF_FLOAT8_ARITH(mi,  -)
DEF_FLOAT8_ARITH(mul, *)

STENCIL Datum
st_float8_div(ExprState *state, ExprContext *econtext, bool *isNull)
{
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);
    if (fc->args[0].isnull | fc->args[1].isnull)
    {
        *HOLE_PTR(2, bool *) = true;
    }
    else
    {
        double a = DatumGetFloat8(fc->args[0].value);
        double b = DatumGetFloat8(fc->args[1].value);
        if (__builtin_expect(b == 0.0 || !isfinite(a) || !isfinite(b), 0))
        {
            fc->isnull = false;
            *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
            *HOLE_PTR(2, bool *)  = fc->isnull;
        }
        else
        {
            double r = a / b;
            if (__builtin_expect(!isfinite(r) || (r == 0.0 && a != 0.0), 0))
            {
                fc->isnull = false;
                *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
                *HOLE_PTR(2, bool *)  = fc->isnull;
            }
            else
            {
                *HOLE_PTR(1, Datum *) = Float8GetDatum(r);
                *HOLE_PTR(2, bool *)  = false;
            }
        }
    }
    NEXT();
}

/* ============================================================================
 * 6. Universal fmgr & PG Helper Stencils (100% Extension & Error Safety)
 * ============================================================================ */
STENCIL Datum
st_funcexpr(ExprState *state, ExprContext *econtext, bool *isNull)
{
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);
    fc->isnull = false;
    *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
    *HOLE_PTR(2, bool *)  = fc->isnull;
    NEXT();
}

STENCIL Datum
st_funcexpr_strict_1(ExprState *state, ExprContext *econtext, bool *isNull)
{
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);
    if (fc->args[0].isnull)
    {
        *HOLE_PTR(2, bool *) = true;
    }
    else
    {
        fc->isnull = false;
        *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
        *HOLE_PTR(2, bool *)  = fc->isnull;
    }
    NEXT();
}

STENCIL Datum
st_funcexpr_strict_2(ExprState *state, ExprContext *econtext, bool *isNull)
{
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);
    if (fc->args[0].isnull | fc->args[1].isnull)
    {
        *HOLE_PTR(2, bool *) = true;
    }
    else
    {
        fc->isnull = false;
        *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
        *HOLE_PTR(2, bool *)  = fc->isnull;
    }
    NEXT();
}

STENCIL Datum
st_funcexpr_strict(ExprState *state, ExprContext *econtext, bool *isNull)
{
    FunctionCallInfo fc = HOLE_PTR(0, FunctionCallInfo);
    int nargs = (int) HOLE_U64(4);
    for (int i = 0; i < nargs; i++)
    {
        if (fc->args[i].isnull)
        {
            *HOLE_PTR(2, bool *) = true;
            NEXT();
        }
    }
    fc->isnull = false;
    *HOLE_PTR(1, Datum *) = HOLE_PTR(3, PGFunction)(fc);
    *HOLE_PTR(2, bool *)  = fc->isnull;
    NEXT();
}

STENCIL Datum
st_case_testval_ptr(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *HOLE_PTR(2, Datum *) = *HOLE_PTR(0, Datum *);
    *HOLE_PTR(3, bool *)  = *HOLE_PTR(1, bool *);
    NEXT();
}

STENCIL Datum
st_case_testval_ecxt(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *HOLE_PTR(2, Datum *) = econtext->caseValue_datum;
    *HOLE_PTR(3, bool *)  = econtext->caseValue_isNull;
    NEXT();
}

STENCIL Datum
st_aggref(ExprState *state, ExprContext *econtext, bool *isNull)
{
    *HOLE_PTR(1, Datum *) = *(Datum *)((char *) econtext->ecxt_aggvalues + HOLE_U64(0));
    *HOLE_PTR(2, bool *)  = *(bool *)((char *) econtext->ecxt_aggnulls + HOLE_U64(3));
    NEXT();
}

STENCIL Datum
st_call_sub2(ExprState *state, ExprContext *econtext, bool *isNull)
{
    HOLE_PTR(0, CpSub2Fn)(state, HOLE_PTR(1, ExprEvalStep *));
    NEXT();
}

STENCIL Datum
st_call_sub3(ExprState *state, ExprContext *econtext, bool *isNull)
{
    HOLE_PTR(0, CpSub3Fn)(state, HOLE_PTR(1, ExprEvalStep *), econtext);
    NEXT();
}

/* ============================================================================
 * 7. Aggregate Steps (Hot Inlined COUNT / SUM + Generic Transition Helper)
 * ============================================================================ */
STENCIL Datum
st_agg_strict_check_args_1(ExprState *state, ExprContext *econtext, bool *isNull)
{
    NullableDatum *args = HOLE_PTR(0, NullableDatum *);
    if (args[0].isnull)
        JUMP0();
    NEXT();
}

STENCIL Datum
st_agg_strict_check_args(ExprState *state, ExprContext *econtext, bool *isNull)
{
    NullableDatum *args = HOLE_PTR(0, NullableDatum *);
    int nargs = (int) HOLE_U64(1);
    for (int i = 0; i < nargs; i++)
    {
        if (args[i].isnull)
            JUMP0();
    }
    NEXT();
}

STENCIL Datum
st_agg_strict_check_nulls(ExprState *state, ExprContext *econtext, bool *isNull)
{
    bool *nulls = HOLE_PTR(0, bool *);
    int nargs = (int) HOLE_U64(1);
    for (int i = 0; i < nargs; i++)
    {
        if (nulls[i])
            JUMP0();
    }
    NEXT();
}

STENCIL Datum
st_agg_pergroup_nullcheck(ExprState *state, ExprContext *econtext, bool *isNull)
{
    AggState *aggstate = (AggState *) state->parent;
    AggStatePerGroup grp = *(AggStatePerGroup *)((char *) aggstate->all_pergroups + HOLE_U64(0));
    if (grp == NULL)
        JUMP0();
    NEXT();
}

/* Inlined COUNT(*) / COUNT(col): int8inc directly on pergroup->transValue! */
STENCIL Datum
st_agg_trans_int8inc(ExprState *state, ExprContext *econtext, bool *isNull)
{
    AggState *aggstate = (AggState *) state->parent;
    AggStatePerGroup base = *(AggStatePerGroup *)((char *) aggstate->all_pergroups + HOLE_U64(0));
    AggStatePerGroup pg = (AggStatePerGroup)((char *) base + HOLE_U64(1));
    if (__builtin_expect(!pg->transValueIsNull, 1))
    {
        int64 v = DatumGetInt64(pg->transValue);
        int64 r;
        if (__builtin_expect(__builtin_add_overflow(v, (int64) 1, &r), 0))
            HOLE_PTR(2, CpOvfFn)();
        pg->transValue = Int64GetDatum(r);
    }
    NEXT();
}

/* Inlined SUM(int4) -> int8 (int4_sum): non-strict int4->int8 widen + sum directly on pergroup! */
STENCIL Datum
st_agg_trans_int4_sum(ExprState *state, ExprContext *econtext, bool *isNull)
{
    AggState *aggstate = (AggState *) state->parent;
    AggStatePerGroup base = *(AggStatePerGroup *)((char *) aggstate->all_pergroups + HOLE_U64(0));
    AggStatePerGroup pg = (AggStatePerGroup)((char *) base + HOLE_U64(1));
    FunctionCallInfo fc = HOLE_PTR(2, FunctionCallInfo);
    if (__builtin_expect(!fc->args[1].isnull, 1))
    {
        int64 inc = (int64) DatumGetInt32(fc->args[1].value);
        if (__builtin_expect(pg->transValueIsNull, 0))
        {
            pg->transValue = Int64GetDatum(inc);
            pg->transValueIsNull = false;
            pg->noTransValue = false;
        }
        else
        {
            int64 r;
            if (__builtin_expect(__builtin_add_overflow(DatumGetInt64(pg->transValue), inc, &r), 0))
                HOLE_PTR(3, CpOvfFn)();
            pg->transValue = Int64GetDatum(r);
        }
    }
    NEXT();
}

/* Inlined SUM(float8) -> float8 (float8pl): init_strict_byval directly on pergroup! */
STENCIL Datum
st_agg_trans_float8_sum(ExprState *state, ExprContext *econtext, bool *isNull)
{
    AggState *aggstate = (AggState *) state->parent;
    AggStatePerGroup base = *(AggStatePerGroup *)((char *) aggstate->all_pergroups + HOLE_U64(0));
    AggStatePerGroup pg = (AggStatePerGroup)((char *) base + HOLE_U64(1));
    FunctionCallInfo fc = HOLE_PTR(2, FunctionCallInfo);
    double inc = DatumGetFloat8(fc->args[1].value);
    if (__builtin_expect(pg->noTransValue, 0))
    {
        pg->transValue = Float8GetDatum(inc);
        pg->transValueIsNull = false;
        pg->noTransValue = false;
    }
    else if (!pg->transValueIsNull)
    {
        double a = DatumGetFloat8(pg->transValue);
        double r = a + inc;
        if (__builtin_expect(!isfinite(r), 0))
        {
            HOLE_PTR(3, CpAggTransFn)(state, HOLE_PTR(4, ExprEvalStep *), econtext);
            NEXT();
        }
        pg->transValue = Float8GetDatum(r);
    }
    NEXT();
}

/* Generic safe aggregate transition helper (covers ALL 6 BYVAL/BYREF variants) */
STENCIL Datum
st_agg_trans_generic(ExprState *state, ExprContext *econtext, bool *isNull)
{
    HOLE_PTR(0, CpAggTransFn)(state, HOLE_PTR(1, ExprEvalStep *), econtext);
    NEXT();
}
