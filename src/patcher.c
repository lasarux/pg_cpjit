/* ============================================================================
 * pg_cpjit — Two-Pass Copy-and-Patch Expression Compiler & Cold Helpers
 * Compiles PostgreSQL ExprEvalStep[0..steps_len-1] directly into native
 * machine code in ~5–25 microseconds with zero LLVM dependency!
 * ============================================================================ */
#include "patcher.h"
#include <time.h>
#include "dataflow.h"
#include "deform.h"
#include "stencils_gen.h"

#include "executor/nodeAgg.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "nodes/execnodes.h"
#include "utils/builtins.h"
#include "utils/datum.h"
#include "utils/fmgroids.h"
#include "utils/memutils.h"

#include <string.h>

/* ============================================================================
 * Cold Error & Generic Aggregate Transition Helpers (called from JIT code)
 * ============================================================================ */
static void
cpjit_err_int4_ovf(void)
{
    ereport(ERROR,
            (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
             errmsg("integer out of range")));
}

static void
cpjit_err_int8_ovf(void)
{
    ereport(ERROR,
            (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
             errmsg("bigint out of range")));
}

static void
cpjit_agg_trans_helper(ExprState *state, ExprEvalStep *op, ExprContext *econtext)
{
    AggState *aggstate = (AggState *) state->parent;
    AggStatePerTrans pertrans = op->d.agg_trans.pertrans;
    AggStatePerGroup pergroup = &aggstate->all_pergroups[op->d.agg_trans.setoff][op->d.agg_trans.transno];
    FunctionCallInfo fcinfo = pertrans->transfn_fcinfo;
    ExprEvalOp opcode = ExecEvalStepOp(state, op);
    MemoryContext oldContext;
    Datum newVal;

    /* Handle INIT_STRICT (first non-NULL input initializes transValue directly) */
    if (opcode == EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYVAL ||
        opcode == EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYREF)
    {
        if (pergroup->noTransValue)
        {
            ExecAggInitGroup(aggstate, pertrans, pergroup, op->d.agg_trans.aggcontext);
            return;
        }
        if (pergroup->transValueIsNull)
            return;
    }
    else if (opcode == EEOP_AGG_PLAIN_TRANS_STRICT_BYVAL ||
             opcode == EEOP_AGG_PLAIN_TRANS_STRICT_BYREF)
    {
        if (pergroup->transValueIsNull)
            return;
    }

    oldContext = MemoryContextSwitchTo(aggstate->tmpcontext->ecxt_per_tuple_memory);
    aggstate->curaggcontext = op->d.agg_trans.aggcontext;
    aggstate->current_set = op->d.agg_trans.setno;
    aggstate->curpertrans = pertrans;

    fcinfo->args[0].value = pergroup->transValue;
    fcinfo->args[0].isnull = pergroup->transValueIsNull;
    fcinfo->isnull = false;

    newVal = FunctionCallInvoke(fcinfo);

    if (opcode == EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYREF ||
        opcode == EEOP_AGG_PLAIN_TRANS_STRICT_BYREF ||
        opcode == EEOP_AGG_PLAIN_TRANS_BYREF)
    {
        if (DatumGetPointer(newVal) != DatumGetPointer(pergroup->transValue))
            newVal = ExecAggCopyTransValue(aggstate, pertrans,
                                           newVal, fcinfo->isnull,
                                           pergroup->transValue,
                                           pergroup->transValueIsNull);
    }

    pergroup->transValue = newVal;
    pergroup->transValueIsNull = fcinfo->isnull;
    MemoryContextSwitchTo(oldContext);
}

/* ============================================================================
 * Step Plan Descriptor (Pass 1 -> Pass 2)
 * ============================================================================ */
typedef struct CpStepPlan
{
    CpStencilId stencil;
    uint64_t    holes[8];
    int         jump0;      /* target step index or -1 */
    int         jump1;      /* target step index or -1 */
    uint32_t    code_off;   /* byte offset in output buffer */
} CpStepPlan;

/* Map hot built-in strict 2-arg OIDs to inlined zero-overhead stencils */
static bool
match_hot_strict2_oid(Oid fn_oid, CpStencilId *out_st, uint64_t *out_cold)
{
    switch (fn_oid)
    {
        /* int4 & date comparisons (date is int32 in PG!) */
        case F_INT4EQ: case F_DATE_EQ: *out_st = ST_INT4_EQ; return true;
        case F_INT4NE: case F_DATE_NE: *out_st = ST_INT4_NE; return true;
        case F_INT4LT: case F_DATE_LT: *out_st = ST_INT4_LT; return true;
        case F_INT4LE: case F_DATE_LE: *out_st = ST_INT4_LE; return true;
        case F_INT4GT: case F_DATE_GT: *out_st = ST_INT4_GT; return true;
        case F_INT4GE: case F_DATE_GE: *out_st = ST_INT4_GE; return true;

        /* int4 arithmetic with exact PG overflow trap */
        case F_INT4PL:  *out_st = ST_INT4_PL;  *out_cold = (uint64_t)(uintptr_t) cpjit_err_int4_ovf; return true;
        case F_INT4MI:  *out_st = ST_INT4_MI;  *out_cold = (uint64_t)(uintptr_t) cpjit_err_int4_ovf; return true;
        case F_INT4MUL: *out_st = ST_INT4_MUL; *out_cold = (uint64_t)(uintptr_t) cpjit_err_int4_ovf; return true;

        /* int8 & timestamp comparisons (timestamp is int64 in PG!) */
        case F_INT8EQ: case F_TIMESTAMP_EQ: *out_st = ST_INT8_EQ; return true;
        case F_INT8NE: case F_TIMESTAMP_NE: *out_st = ST_INT8_NE; return true;
        case F_INT8LT: case F_TIMESTAMP_LT: *out_st = ST_INT8_LT; return true;
        case F_INT8LE: case F_TIMESTAMP_LE: *out_st = ST_INT8_LE; return true;
        case F_INT8GT: case F_TIMESTAMP_GT: *out_st = ST_INT8_GT; return true;
        case F_INT8GE: case F_TIMESTAMP_GE: *out_st = ST_INT8_GE; return true;

        /* int8 arithmetic with exact PG overflow trap */
        case F_INT8PL:  *out_st = ST_INT8_PL;  *out_cold = (uint64_t)(uintptr_t) cpjit_err_int8_ovf; return true;
        case F_INT8MI:  *out_st = ST_INT8_MI;  *out_cold = (uint64_t)(uintptr_t) cpjit_err_int8_ovf; return true;
        case F_INT8MUL: *out_st = ST_INT8_MUL; *out_cold = (uint64_t)(uintptr_t) cpjit_err_int8_ovf; return true;

        /* cross-width int4/int8 comparisons */
        case F_INT48EQ: *out_st = ST_INT48_EQ; return true;
        case F_INT48LT: *out_st = ST_INT48_LT; return true;
        case F_INT48LE: *out_st = ST_INT48_LE; return true;
        case F_INT48GT: *out_st = ST_INT48_GT; return true;
        case F_INT48GE: *out_st = ST_INT48_GE; return true;
        case F_INT84EQ: *out_st = ST_INT84_EQ; return true;
        case F_INT84LT: *out_st = ST_INT84_LT; return true;
        case F_INT84LE: *out_st = ST_INT84_LE; return true;
        case F_INT84GT: *out_st = ST_INT84_GT; return true;
        case F_INT84GE: *out_st = ST_INT84_GE; return true;

        /* float8 comparisons & arithmetic (cold path falls back to PG fn_addr) */
        case F_FLOAT8EQ:  *out_st = ST_FLOAT8_EQ;  return true;
        case F_FLOAT8NE:  *out_st = ST_FLOAT8_NE;  return true;
        case F_FLOAT8LT:  *out_st = ST_FLOAT8_LT;  return true;
        case F_FLOAT8LE:  *out_st = ST_FLOAT8_LE;  return true;
        case F_FLOAT8GT:  *out_st = ST_FLOAT8_GT;  return true;
        case F_FLOAT8GE:  *out_st = ST_FLOAT8_GE;  return true;
        case F_FLOAT8PL:  *out_st = ST_FLOAT8_PL;  return true;
        case F_FLOAT8MI:  *out_st = ST_FLOAT8_MI;  return true;
        case F_FLOAT8MUL: *out_st = ST_FLOAT8_MUL; return true;
        case F_FLOAT8DIV: *out_st = ST_FLOAT8_DIV; return true;

        default:
            return false;
    }
}

/* ============================================================================
 * Pass 1: Plan every ExprEvalStep -> Stencil + Hole Values
 * Returns false if an unsupported opcode is encountered (clean fallback to PG).
 * ============================================================================ */
static bool
plan_step(CpJitContext *ctx, ExprState *state, ExprEvalStep *op, CpStepPlan *p)
{
    ExprEvalOp opcode = ExecEvalStepOp(state, op);
    memset(p, 0, sizeof(*p));
    p->jump0 = -1;
    p->jump1 = -1;

    switch (opcode)
    {
        case EEOP_DONE_RETURN:
            p->stencil = ST_DONE_RETURN;
            return true;

        case EEOP_DONE_NO_RETURN:
            p->stencil = ST_DONE_NO_RETURN;
            return true;

        case EEOP_CONST:
            if (op->d.constval.isnull)
            {
                p->stencil = ST_CONST_NULL;
                p->holes[0] = (uint64_t)(uintptr_t) op->resvalue;
                p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            }
            else
            {
                p->stencil = ST_CONST_VAL;
                p->holes[0] = (uint64_t)(uintptr_t) op->resvalue;
                p->holes[1] = (uint64_t) op->d.constval.value;
                p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            }
            return true;

        case EEOP_SCAN_VAR:
            p->stencil = ST_SCAN_VAR;
            p->holes[0] = (uint64_t) op->d.var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t) op->d.var.attnum * sizeof(bool);
            return true;

        case EEOP_INNER_VAR:
            p->stencil = ST_INNER_VAR;
            p->holes[0] = (uint64_t) op->d.var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t) op->d.var.attnum * sizeof(bool);
            return true;

        case EEOP_OUTER_VAR:
            p->stencil = ST_OUTER_VAR;
            p->holes[0] = (uint64_t) op->d.var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t) op->d.var.attnum * sizeof(bool);
            return true;

        case EEOP_ASSIGN_SCAN_VAR:
            p->stencil = ST_ASSIGN_SCAN_VAR;
            p->holes[0] = (uint64_t) op->d.assign_var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t) op->d.assign_var.resultnum * sizeof(Datum);
            p->holes[2] = (uint64_t) op->d.assign_var.attnum * sizeof(bool);
            p->holes[3] = (uint64_t) op->d.assign_var.resultnum * sizeof(bool);
            return true;

        case EEOP_ASSIGN_INNER_VAR:
            p->stencil = ST_ASSIGN_INNER_VAR;
            p->holes[0] = (uint64_t) op->d.assign_var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t) op->d.assign_var.resultnum * sizeof(Datum);
            p->holes[2] = (uint64_t) op->d.assign_var.attnum * sizeof(bool);
            p->holes[3] = (uint64_t) op->d.assign_var.resultnum * sizeof(bool);
            return true;

        case EEOP_ASSIGN_OUTER_VAR:
            p->stencil = ST_ASSIGN_OUTER_VAR;
            p->holes[0] = (uint64_t) op->d.assign_var.attnum * sizeof(Datum);
            p->holes[1] = (uint64_t) op->d.assign_var.resultnum * sizeof(Datum);
            p->holes[2] = (uint64_t) op->d.assign_var.attnum * sizeof(bool);
            p->holes[3] = (uint64_t) op->d.assign_var.resultnum * sizeof(bool);
            return true;

        case EEOP_ASSIGN_TMP:
            p->stencil = ST_ASSIGN_TMP;
            p->holes[0] = (uint64_t) op->d.assign_tmp.resultnum * sizeof(Datum);
            p->holes[1] = (uint64_t) op->d.assign_tmp.resultnum * sizeof(bool);
            return true;

        case EEOP_SCAN_FETCHSOME:
        case EEOP_INNER_FETCHSOME:
        case EEOP_OUTER_FETCHSOME:
        {
            CpDeformPlan *dplan = NULL;
            if ((ctx->base.flags & PGJIT_DEFORM) && op->d.fetch.known_desc != NULL)
            {
                instr_time t0, t1;
                INSTR_TIME_SET_CURRENT(t0);
                dplan = cpjit_build_deform_plan(ctx->deform_mcxt,
                                                op->d.fetch.known_desc,
                                                op->d.fetch.last_var);
                INSTR_TIME_SET_CURRENT(t1);
                INSTR_TIME_ACCUM_DIFF(ctx->base.instr.deform_counter, t1, t0);
            }
            p->stencil = (opcode == EEOP_SCAN_FETCHSOME)  ? ST_SCAN_FETCHSOME :
                         (opcode == EEOP_INNER_FETCHSOME) ? ST_INNER_FETCHSOME :
                                                            ST_OUTER_FETCHSOME;
            p->holes[0] = (uint64_t) op->d.fetch.last_var;
            p->holes[1] = (uint64_t)(uintptr_t) cpjit_deform_fast;
            p->holes[2] = (uint64_t)(uintptr_t) dplan;
            return true;
        }

        case EEOP_QUAL:
            p->stencil = ST_QUAL;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t)(uintptr_t) op->resvalue;
            p->jump0 = op->d.qualexpr.jumpdone;
            return true;

        case EEOP_JUMP:
            p->stencil = ST_JUMP;
            p->jump0 = op->d.jump.jumpdone;
            return true;

        case EEOP_JUMP_IF_NULL:
            p->stencil = ST_JUMP_IF_NULL;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->jump0 = op->d.jump.jumpdone;
            return true;

        case EEOP_JUMP_IF_NOT_NULL:
            p->stencil = ST_JUMP_IF_NOT_NULL;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->jump0 = op->d.jump.jumpdone;
            return true;

        case EEOP_JUMP_IF_NOT_TRUE:
            p->stencil = ST_JUMP_IF_NOT_TRUE;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->jump0 = op->d.jump.jumpdone;
            return true;

        case EEOP_BOOL_NOT_STEP:
            p->stencil = ST_BOOL_NOT;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resvalue;
            return true;

        case EEOP_BOOL_AND_STEP_FIRST:
        case EEOP_BOOL_AND_STEP:
        case EEOP_BOOL_AND_STEP_LAST:
            p->stencil = (opcode == EEOP_BOOL_AND_STEP_FIRST) ? ST_BOOL_AND_FIRST :
                         (opcode == EEOP_BOOL_AND_STEP)       ? ST_BOOL_AND_STEP :
                                                                ST_BOOL_AND_LAST;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.boolexpr.anynull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[2] = (uint64_t)(uintptr_t) op->resvalue;
            p->jump0 = op->d.boolexpr.jumpdone;
            return true;

        case EEOP_BOOL_OR_STEP_FIRST:
        case EEOP_BOOL_OR_STEP:
        case EEOP_BOOL_OR_STEP_LAST:
            p->stencil = (opcode == EEOP_BOOL_OR_STEP_FIRST) ? ST_BOOL_OR_FIRST :
                         (opcode == EEOP_BOOL_OR_STEP)       ? ST_BOOL_OR_STEP :
                                                               ST_BOOL_OR_LAST;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.boolexpr.anynull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[2] = (uint64_t)(uintptr_t) op->resvalue;
            p->jump0 = op->d.boolexpr.jumpdone;
            return true;

        case EEOP_NULLTEST_ISNULL:
            p->stencil = ST_NULLTEST_ISNULL;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            return true;

        case EEOP_NULLTEST_ISNOTNULL:
            p->stencil = ST_NULLTEST_ISNOTNULL;
            p->holes[0] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            return true;

        case EEOP_FUNCEXPR:
            p->stencil = ST_FUNCEXPR;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.func.fcinfo_data;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t)(uintptr_t) op->d.func.fn_addr;
            return true;

        case EEOP_FUNCEXPR_STRICT_1:
            p->stencil = ST_FUNCEXPR_STRICT_1;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.func.fcinfo_data;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t)(uintptr_t) op->d.func.fn_addr;
            return true;

        case EEOP_FUNCEXPR_STRICT_2:
        {
            CpStencilId hot_st;
            uint64_t cold_fn = (uint64_t)(uintptr_t) op->d.func.fn_addr;
            if (op->d.func.finfo &&
                match_hot_strict2_oid(op->d.func.finfo->fn_oid, &hot_st, &cold_fn))
            {
                p->stencil = hot_st;
                p->holes[0] = (uint64_t)(uintptr_t) op->d.func.fcinfo_data;
                p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
                p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
                p->holes[3] = cold_fn;
                return true;
            }
            p->stencil = ST_FUNCEXPR_STRICT_2;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.func.fcinfo_data;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t)(uintptr_t) op->d.func.fn_addr;
            return true;
        }

        case EEOP_FUNCEXPR_STRICT:
            p->stencil = ST_FUNCEXPR_STRICT;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.func.fcinfo_data;
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t)(uintptr_t) op->d.func.fn_addr;
            p->holes[4] = (uint64_t) op->d.func.nargs;
            return true;

        case EEOP_FUNCEXPR_FUSAGE:
            p->stencil = ST_CALL_SUB3;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalFuncExprFusage;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_FUNCEXPR_STRICT_FUSAGE:
            p->stencil = ST_CALL_SUB3;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalFuncExprStrictFusage;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_CASE_TESTVAL:
            if (op->d.casetest.value != NULL)
            {
                p->stencil = ST_CASE_TESTVAL_PTR;
                p->holes[0] = (uint64_t)(uintptr_t) op->d.casetest.value;
                p->holes[1] = (uint64_t)(uintptr_t) op->d.casetest.isnull;
            }
            else
            {
                p->stencil = ST_CASE_TESTVAL_ECXT;
            }
            p->holes[2] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[3] = (uint64_t)(uintptr_t) op->resnull;
            return true;

        case EEOP_AGGREF:
            p->stencil = ST_AGGREF;
            p->holes[0] = (uint64_t) op->d.aggref.aggno * sizeof(Datum);
            p->holes[1] = (uint64_t)(uintptr_t) op->resvalue;
            p->holes[2] = (uint64_t)(uintptr_t) op->resnull;
            p->holes[3] = (uint64_t) op->d.aggref.aggno * sizeof(bool);
            return true;

        case EEOP_PARAM_EXEC:
            p->stencil = ST_CALL_SUB3;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalParamExec;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_PARAM_EXTERN:
            p->stencil = ST_CALL_SUB3;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalParamExtern;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_SCALARARRAYOP:
            p->stencil = ST_CALL_SUB2;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalScalarArrayOp;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_HASHED_SCALARARRAYOP:
            p->stencil = ST_CALL_SUB3;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalHashedScalarArrayOp;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_MINMAX:
            p->stencil = ST_CALL_SUB2;
            p->holes[0] = (uint64_t)(uintptr_t) ExecEvalMinMax;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;

        case EEOP_AGG_STRICT_INPUT_CHECK_ARGS_1:
            p->stencil = ST_AGG_STRICT_CHECK_ARGS_1;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.agg_strict_input_check.args;
            p->jump0 = op->d.agg_strict_input_check.jumpnull;
            return true;

        case EEOP_AGG_STRICT_INPUT_CHECK_ARGS:
            p->stencil = ST_AGG_STRICT_CHECK_ARGS;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.agg_strict_input_check.args;
            p->holes[1] = (uint64_t) op->d.agg_strict_input_check.nargs;
            p->jump0 = op->d.agg_strict_input_check.jumpnull;
            return true;

        case EEOP_AGG_STRICT_INPUT_CHECK_NULLS:
            p->stencil = ST_AGG_STRICT_CHECK_NULLS;
            p->holes[0] = (uint64_t)(uintptr_t) op->d.agg_strict_input_check.nulls;
            p->holes[1] = (uint64_t) op->d.agg_strict_input_check.nargs;
            p->jump0 = op->d.agg_strict_input_check.jumpnull;
            return true;

        case EEOP_AGG_PLAIN_PERGROUP_NULLCHECK:
            p->stencil = ST_AGG_PERGROUP_NULLCHECK;
            p->holes[0] = (uint64_t) op->d.agg_plain_pergroup_nullcheck.setoff * sizeof(AggStatePerGroup);
            p->jump0 = op->d.agg_plain_pergroup_nullcheck.jumpnull;
            return true;

        case EEOP_AGG_PLAIN_TRANS_STRICT_BYVAL:
        case EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYVAL:
        case EEOP_AGG_PLAIN_TRANS_BYVAL:
        case EEOP_AGG_PLAIN_TRANS_STRICT_BYREF:
        case EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYREF:
        case EEOP_AGG_PLAIN_TRANS_BYREF:
        {
            AggStatePerTrans pt = op->d.agg_trans.pertrans;
            Oid fn_oid = pt ? pt->transfn_oid : InvalidOid;

            /* Fast-path inlined COUNT(*)/COUNT(col) = int8inc / int8inc_any */
            if (opcode == EEOP_AGG_PLAIN_TRANS_STRICT_BYVAL &&
                (fn_oid == F_INT8INC || fn_oid == F_INT8INC_ANY))
            {
                p->stencil = ST_AGG_TRANS_INT8INC;
                p->holes[0] = (uint64_t) op->d.agg_trans.setoff * sizeof(AggStatePerGroup);
                p->holes[1] = (uint64_t) op->d.agg_trans.transno * sizeof(AggStatePerGroupData);
                p->holes[2] = (uint64_t)(uintptr_t) cpjit_err_int8_ovf;
                return true;
            }
            /* Fast-path inlined SUM(int4) -> int8 (F_INT4_SUM = 1841, non-strict BYVAL) */
            if (opcode == EEOP_AGG_PLAIN_TRANS_BYVAL && fn_oid == F_INT4_SUM)
            {
                p->stencil = ST_AGG_TRANS_INT4_SUM;
                p->holes[0] = (uint64_t) op->d.agg_trans.setoff * sizeof(AggStatePerGroup);
                p->holes[1] = (uint64_t) op->d.agg_trans.transno * sizeof(AggStatePerGroupData);
                p->holes[2] = (uint64_t)(uintptr_t) pt->transfn_fcinfo;
                p->holes[3] = (uint64_t)(uintptr_t) cpjit_err_int8_ovf;
                return true;
            }
            /* Fast-path inlined SUM(float8) -> float8 (F_FLOAT8PL) */
            if (opcode == EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYVAL && fn_oid == F_FLOAT8PL)
            {
                p->stencil = ST_AGG_TRANS_FLOAT8_SUM;
                p->holes[0] = (uint64_t) op->d.agg_trans.setoff * sizeof(AggStatePerGroup);
                p->holes[1] = (uint64_t) op->d.agg_trans.transno * sizeof(AggStatePerGroupData);
                p->holes[2] = (uint64_t)(uintptr_t) pt->transfn_fcinfo;
                p->holes[3] = (uint64_t)(uintptr_t) cpjit_agg_trans_helper;
                p->holes[4] = (uint64_t)(uintptr_t) op;
                return true;
            }

            /* Universal safe aggregate transition fallback */
            p->stencil = ST_AGG_TRANS_GENERIC;
            p->holes[0] = (uint64_t)(uintptr_t) cpjit_agg_trans_helper;
            p->holes[1] = (uint64_t)(uintptr_t) op;
            return true;
        }

        default:
            /* Cleanly decline exotic/unimplemented opcodes -> PG uses ExecInterpExpr! */
            return false;
    }
}

/* ============================================================================
 * Pass 2: Copy & Patch All Planned Stencils Into Executable Memory (~5–25 us)
 * ============================================================================ */
static void
apply_patch(uint8_t *buf, uint32_t step_off, const CpPatch *pt,
            const CpStepPlan *plan, const CpStepPlan *all_plans, int step_idx)
{
    uint32_t pos = step_off + pt->offset;
    switch (pt->kind)
    {
        case PATCH_ARM64_MOV16:
        {
            uint32_t insn;
            memcpy(&insn, buf + pos, 4);
            uint32_t imm16 = (uint32_t)((plan->holes[pt->hole_id] >> (pt->hw * 16)) & 0xFFFFU);
            insn = (insn & ~(0xFFFFU << 5)) | (imm16 << 5);
            memcpy(buf + pos, &insn, 4);
            break;
        }
        case PATCH_ARM64_B26:
        {
            int target_step = (pt->hole_id == 0) ? (step_idx + 1) :
                              (pt->hole_id == 1) ? plan->jump0 : plan->jump1;
            int32_t byte_delta = (int32_t) all_plans[target_step].code_off - (int32_t) pos;
            uint32_t word_delta = ((uint32_t)(byte_delta >> 2)) & 0x03FFFFFFU;
            uint32_t insn;
            memcpy(&insn, buf + pos, 4);
            insn = (insn & 0xFC000000U) | word_delta;
            memcpy(buf + pos, &insn, 4);
            break;
        }
        case PATCH_X86_IMM64:
        {
            uint64_t val = plan->holes[pt->hole_id];
            memcpy(buf + pos, &val, 8);
            break;
        }
        case PATCH_X86_REL32:
        {
            int target_step = (pt->hole_id == 0) ? (step_idx + 1) :
                              (pt->hole_id == 1) ? plan->jump0 : plan->jump1;
            int32_t rel = (int32_t) all_plans[target_step].code_off - (int32_t)(pos + 4);
            memcpy(buf + pos, &rel, 4);
            break;
        }
    }
}

bool
cpjit_compile_expr_impl(CpJitContext *ctx, ExprState *state)
{
    int nsteps = state->steps_len;
    if (nsteps <= 0 || nsteps > 4096)
        return false;

    instr_time t_start, t_end;
    struct timespec w0, w1;
    INSTR_TIME_SET_CURRENT(t_start);

    /* Stack-allocate step plan for typical expressions (<= 256 steps) */
    CpStepPlan stack_plans[256];
    CpStepPlan *plans = (nsteps <= 256)
        ? stack_plans
        : (CpStepPlan *) palloc(sizeof(CpStepPlan) * (size_t) nsteps);

    uint32_t total_bytes = 0;
    instr_time t_p0, t_p1, t_c0, t_c1, t_m0, t_m1;
    clock_gettime(CLOCK_MONOTONIC, &w0);
    INSTR_TIME_SET_CURRENT(t_p0);
    for (int i = 0; i < nsteps; i++)
    {
        if (!plan_step(ctx, state, &state->steps[i], &plans[i]))
        {
            if (plans != stack_plans)
                pfree(plans);
            return false;
        }
        plans[i].code_off = total_bytes;
        total_bytes += cp_stencils[plans[i].stencil].code_len;
    }
    INSTR_TIME_SET_CURRENT(t_p1);

    uint8_t *code = cpjit_mem_alloc(&ctx->mem, total_bytes);
    if (!code)
    {
        if (plans != stack_plans)
            pfree(plans);
        return false;
    }

    cpjit_mem_write_enable(code, total_bytes);
    INSTR_TIME_SET_CURRENT(t_c0);
    for (int i = 0; i < nsteps; i++)
    {
        const CpStencil *st = &cp_stencils[plans[i].stencil];
        uint32_t off = plans[i].code_off;
        if (st->code_len > 0)
            memcpy(code + off, st->code, st->code_len);
        for (uint16_t j = 0; j < st->num_patches; j++)
            apply_patch(code, off, &st->patches[j], &plans[i], plans, i);
    }
    INSTR_TIME_SET_CURRENT(t_c1);
    cpjit_mem_exec_enable(code, total_bytes);
    INSTR_TIME_SET_CURRENT(t_m1);

    if (plans != stack_plans)
        pfree(plans);

    /* Install Tier 1 Copy-and-Patch function first, then attempt Tier 2 FPGA
     * Dataflow upgrade for non-trivial expressions (skipping tiny <=4-step OLTP ops). */
    state->evalfunc = (ExprStateEvalFunc) code;
    state->evalfunc_private = ctx;

    ctx->tier2_installed = false;
    ctx->tier2_bytes = 0;
    if (!ctx->reuse_tier2 && cpjit_tier2_enabled && nsteps >= 5 &&
        cpjit_try_compile_dataflow(ctx, state, code))
        ctx->tier2_installed = true;

    INSTR_TIME_SET_CURRENT(t_end);
    ctx->base.instr.created_functions++;
    {
        static uint64_t acc_plan, acc_alloc, acc_copy, acc_exec;
        static uint64_t cnt, acc_bytes;
        instr_time d;
        d = t_p1; INSTR_TIME_SUBTRACT(d, t_start); acc_plan += INSTR_TIME_GET_NANOSEC(d);
        d = t_c0; INSTR_TIME_SUBTRACT(d, t_p1); acc_alloc += INSTR_TIME_GET_NANOSEC(d);
        d = t_c1; INSTR_TIME_SUBTRACT(d, t_c0); acc_copy += INSTR_TIME_GET_NANOSEC(d);
        d = t_m1; INSTR_TIME_SUBTRACT(d, t_c1); acc_exec += INSTR_TIME_GET_NANOSEC(d);
        acc_bytes += total_bytes;
        cnt++;
        clock_gettime(CLOCK_MONOTONIC, &w1);
        double wall_ns = ((double) (w1.tv_sec - w0.tv_sec)) * 1e9 + (double) (w1.tv_nsec - w0.tv_nsec);
        if ((cnt % 500) == 0 && getenv("CBPJIT_DEBUG_TIMING"))
            fprintf(stderr, "[cpjit][phase] n=%llu avg: plan=%.0fns alloc+wr=%.0fns copy+patch=%.0fns exec=%0.fns wall=%.0fns bytes=%llu\n",
                    (unsigned long long) cnt,
                    (double) acc_plan / cnt, (double) acc_alloc / cnt,
                    (double) acc_copy / cnt, (double) acc_exec / cnt,
                    wall_ns, (unsigned long long) (acc_bytes / cnt));
    }
    return true;
}
