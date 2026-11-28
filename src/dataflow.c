/* ============================================================================
 * pg_cpjit — Tier 2 FPGA-Inspired Dataflow DAG Compiler (ARM64 / x86-64)
 *
 * Implements:
 *   1. Wire-Routed Dataflow Netlist + Hash-Consing CSE (zero RAM mailboxes)
 *   2. On-Demand Direct Tuple Slicing (raw HeapTupleHeader loads, lazy per qual)
 *   3. Branchless MUX / LUT Predicates (fused int4/float8 ranges + CCMP/FCCMP)
 *   4. Transactional DSP / PerGroup Aggregate Fusion (COUNT, SUM int4/float8,
 *      AVG float8 Youngs-Cramer) with 1-instruction atomic fallback to Tier 1!
 * ============================================================================ */
#include "dataflow.h"
#include "deform.h"

#include "access/htup_details.h"
#include "executor/nodeAgg.h"
#include "executor/tuptable.h"
#include "fmgr.h"
#include "nodes/execnodes.h"
#include "utils/array.h"
#include "utils/fmgroids.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Netlist capacity constants (shared between the ARM64 and x86-64 lanes)
 */
#define DF_MAX_LITERALS    96
#define DF_MAX_NODES       128
#define DF_MAX_WIRES       256
#define DF_MAX_QUALS       32
#define DF_MAX_AGGS        16
#define DF_MAX_COLS        64
typedef enum DfSlotSrc
{
    DF_SLOT_NONE = 0,
    DF_SLOT_SCAN,
    DF_SLOT_INNER,
    DF_SLOT_OUTER
} DfSlotSrc;

typedef enum DfOp
{
    DF_COL_I32 = 0,
    DF_COL_I64,
    DF_COL_F64,
    DF_COL_I16,
    DF_COL_I8,
    DF_CONST_I64,
    DF_CONST_F64,
    DF_I4_ADD,
    DF_I4_SUB,
    DF_I4_MUL,
    DF_I8_ADD,
    DF_I8_SUB,
    DF_I8_MUL,
    DF_F8_ADD,
    DF_F8_SUB,
    DF_F8_MUL,
    DF_F8_DIV,
    DF_I4_CMP,
    DF_I8_CMP,
    DF_I48_CMP,
    DF_I84_CMP,
    DF_F8_CMP,
    DF_I4_RANGE,    /* fused: lo <= x < hi  (subop=0) or lo <= x <= hi (subop=1) */
    DF_F8_RANGE     /* fused: lo <= d <= hi (subop=1) or lo <= d < hi  (subop=0) */
} DfOp;

typedef enum DfCmp
{
    DCMP_EQ = 0,
    DCMP_NE,
    DCMP_LT,
    DCMP_LE,
    DCMP_GT,
    DCMP_GE
} DfCmp;

typedef enum DfAggKind
{
    DAGG_INT8INC = 0,
    DAGG_INT4_SUM,
    DAGG_FLOAT8_SUM,
    DAGG_FLOAT8_AVG
} DfAggKind;

typedef struct DfNode
{
    DfOp     op;
    uint8_t  subop;    /* DfCmp or range inclusive flag or col_len */
    int16_t  a;        /* lhs node id (or attnum for DF_COL_*) */
    int16_t  b;        /* rhs node id (or col_off for DF_COL_*) */
    uint64_t imm64;    /* constant bits (or packed range lo/hi for I4_RANGE) */
    uint64_t imm64_hi; /* upper bound bits for F8_RANGE */
    int8_t   reg;      /* assigned physical ARM64 register (-1 = unassigned) */
    uint16_t uses;     /* remaining consumer count for live-range reg recycling */
    bool     emitted;
    bool     is_fp;
} DfNode;

typedef struct DfWireBinding
{
    Datum  *addr;
    int16_t node_id;
} DfWireBinding;

typedef struct DfAggItem
{
    DfAggKind kind;
    int       setoff;
    int       transno;
    int16_t   val_node; /* -1 for COUNT(*) */
    int8_t    res_reg;  /* Phase 2 computed new value reg */
    int8_t    aux_reg1; /* For AVG: new Sx reg */
    int8_t    aux_reg2; /* For AVG: new Sxx reg */
    int8_t    arr_reg;  /* For AVG: ArrayType* reg */
} DfAggItem;

typedef struct DfGraph
{
    DfSlotSrc     slot_src;
    int           max_attnum; /* 1-based max col referenced */
    uint16_t      col_off[DF_MAX_COLS];
    uint8_t       col_len[DF_MAX_COLS];
    bool          col_is_fp[DF_MAX_COLS];
    int           fast_prefix;

    DfNode        nodes[DF_MAX_NODES];
    int           nnodes;

    DfWireBinding wires[DF_MAX_WIRES];
    int           nwires;

    /* For QUAL graphs */
    int16_t       quals[DF_MAX_QUALS];
    int           nquals;

    /* For AGG graphs */
    DfAggItem     aggs[DF_MAX_AGGS];
    int           naggs;
    int           agg_setoff; /* common setoff (0 for plain/hashed agg) */

    bool          uses_fp_check;
    bool          uses_avg;
} DfGraph;

static inline bool
df_op_is_fp(DfOp op)
{
    return (op == DF_COL_F64 || op == DF_CONST_F64 ||
            op == DF_F8_ADD || op == DF_F8_SUB ||
            op == DF_F8_MUL || op == DF_F8_DIV);
}

/* Hash-consing wire interning -> automatic Common Subexpression Elimination! */
static int16_t
df_intern(DfGraph *g, DfOp op, uint8_t subop, int16_t a, int16_t b, uint64_t imm64)
{
    for (int i = 0; i < g->nnodes; i++)
    {
        DfNode *n = &g->nodes[i];
        if (n->op == op && n->subop == subop && n->a == a && n->b == b && n->imm64 == imm64)
            return (int16_t) i;
    }
    if (g->nnodes >= DF_MAX_NODES)
        return -1;
    int16_t id = (int16_t) g->nnodes++;
    DfNode *n = &g->nodes[id];
    n->op = op;
    n->subop = subop;
    n->a = a;
    n->b = b;
    n->imm64 = imm64;
    n->imm64_hi = 0;
    n->reg = -1;
    n->emitted = false;
    n->is_fp = df_op_is_fp(op);
    return id;
}

static void
df_bind_wire(DfGraph *g, Datum *addr, int16_t node_id)
{
    for (int i = g->nwires - 1; i >= 0; i--)
    {
        if (g->wires[i].addr == addr)
        {
            g->wires[i].node_id = node_id;
            return;
        }
    }
    if (g->nwires < DF_MAX_WIRES)
    {
        g->wires[g->nwires].addr = addr;
        g->wires[g->nwires].node_id = node_id;
        g->nwires++;
    }
}

static int16_t
df_lookup_wire(const DfGraph *g, Datum *addr)
{
    for (int i = g->nwires - 1; i >= 0; i--)
        if (g->wires[i].addr == addr)
            return g->wires[i].node_id;
    return -1;
}

/* Compute fixed-width leading prefix layout from TupleDesc */
static bool
df_load_tupledesc(DfGraph *g, TupleDesc desc)
{
    if (!desc)
        return false;
    int limit = desc->natts < DF_MAX_COLS ? desc->natts : DF_MAX_COLS;
    int off = 0;
    int prefix = 0;
    for (int i = 0; i < limit; i++)
    {
        Form_pg_attribute att = TupleDescAttr(desc, i);
        if (att->attisdropped || att->attlen <= 0 || !att->attbyval)
            break;
        if (att->attlen != 1 && att->attlen != 2 && att->attlen != 4 && att->attlen != 8)
            break;
        off = att_align_nominal(off, att->attalign);
        if (off > 16000)
            break;
        g->col_off[i] = (uint16_t) off;
        g->col_len[i] = (uint8_t) att->attlen;
        g->col_is_fp[i] = (att->atttypid == FLOAT8OID);
        off += att->attlen;
        prefix++;
    }
    g->fast_prefix = prefix;
    return prefix > 0;
}

/* Map hot built-in strict 2-arg OID to Dataflow op */
static bool
df_match_oid(Oid oid, DfOp *out_op, uint8_t *out_sub, bool *out_fp_chk)
{
    *out_sub = 0;
    switch (oid)
    {
        case F_INT4EQ: case F_DATE_EQ: *out_op = DF_I4_CMP; *out_sub = DCMP_EQ; return true;
        case F_INT4NE: case F_DATE_NE: *out_op = DF_I4_CMP; *out_sub = DCMP_NE; return true;
        case F_INT4LT: case F_DATE_LT: *out_op = DF_I4_CMP; *out_sub = DCMP_LT; return true;
        case F_INT4LE: case F_DATE_LE: *out_op = DF_I4_CMP; *out_sub = DCMP_LE; return true;
        case F_INT4GT: case F_DATE_GT: *out_op = DF_I4_CMP; *out_sub = DCMP_GT; return true;
        case F_INT4GE: case F_DATE_GE: *out_op = DF_I4_CMP; *out_sub = DCMP_GE; return true;
        case F_INT4PL:  *out_op = DF_I4_ADD; return true;
        case F_INT4MI:  *out_op = DF_I4_SUB; return true;
        case F_INT4MUL: *out_op = DF_I4_MUL; return true;

        case F_INT8EQ: case F_TIMESTAMP_EQ: *out_op = DF_I8_CMP; *out_sub = DCMP_EQ; return true;
        case F_INT8NE: case F_TIMESTAMP_NE: *out_op = DF_I8_CMP; *out_sub = DCMP_NE; return true;
        case F_INT8LT: case F_TIMESTAMP_LT: *out_op = DF_I8_CMP; *out_sub = DCMP_LT; return true;
        case F_INT8LE: case F_TIMESTAMP_LE: *out_op = DF_I8_CMP; *out_sub = DCMP_LE; return true;
        case F_INT8GT: case F_TIMESTAMP_GT: *out_op = DF_I8_CMP; *out_sub = DCMP_GT; return true;
        case F_INT8GE: case F_TIMESTAMP_GE: *out_op = DF_I8_CMP; *out_sub = DCMP_GE; return true;
        case F_INT8PL:  *out_op = DF_I8_ADD; return true;
        case F_INT8MI:  *out_op = DF_I8_SUB; return true;
        case F_INT8MUL: *out_op = DF_I8_MUL; return true;

        case F_INT48EQ: *out_op = DF_I48_CMP; *out_sub = DCMP_EQ; return true;
        case F_INT48LT: *out_op = DF_I48_CMP; *out_sub = DCMP_LT; return true;
        case F_INT48LE: *out_op = DF_I48_CMP; *out_sub = DCMP_LE; return true;
        case F_INT48GT: *out_op = DF_I48_CMP; *out_sub = DCMP_GT; return true;
        case F_INT48GE: *out_op = DF_I48_CMP; *out_sub = DCMP_GE; return true;

        case F_INT84EQ: *out_op = DF_I84_CMP; *out_sub = DCMP_EQ; return true;
        case F_INT84LT: *out_op = DF_I84_CMP; *out_sub = DCMP_LT; return true;
        case F_INT84LE: *out_op = DF_I84_CMP; *out_sub = DCMP_LE; return true;
        case F_INT84GT: *out_op = DF_I84_CMP; *out_sub = DCMP_GT; return true;
        case F_INT84GE: *out_op = DF_I84_CMP; *out_sub = DCMP_GE; return true;

        case F_FLOAT8EQ:  *out_op = DF_F8_CMP; *out_sub = DCMP_EQ; return true;
        case F_FLOAT8NE:  *out_op = DF_F8_CMP; *out_sub = DCMP_NE; return true;
        case F_FLOAT8LT:  *out_op = DF_F8_CMP; *out_sub = DCMP_LT; return true;
        case F_FLOAT8LE:  *out_op = DF_F8_CMP; *out_sub = DCMP_LE; return true;
        case F_FLOAT8GT:  *out_op = DF_F8_CMP; *out_sub = DCMP_GT; return true;
        case F_FLOAT8GE:  *out_op = DF_F8_CMP; *out_sub = DCMP_GE; return true;
        case F_FLOAT8PL:  *out_op = DF_F8_ADD; *out_fp_chk = true; return true;
        case F_FLOAT8MI:  *out_op = DF_F8_SUB; *out_fp_chk = true; return true;
        case F_FLOAT8MUL: *out_op = DF_F8_MUL; *out_fp_chk = true; return true;
        case F_FLOAT8DIV: *out_op = DF_F8_DIV; *out_fp_chk = true; return true;

        default:
            return false;
    }
}

/* Make sure constants feeding float8 ops are typed as DF_CONST_F64 */
static int16_t
df_promote_fp_const(DfGraph *g, int16_t nid)
{
    DfNode *n = &g->nodes[nid];
    if (n->op == DF_CONST_I64)
        return df_intern(g, DF_CONST_F64, 0, -1, -1, n->imm64);
    return nid;
}

/* ============================================================================
 * Pass 1: Lift PostgreSQL ExprEvalStep[] into Dataflow Netlist
 * ============================================================================ */
static bool
df_lift_expr(ExprState *state, DfGraph *g, bool *is_qual_out, bool *is_agg_out)
{
    int nsteps = state->steps_len;
    if (nsteps < 3 || nsteps > 256)
        return false;

    memset(g, 0, sizeof(*g));
    g->agg_setoff = -1;

    ExprEvalOp last_op = ExecEvalStepOp(state, &state->steps[nsteps - 1]);
    bool is_qual = (last_op == EEOP_DONE_RETURN);
    bool is_agg  = (last_op == EEOP_DONE_NO_RETURN);
    if (!is_qual && !is_agg)
        return false;

    int loop_end = nsteps - 1;
    if (is_qual)
    {
        /* ExecInitQual emits: ... EEOP_QUAL(jumpdone=N-1), EEOP_CONST(true), EEOP_DONE_RETURN */
        if (nsteps >= 4 &&
            ExecEvalStepOp(state, &state->steps[nsteps - 2]) == EEOP_CONST &&
            !state->steps[nsteps - 2].d.constval.isnull &&
            DatumGetBool(state->steps[nsteps - 2].d.constval.value) &&
            ExecEvalStepOp(state, &state->steps[nsteps - 3]) == EEOP_QUAL)
        {
            loop_end = nsteps - 2;
        }
        else if (ExecEvalStepOp(state, &state->steps[nsteps - 2]) == EEOP_QUAL)
        {
            loop_end = nsteps - 1;
        }
        else
            return false;
    }

    for (int i = 0; i < loop_end; i++)
    {
        ExprEvalStep *op = &state->steps[i];
        ExprEvalOp code = ExecEvalStepOp(state, op);

        switch (code)
        {
            case EEOP_SCAN_FETCHSOME:
            case EEOP_INNER_FETCHSOME:
            case EEOP_OUTER_FETCHSOME:
            {
                DfSlotSrc src = (code == EEOP_SCAN_FETCHSOME)  ? DF_SLOT_SCAN :
                                (code == EEOP_INNER_FETCHSOME) ? DF_SLOT_INNER :
                                                                 DF_SLOT_OUTER;
                if (g->slot_src != DF_SLOT_NONE && g->slot_src != src)
                    return false;
                if (!op->d.fetch.known_desc)
                    return false;
                g->slot_src = src;
                if (!df_load_tupledesc(g, op->d.fetch.known_desc))
                    return false;
                break;
            }

            case EEOP_SCAN_VAR:
            case EEOP_INNER_VAR:
            case EEOP_OUTER_VAR:
            {
                DfSlotSrc src = (code == EEOP_SCAN_VAR)  ? DF_SLOT_SCAN :
                                (code == EEOP_INNER_VAR) ? DF_SLOT_INNER :
                                                           DF_SLOT_OUTER;
                if (g->slot_src != src)
                    return false;
                int att = op->d.var.attnum; /* 0-based */
                if (att < 0 || att >= g->fast_prefix)
                    return false;
                if (att + 1 > g->max_attnum)
                    g->max_attnum = att + 1;

                DfOp col_op;
                if (g->col_is_fp[att])
                    col_op = DF_COL_F64;
                else if (g->col_len[att] == 4)
                    col_op = DF_COL_I32;
                else if (g->col_len[att] == 8)
                    col_op = DF_COL_I64;
                else if (g->col_len[att] == 2)
                    col_op = DF_COL_I16;
                else
                    col_op = DF_COL_I8;

                int16_t nid = df_intern(g, col_op, g->col_len[att],
                                        (int16_t) att, (int16_t) g->col_off[att], 0);
                if (nid < 0)
                    return false;
                df_bind_wire(g, op->resvalue, nid);
                break;
            }

            case EEOP_CONST:
            {
                if (op->d.constval.isnull)
                    return false;
                int16_t nid = df_intern(g, DF_CONST_I64, 0, -1, -1,
                                        (uint64_t) op->d.constval.value);
                if (nid < 0)
                    return false;
                df_bind_wire(g, op->resvalue, nid);
                break;
            }

            case EEOP_FUNCEXPR_STRICT_2:
            {
                if (!op->d.func.finfo)
                    return false;
                DfOp dop;
                uint8_t dsub;
                if (!df_match_oid(op->d.func.finfo->fn_oid, &dop, &dsub, &g->uses_fp_check))
                    return false;
                FunctionCallInfo fc = op->d.func.fcinfo_data;
                bool is_fp_op = (dop == DF_F8_ADD || dop == DF_F8_SUB ||
                                 dop == DF_F8_MUL || dop == DF_F8_DIV || dop == DF_F8_CMP);
                int16_t lhs = df_lookup_wire(g, &fc->args[0].value);
                if (lhs < 0)
                {
                    /* PostgreSQL folds direct Const arguments into fc->args[] at ExecInitExpr */
                    if (fc->args[0].isnull)
                        return false;
                    lhs = df_intern(g, is_fp_op ? DF_CONST_F64 : DF_CONST_I64, 0, -1, -1,
                                    (uint64_t) fc->args[0].value);
                }
                int16_t rhs = df_lookup_wire(g, &fc->args[1].value);
                if (rhs < 0)
                {
                    if (fc->args[1].isnull)
                        return false;
                    rhs = df_intern(g, is_fp_op ? DF_CONST_F64 : DF_CONST_I64, 0, -1, -1,
                                    (uint64_t) fc->args[1].value);
                }
                if (lhs < 0 || rhs < 0)
                    return false;
                if (is_fp_op)
                {
                    lhs = df_promote_fp_const(g, lhs);
                    rhs = df_promote_fp_const(g, rhs);
                    if (lhs < 0 || rhs < 0)
                        return false;
                    if (!g->nodes[lhs].is_fp || !g->nodes[rhs].is_fp)
                        return false;
                }
                int16_t nid = df_intern(g, dop, dsub, lhs, rhs, 0);
                if (nid < 0)
                    return false;
                df_bind_wire(g, op->resvalue, nid);
                break;
            }

            case EEOP_QUAL:
            {
                if (!is_qual || op->d.qualexpr.jumpdone != nsteps - 1)
                    return false;
                int16_t cond_id = df_lookup_wire(g, op->resvalue);
                if (cond_id < 0)
                    return false;
                DfOp cop = g->nodes[cond_id].op;
                if (cop != DF_I4_CMP && cop != DF_I8_CMP &&
                    cop != DF_I48_CMP && cop != DF_I84_CMP && cop != DF_F8_CMP)
                    return false;
                if (g->nquals >= DF_MAX_QUALS)
                    return false;
                g->quals[g->nquals++] = cond_id;
                break;
            }

            case EEOP_AGG_PLAIN_PERGROUP_NULLCHECK:
            {
                if (!is_agg)
                    return false;
                int so = op->d.agg_plain_pergroup_nullcheck.setoff;
                if (g->agg_setoff >= 0 && g->agg_setoff != so)
                    return false;
                g->agg_setoff = so;
                break;
            }

            case EEOP_AGG_STRICT_INPUT_CHECK_ARGS_1:
            case EEOP_AGG_STRICT_INPUT_CHECK_ARGS:
            case EEOP_AGG_STRICT_INPUT_CHECK_NULLS:
            {
                /* Safe to elide on fast path because !HEAP_HASNULL guarantees non-NULL */
                if (!is_agg)
                    return false;
                break;
            }

            case EEOP_AGG_PLAIN_TRANS_STRICT_BYVAL:
            case EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYVAL:
            case EEOP_AGG_PLAIN_TRANS_BYVAL:
            case EEOP_AGG_PLAIN_TRANS_STRICT_BYREF:
            {
                if (!is_agg || g->naggs >= DF_MAX_AGGS)
                    return false;
                AggStatePerTrans pt = op->d.agg_trans.pertrans;
                if (!pt)
                    return false;
                int so = op->d.agg_trans.setoff;
                if (g->agg_setoff >= 0 && g->agg_setoff != so)
                    return false;
                g->agg_setoff = so;

                Oid oid = pt->transfn_oid;
                DfAggItem *ai = &g->aggs[g->naggs];
                memset(ai, 0, sizeof(*ai));
                ai->setoff = so;
                ai->transno = op->d.agg_trans.transno;
                ai->val_node = -1;
                ai->res_reg = -1;
                ai->aux_reg1 = -1;
                ai->aux_reg2 = -1;
                ai->arr_reg = -1;

                if (code == EEOP_AGG_PLAIN_TRANS_STRICT_BYVAL &&
                    (oid == F_INT8INC || oid == F_INT8INC_ANY))
                {
                    ai->kind = DAGG_INT8INC;
                }
                else if (code == EEOP_AGG_PLAIN_TRANS_BYVAL && oid == F_INT4_SUM)
                {
                    int16_t vn = df_lookup_wire(g, &pt->transfn_fcinfo->args[1].value);
                    if (vn < 0 || g->nodes[vn].is_fp)
                        return false;
                    ai->kind = DAGG_INT4_SUM;
                    ai->val_node = vn;
                }
                else if (code == EEOP_AGG_PLAIN_TRANS_INIT_STRICT_BYVAL && oid == F_FLOAT8PL)
                {
                    int16_t vn = df_lookup_wire(g, &pt->transfn_fcinfo->args[1].value);
                    if (vn < 0)
                        return false;
                    vn = df_promote_fp_const(g, vn);
                    if (vn < 0 || !g->nodes[vn].is_fp)
                        return false;
                    ai->kind = DAGG_FLOAT8_SUM;
                    ai->val_node = vn;
                    g->uses_fp_check = true;
                }
                else if (code == EEOP_AGG_PLAIN_TRANS_STRICT_BYREF && oid == F_FLOAT8_ACCUM)
                {
                    int16_t vn = df_lookup_wire(g, &pt->transfn_fcinfo->args[1].value);
                    if (vn < 0)
                        return false;
                    vn = df_promote_fp_const(g, vn);
                    if (vn < 0 || !g->nodes[vn].is_fp)
                        return false;
                    ai->kind = DAGG_FLOAT8_AVG;
                    ai->val_node = vn;
                    g->uses_fp_check = true;
                    g->uses_avg = true;
                }
                else
                    return false;

                g->naggs++;
                break;
            }

            default:
                return false;
        }
    }

    if (is_qual && (g->nquals == 0 || g->slot_src == DF_SLOT_NONE))
        return false;
    if (is_agg && (g->naggs == 0 || g->agg_setoff < 0))
        return false;
    /* COUNT(*) without any table columns still benefits from leaf fast path */
    if (is_agg && g->slot_src == DF_SLOT_NONE && g->max_attnum > 0)
        return false;

    *is_qual_out = is_qual;
    *is_agg_out  = is_agg;
    return true;
}

/* ============================================================================
 * Pass 1.5: FPGA LUT/MUX Range Fusion on Consecutive QUAL Predicates
 * Fuses `x >= lo AND x < hi` (or `<= hi`) on the same wire into DF_*_RANGE!
 * ============================================================================ */
static void
df_fuse_qual_ranges(DfGraph *g)
{
    int out = 0;
    for (int i = 0; i < g->nquals; i++)
    {
        if (i + 1 < g->nquals)
        {
            DfNode *q0 = &g->nodes[g->quals[i]];
            DfNode *q1 = &g->nodes[g->quals[i + 1]];

            /* Case 1: int4 / date range: x >= C_lo AND x < C_hi (or <= C_hi) */
            if (q0->op == DF_I4_CMP && q1->op == DF_I4_CMP &&
                q0->a == q1->a &&
                q0->subop == DCMP_GE &&
                (q1->subop == DCMP_LT || q1->subop == DCMP_LE) &&
                g->nodes[q0->b].op == DF_CONST_I64 &&
                g->nodes[q1->b].op == DF_CONST_I64)
            {
                int32_t lo = (int32_t) g->nodes[q0->b].imm64;
                int32_t hi = (int32_t) g->nodes[q1->b].imm64;
                if (hi > lo)
                {
                    uint32_t span = (uint32_t) hi - (uint32_t) lo;
                    uint8_t incl = (q1->subop == DCMP_LE) ? 1 : 0;
                    uint64_t packed = ((uint64_t)(uint32_t) lo) | ((uint64_t) span << 32);
                    int16_t rn = df_intern(g, DF_I4_RANGE, incl, q0->a, -1, packed);
                    if (rn >= 0)
                    {
                        g->quals[out++] = rn;
                        i++; /* consumed pair */
                        continue;
                    }
                }
            }

            /* Case 2: float8 range: d >= C_lo AND d <= C_hi (or < C_hi) -> branchless FCCMP! */
            if (q0->op == DF_F8_CMP && q1->op == DF_F8_CMP &&
                q0->a == q1->a &&
                q0->subop == DCMP_GE &&
                (q1->subop == DCMP_LE || q1->subop == DCMP_LT) &&
                g->nodes[q0->b].op == DF_CONST_F64 &&
                g->nodes[q1->b].op == DF_CONST_F64)
            {
                uint8_t incl = (q1->subop == DCMP_LE) ? 1 : 0;
                int16_t rn = df_intern(g, DF_F8_RANGE, incl, q0->a, -1, g->nodes[q0->b].imm64);
                if (rn >= 0)
                {
                    g->nodes[rn].imm64_hi = g->nodes[q1->b].imm64;
                    g->quals[out++] = rn;
                    i++;
                    continue;
                }
            }
        }
        g->quals[out++] = g->quals[i];
    }
    /* Deduplicate identical fused/raw quals so each root qual is evaluated once */
    int dedup = 0;
    for (int i = 0; i < out; i++)
    {
        bool seen = false;
        for (int j = 0; j < dedup; j++)
        {
            if (g->quals[j] == g->quals[i])
            {
                seen = true;
                break;
            }
        }
        if (!seen)
            g->quals[dedup++] = g->quals[i];
    }
    g->nquals = dedup;
}

typedef struct DfRegPool
{
    uint32_t gpr_free; /* bitmask of free regs in 6..13 */
    uint32_t fpr_free; /* bitmask of free regs in 0..7, 16..27 */
    bool     oom;
} DfRegPool;

static void
rp_init(DfRegPool *rp, uint32_t gpr_mask, uint32_t fpr_mask)
{
    rp->gpr_free = gpr_mask;
    rp->fpr_free = fpr_mask;
    rp->oom = false;
}

static int8_t
rp_alloc_gpr(DfRegPool *rp)
{
    if (rp->gpr_free == 0)
    {
        rp->oom = true;
        return 6;
    }
    int r = __builtin_ctz(rp->gpr_free);
    rp->gpr_free &= ~(1U << r);
    return (int8_t) r;
}

static int8_t
rp_alloc_fpr(DfRegPool *rp)
{
    if (rp->fpr_free == 0)
    {
        rp->oom = true;
        return 0;
    }
    int r = __builtin_ctz(rp->fpr_free);
    rp->fpr_free &= ~(1U << r);
    return (int8_t) r;
}

static void
rp_free_reg(DfRegPool *rp, bool is_fp, int8_t r)
{
    if (r < 0)
        return;
    if (is_fp)
        rp->fpr_free |= (1U << r);
    else
        rp->gpr_free |= (1U << r);
}

/* Compute remaining consumer counts for O(N) live-range register recycling */
static void
df_count_uses_rec(DfGraph *g, int16_t nid, bool visited[DF_MAX_NODES])
{
    if (nid < 0 || nid >= g->nnodes)
        return;
    g->nodes[nid].uses++;
    if (visited[nid])
        return;
    visited[nid] = true;
    DfNode *n = &g->nodes[nid];
    switch (n->op)
    {
        case DF_I4_ADD: case DF_I4_SUB: case DF_I4_MUL:
        case DF_I8_ADD: case DF_I8_SUB: case DF_I8_MUL:
        case DF_F8_ADD: case DF_F8_SUB: case DF_F8_MUL: case DF_F8_DIV:
        case DF_I4_CMP: case DF_I8_CMP: case DF_I48_CMP: case DF_I84_CMP: case DF_F8_CMP:
            df_count_uses_rec(g, n->a, visited);
            df_count_uses_rec(g, n->b, visited);
            break;
        case DF_I4_RANGE: case DF_F8_RANGE:
            df_count_uses_rec(g, n->a, visited);
            break;
        default:
            break;
    }
}

static void
df_compute_uses(DfGraph *g, bool is_qual)
{
    bool visited[DF_MAX_NODES];
    memset(visited, 0, sizeof(visited));
    for (int i = 0; i < g->nnodes; i++)
        g->nodes[i].uses = 0;
    if (is_qual)
    {
        for (int i = 0; i < g->nquals; i++)
            df_count_uses_rec(g, g->quals[i], visited);
    }
    else
    {
        for (int i = 0; i < g->naggs; i++)
            if (g->aggs[i].val_node >= 0)
                df_count_uses_rec(g, g->aggs[i].val_node, visited);
    }
}

static inline void
df_release_use(DfGraph *g, DfRegPool *rp, int16_t nid)
{
    if (nid < 0 || nid >= g->nnodes)
        return;
    DfNode *n = &g->nodes[nid];
    if (n->uses > 0)
    {
        n->uses--;
        if (n->uses == 0 && n->reg >= 0)
            rp_free_reg(rp, n->is_fp, n->reg);
    }
}

#if defined(__aarch64__) || defined(_M_ARM64)

/* ============================================================================
 * ARM64 Condition Codes & Bit-Exact Instruction Encoders
 * ============================================================================ */
#define COND_EQ 0x0
#define COND_NE 0x1
#define COND_HS 0x2  /* unsigned >= */
#define COND_LO 0x3  /* unsigned <  */
#define COND_MI 0x4
#define COND_PL 0x5
#define COND_VS 0x6  /* overflow / float unordered (NaN) */
#define COND_VC 0x7
#define COND_HI 0x8  /* unsigned >  */
#define COND_LS 0x9  /* unsigned <= */
#define COND_GE 0xA  /* signed >=   */
#define COND_LT 0xB  /* signed <    */
#define COND_GT 0xC  /* signed >    */
#define COND_LE 0xD  /* signed <=   */

#define DF_MAX_CODE_WORDS  512
#define DF_MAX_FIXUPS      128

typedef enum DfFixupKind
{
    FX_B26_FALLBACK = 0,
    FX_BCOND_FALLBACK,
    FX_CBZ64_FALLBACK,
    FX_CBNZ64_FALLBACK,
    FX_CBZ32_FALLBACK,
    FX_CBNZ32_FALLBACK,
    FX_BCOND_FAIL,
    FX_LIT_X,
    FX_LIT_D
} DfFixupKind;

typedef struct DfFixup
{
    uint16_t    word_idx;
    DfFixupKind kind;
    uint16_t    aux; /* cond for BCOND, literal index for FX_LIT_* */
} DfFixup;

typedef struct DfAsm
{
    uint32_t code[DF_MAX_CODE_WORDS];
    int      ncode;
    uint64_t lits[DF_MAX_LITERALS];
    int      nlits;
    DfFixup  fixups[DF_MAX_FIXUPS];
    int      nfixups;
    bool     overflow;
} DfAsm;

static inline void
a_emit(DfAsm *a, uint32_t insn)
{
    if (a->ncode < DF_MAX_CODE_WORDS)
        a->code[a->ncode++] = insn;
    else
        a->overflow = true;
}

static inline int
a_add_lit(DfAsm *a, uint64_t val)
{
    for (int i = 0; i < a->nlits; i++)
        if (a->lits[i] == val)
            return i;
    if (a->nlits >= DF_MAX_LITERALS)
    {
        a->overflow = true;
        return 0;
    }
    a->lits[a->nlits] = val;
    return a->nlits++;
}

static inline void
a_add_fixup(DfAsm *a, int word_idx, DfFixupKind kind, uint16_t aux)
{
    if (a->nfixups < DF_MAX_FIXUPS)
    {
        a->fixups[a->nfixups].word_idx = (uint16_t) word_idx;
        a->fixups[a->nfixups].kind = kind;
        a->fixups[a->nfixups].aux = aux;
        a->nfixups++;
    }
    else
        a->overflow = true;
}

/* Load/store helpers */
static inline void a_ldr_x(DfAsm *a, int rt, int rn, uint32_t off) { a_emit(a, 0xF9400000U | (((off >> 3) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_str_x(DfAsm *a, int rt, int rn, uint32_t off) { a_emit(a, 0xF9000000U | (((off >> 3) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldr_w(DfAsm *a, int rt, int rn, uint32_t off) { a_emit(a, 0xB9400000U | (((off >> 2) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldrh(DfAsm *a, int rt, int rn, uint32_t off)  { a_emit(a, 0x79400000U | (((off >> 1) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldrsh(DfAsm *a, int rt, int rn, uint32_t off) { a_emit(a, 0x79C00000U | (((off >> 1) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldrb(DfAsm *a, int rt, int rn, uint32_t off)  { a_emit(a, 0x39400000U | ((off & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldrsb(DfAsm *a, int rt, int rn, uint32_t off) { a_emit(a, 0x39C00000U | ((off & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_strb(DfAsm *a, int rt, int rn, uint32_t off)  { a_emit(a, 0x39000000U | ((off & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rt); }
static inline void a_ldr_d(DfAsm *a, int dt, int rn, uint32_t off) { a_emit(a, 0xFD400000U | (((off >> 3) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) dt); }
static inline void a_str_d(DfAsm *a, int dt, int rn, uint32_t off) { a_emit(a, 0xFD000000U | (((off >> 3) & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) dt); }

static inline void a_ldr_lit_x(DfAsm *a, int rt, uint64_t val)
{
    int lit = a_add_lit(a, val);
    a_add_fixup(a, a->ncode, FX_LIT_X, (uint16_t) lit);
    a_emit(a, 0x58000000U | (uint32_t) rt);
}

static inline void a_ldr_lit_d(DfAsm *a, int dt, uint64_t bits)
{
    int lit = a_add_lit(a, bits);
    a_add_fixup(a, a->ncode, FX_LIT_D, (uint16_t) lit);
    a_emit(a, 0x5C000000U | (uint32_t) dt);
}

static inline void a_movz_x(DfAsm *a, int rd, uint16_t imm16, int hw)
{
    a_emit(a, 0xD2800000U | ((uint32_t) hw << 21) | ((uint32_t) imm16 << 5) | (uint32_t) rd);
}

static inline void a_movz_w(DfAsm *a, int rd, uint16_t imm16)
{
    a_emit(a, 0x52800000U | ((uint32_t) imm16 << 5) | (uint32_t) rd);
}

static inline void a_load_imm64(DfAsm *a, int rd, uint64_t val)
{
    if (val <= 0xFFFFULL)
        a_movz_x(a, rd, (uint16_t) val, 0);
    else if ((val & ~0xFFFF000000000000ULL) == 0)
        a_movz_x(a, rd, (uint16_t)(val >> 48), 3);
    else
        a_ldr_lit_x(a, rd, val);
}

static inline void a_load_imm32(DfAsm *a, int rd, int32_t val)
{
    uint32_t u = (uint32_t) val;
    if (u <= 0xFFFFU)
        a_movz_w(a, rd, (uint16_t) u);
    else
        a_ldr_lit_x(a, rd, (uint64_t) u);
}

/* ALU & FP helpers */
static inline void a_add_x(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x8B000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_adds_w(DfAsm *a, int rd, int rn, int rm)     { a_emit(a, 0x2B000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_subs_w(DfAsm *a, int rd, int rn, int rm)     { a_emit(a, 0x6B000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_sub_w(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x4B000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_adds_x(DfAsm *a, int rd, int rn, int rm)     { a_emit(a, 0xAB000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_adds_x_imm(DfAsm *a, int rd, int rn, uint32_t imm12) { a_emit(a, 0xB1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_adds_x_sxtw(DfAsm *a, int rd, int rn, int rm){ a_emit(a, 0xAB20C000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_subs_x(DfAsm *a, int rd, int rn, int rm)     { a_emit(a, 0xEB000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_cmp_w(DfAsm *a, int rn, int rm)              { a_emit(a, 0x6B00001FU | ((uint32_t) rm << 16) | ((uint32_t) rn << 5)); }
static inline void a_cmp_w_imm(DfAsm *a, int rn, uint32_t imm12)  { a_emit(a, 0x7100001FU | ((imm12 & 0xFFFU) << 10) | ((uint32_t) rn << 5)); }
static inline void a_cmp_x(DfAsm *a, int rn, int rm)              { a_emit(a, 0xEB00001FU | ((uint32_t) rm << 16) | ((uint32_t) rn << 5)); }
static inline void a_cmp_x_sxtw(DfAsm *a, int rn, int rm)         { a_emit(a, 0xEB20C01FU | ((uint32_t) rm << 16) | ((uint32_t) rn << 5)); }
static inline void a_sxtw(DfAsm *a, int rd, int rn)               { a_emit(a, 0x93407C00U | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_smull(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x9B207C00U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_mul_x(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x9B007C00U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_smulh(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x9B407C00U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_asr63_x(DfAsm *a, int rd, int rn)            { a_emit(a, 0x937FFC00U | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_and_x(DfAsm *a, int rd, int rn, int rm)      { a_emit(a, 0x8A000000U | ((uint32_t) rm << 16) | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_and_w_7ff(DfAsm *a, int rd, int rn)          { a_emit(a, 0x12002800U | ((uint32_t) rn << 5) | (uint32_t) rd); }
static inline void a_tst_w_1(DfAsm *a, int rn)                    { a_emit(a, 0x7200001FU | ((uint32_t) rn << 5)); }
static inline void a_tst_w_3(DfAsm *a, int rn)                    { a_emit(a, 0x7200041FU | ((uint32_t) rn << 5)); }
static inline void a_fadd_d(DfAsm *a, int dd, int dn, int dm)     { a_emit(a, 0x1E602800U | ((uint32_t) dm << 16) | ((uint32_t) dn << 5) | (uint32_t) dd); }
static inline void a_fsub_d(DfAsm *a, int dd, int dn, int dm)     { a_emit(a, 0x1E603800U | ((uint32_t) dm << 16) | ((uint32_t) dn << 5) | (uint32_t) dd); }
static inline void a_fmul_d(DfAsm *a, int dd, int dn, int dm)     { a_emit(a, 0x1E600800U | ((uint32_t) dm << 16) | ((uint32_t) dn << 5) | (uint32_t) dd); }
static inline void a_fdiv_d(DfAsm *a, int dd, int dn, int dm)     { a_emit(a, 0x1E601800U | ((uint32_t) dm << 16) | ((uint32_t) dn << 5) | (uint32_t) dd); }
static inline void a_fcmp_d(DfAsm *a, int dn, int dm)             { a_emit(a, 0x1E602000U | ((uint32_t) dm << 16) | ((uint32_t) dn << 5)); }
static inline void a_fcmp_d_zero(DfAsm *a, int dn)                { a_emit(a, 0x1E602008U | ((uint32_t) dn << 5)); }
static inline void a_fccmp_d(DfAsm *a, int dn, int dm, int nzcv, int cond) { a_emit(a, 0x1E600400U | ((uint32_t) dm << 16) | ((uint32_t) cond << 12) | ((uint32_t) dn << 5) | ((uint32_t) nzcv & 0xFU)); }
static inline void a_fmov_x_d(DfAsm *a, int xd, int dn)           { a_emit(a, 0x9E660000U | ((uint32_t) dn << 5) | (uint32_t) xd); }
static inline void a_ret(DfAsm *a)                                { a_emit(a, 0xD65F03C0U); }

/* Branch-to-fixup helpers */
static inline void a_bcond_fallback(DfAsm *a, int cond) { a_add_fixup(a, a->ncode, FX_BCOND_FALLBACK, (uint16_t) cond); a_emit(a, 0x54000000U | (uint32_t) cond); }
static inline void a_cbz_x_fallback(DfAsm *a, int rn)   { a_add_fixup(a, a->ncode, FX_CBZ64_FALLBACK, 0); a_emit(a, 0xB4000000U | (uint32_t) rn); }
static inline void a_cbnz_w_fallback(DfAsm *a, int rn)  { a_add_fixup(a, a->ncode, FX_CBNZ32_FALLBACK, 0); a_emit(a, 0x35000000U | (uint32_t) rn); }
static inline void a_bcond_fail(DfAsm *a, int cond)     { a_add_fixup(a, a->ncode, FX_BCOND_FAIL, (uint16_t) cond); a_emit(a, 0x54000000U | (uint32_t) cond); }

/* ============================================================================
 * Dataflow Netlist IR
 * ============================================================================ */
/* ============================================================================
 * Register Pool (100% Caller-Saved -> ZERO Stack Frame / Spills!)
 *   x0=state, x1=econtext, x2=isNull (NEVER clobbered!)
 *   x3=tp, x4=pergroups_base (agg), x5=infmask (0x7FF0000000000000)
 *   x6..x13 = 8 GPR wire regs; x14, x15 = GPR scratch temps
 *   d0..d7, d16..d27 = 20 FP wire/acc regs; d28=1.0 (avg), d29..d31 = FP scratch
 * ============================================================================ */
#define REG_TP      3
#define REG_PG      4
#define REG_INFMASK 5
#define REG_TMP0    14
#define REG_TMP1    15

#define FREG_ONE    28
#define FREG_TMP0   29
#define FREG_TMP1   30
#define FREG_TMP2   31

/* Emit finite check on FP reg `dr`: if (bits & infmask) == infmask -> fallback! */
static void
emit_check_f8_finite(DfAsm *a, int dr)
{
    a_fmov_x_d(a, REG_TMP0, dr);
    a_and_x(a, REG_TMP0, REG_TMP0, REG_INFMASK);
    a_cmp_x(a, REG_TMP0, REG_INFMASK);
    a_bcond_fallback(a, COND_EQ);
}

/* Recursively emit a wire node on demand into its allocated register (CSE!) */
static int8_t
emit_wire(DfAsm *a, DfGraph *g, DfRegPool *rp, int16_t nid)
{
    DfNode *n = &g->nodes[nid];
    if (n->emitted)
        return n->reg;

    switch (n->op)
    {
        case DF_COL_I32:
            n->reg = rp_alloc_gpr(rp);
            a_ldr_w(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I64:
            n->reg = rp_alloc_gpr(rp);
            a_ldr_x(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_F64:
            n->reg = rp_alloc_fpr(rp);
            a_ldr_d(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I16:
            n->reg = rp_alloc_gpr(rp);
            a_ldrsh(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I8:
            n->reg = rp_alloc_gpr(rp);
            a_ldrsb(a, n->reg, REG_TP, (uint32_t) n->b);
            break;

        case DF_CONST_I64:
            n->reg = rp_alloc_gpr(rp);
            a_load_imm64(a, n->reg, n->imm64);
            break;
        case DF_CONST_F64:
            n->reg = rp_alloc_fpr(rp);
            a_ldr_lit_d(a, n->reg, n->imm64);
            break;

        case DF_I4_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_adds_w(a, n->reg, rl, rr);
            a_bcond_fallback(a, COND_VS);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I4_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_subs_w(a, n->reg, rl, rr);
            a_bcond_fallback(a, COND_VS);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I4_MUL:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_smull(a, n->reg, rl, rr);
            a_cmp_x_sxtw(a, n->reg, n->reg);
            a_bcond_fallback(a, COND_NE);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        case DF_I8_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_adds_x(a, n->reg, rl, rr);
            a_bcond_fallback(a, COND_VS);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I8_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_subs_x(a, n->reg, rl, rr);
            a_bcond_fallback(a, COND_VS);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I8_MUL:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            a_mul_x(a, n->reg, rl, rr);
            a_smulh(a, REG_TMP0, rl, rr);
            a_asr63_x(a, REG_TMP1, n->reg);
            a_cmp_x(a, REG_TMP0, REG_TMP1);
            a_bcond_fallback(a, COND_NE);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        case DF_F8_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            a_fadd_d(a, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            a_fsub_d(a, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_MUL:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            a_fmul_d(a, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            /* Underflow guard: if result == 0.0 and both inputs != 0.0 -> fallback */
            a_fcmp_d_zero(a, n->reg);
            int br_nz = a->ncode;
            a_emit(a, 0x54000000U | COND_NE); /* b.ne +skip */
            a_fcmp_d_zero(a, rl);
            int br_lz = a->ncode;
            a_emit(a, 0x54000000U | COND_EQ);
            a_fcmp_d_zero(a, rr);
            a_bcond_fallback(a, COND_NE);
            int skip_idx = a->ncode;
            a->code[br_nz] |= (uint32_t)((skip_idx - br_nz) & 0x7FFFF) << 5;
            a->code[br_lz] |= (uint32_t)((skip_idx - br_lz) & 0x7FFFF) << 5;
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_DIV:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            a_fcmp_d_zero(a, rr);
            a_bcond_fallback(a, COND_EQ);
            a_fdiv_d(a, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            /* Underflow guard: if result == 0.0 and lhs != 0.0 -> fallback */
            a_fcmp_d_zero(a, n->reg);
            int br_nz = a->ncode;
            a_emit(a, 0x54000000U | COND_NE);
            a_fcmp_d_zero(a, rl);
            a_bcond_fallback(a, COND_NE);
            int skip_idx = a->ncode;
            a->code[br_nz] |= (uint32_t)((skip_idx - br_nz) & 0x7FFFF) << 5;
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        default:
            rp->oom = true;
            return 0;
    }

    n->emitted = true;
    return n->reg;
}

/* Map DfCmp -> ARM64 branch condition that triggers when predicate FAILS */
static int
df_cmp_fail_cond(DfCmp c)
{
    switch (c)
    {
        case DCMP_EQ: return COND_NE;
        case DCMP_NE: return COND_EQ;
        case DCMP_LT: return COND_GE;
        case DCMP_LE: return COND_GT;
        case DCMP_GT: return COND_LE;
        case DCMP_GE: return COND_LT;
    }
    return COND_NE;
}

/* Emit upfront HeapTuple/BufferHeapTuple + !HEAP_HASNULL + tup_natts guard */
static void
emit_tuple_guard(DfAsm *a, const DfGraph *g)
{
    if (g->slot_src == DF_SLOT_NONE || g->max_attnum == 0)
        return;

    uint32_t slot_off = (g->slot_src == DF_SLOT_SCAN)  ? (uint32_t) offsetof(ExprContext, ecxt_scantuple) :
                        (g->slot_src == DF_SLOT_INNER) ? (uint32_t) offsetof(ExprContext, ecxt_innertuple) :
                                                         (uint32_t) offsetof(ExprContext, ecxt_outertuple);
    /* x3 = slot = econtext->ecxt_*tuple */
    a_ldr_x(a, REG_TP, 1, slot_off);
    a_cbz_x_fallback(a, REG_TP);

    /* Check slot->tts_ops == &TTSOpsBufferHeapTuple || == &TTSOpsHeapTuple */
    a_ldr_x(a, REG_TMP0, REG_TP, (uint32_t) offsetof(TupleTableSlot, tts_ops));
    a_ldr_lit_x(a, REG_TMP1, (uint64_t)(uintptr_t) &TTSOpsBufferHeapTuple);
    a_cmp_x(a, REG_TMP0, REG_TMP1);
    int br_ok = a->ncode;
    a_emit(a, 0x54000000U | COND_EQ); /* b.eq .ops_ok */
    a_ldr_lit_x(a, REG_TMP1, (uint64_t)(uintptr_t) &TTSOpsHeapTuple);
    a_cmp_x(a, REG_TMP0, REG_TMP1);
    a_bcond_fallback(a, COND_NE);
    int ops_ok = a->ncode;
    a->code[br_ok] |= (uint32_t)((ops_ok - br_ok) & 0x7FFFF) << 5;

    /* x3 = hslot->tuple; check != NULL */
    a_ldr_x(a, REG_TP, REG_TP, (uint32_t) offsetof(HeapTupleTableSlot, tuple));
    a_cbz_x_fallback(a, REG_TP);

    /* x3 = tup->t_data (HeapTupleHeader) */
    a_ldr_x(a, REG_TP, REG_TP, (uint32_t) offsetof(HeapTupleData, t_data));

    /* Check (tuphdr->t_infomask & HEAP_HASNULL) == 0 */
    a_ldrh(a, REG_TMP0, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_infomask));
    a_tst_w_1(a, REG_TMP0);
    a_bcond_fallback(a, COND_NE);

    /* Check (tuphdr->t_infomask2 & HEAP_NATTS_MASK) >= max_attnum */
    a_ldrh(a, REG_TMP0, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_infomask2));
    a_and_w_7ff(a, REG_TMP0, REG_TMP0);
    a_cmp_w_imm(a, REG_TMP0, (uint32_t) g->max_attnum);
    a_bcond_fallback(a, COND_LT);

    /* x3 = tp = (char *)tuphdr + tuphdr->t_hoff */
    a_ldrb(a, REG_TMP0, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_hoff));
    a_add_x(a, REG_TP, REG_TP, REG_TMP0);
}

/* ============================================================================
 * Pass 2A: Emit Leaf On-Demand Dataflow QUAL Function
 * ============================================================================ */
static void
emit_qual_fn(DfAsm *a, DfGraph *g, DfRegPool *rp)
{
    emit_tuple_guard(a, g);

    if (g->uses_fp_check)
        a_movz_x(a, REG_INFMASK, 0x7FF0, 3);

    for (int i = 0; i < g->nquals; i++)
    {
        DfNode *q = &g->nodes[g->quals[i]];
        switch (q->op)
        {
            case DF_I4_RANGE:
            {
                /* Unsigned wrap range trick: (uint32)(x - lo) < span (or <= span) */
                int8_t rx = emit_wire(a, g, rp, q->a);
                int32_t lo = (int32_t)(q->imm64 & 0xFFFFFFFFULL);
                uint32_t span = (uint32_t)(q->imm64 >> 32);
                a_load_imm32(a, REG_TMP0, lo);
                a_sub_w(a, REG_TMP0, rx, REG_TMP0);
                if (span <= 0xFFFU)
                    a_cmp_w_imm(a, REG_TMP0, span);
                else
                {
                    a_load_imm32(a, REG_TMP1, (int32_t) span);
                    a_cmp_w(a, REG_TMP0, REG_TMP1);
                }
                a_bcond_fail(a, q->subop ? COND_HI : COND_HS);
                df_release_use(g, rp, q->a);
                break;
            }
            case DF_F8_RANGE:
            {
                /* Branchless FCCMP float8 range: d >= lo AND d <= hi (or < hi) */
                int8_t dx = emit_wire(a, g, rp, q->a);
                a_ldr_lit_d(a, FREG_TMP0, q->imm64);
                a_ldr_lit_d(a, FREG_TMP1, q->imm64_hi);
                a_fcmp_d(a, dx, FREG_TMP0);
                a_bcond_fallback(a, COND_VS); /* NaN -> exact PG total order */
                /* If dx >= lo, compare dx vs hi; else set NZCV=0010 (C=1 -> GT & GE true!) */
                a_fccmp_d(a, dx, FREG_TMP1, 0x2, COND_GE);
                a_bcond_fail(a, q->subop ? COND_GT : COND_GE);
                df_release_use(g, rp, q->a);
                break;
            }
            case DF_I4_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                a_cmp_w(a, rl, rr);
                a_bcond_fail(a, df_cmp_fail_cond((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I8_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                a_cmp_x(a, rl, rr);
                a_bcond_fail(a, df_cmp_fail_cond((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I48_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                a_sxtw(a, REG_TMP0, rl);
                a_cmp_x(a, REG_TMP0, rr);
                a_bcond_fail(a, df_cmp_fail_cond((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I84_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                a_cmp_x_sxtw(a, rl, rr);
                a_bcond_fail(a, df_cmp_fail_cond((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_F8_CMP:
            {
                int8_t dl = emit_wire(a, g, rp, q->a);
                int8_t dr = emit_wire(a, g, rp, q->b);
                a_fcmp_d(a, dl, dr);
                a_bcond_fallback(a, COND_VS); /* NaN -> exact PG total order */
                a_bcond_fail(a, df_cmp_fail_cond((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            default:
                rp->oom = true;
                return;
        }
    }

    /* All predicates passed -> *isNull = false; return BoolGetDatum(true) */
    a_strb(a, 31, 2, 0);        /* strb wzr, [x2] */
    a_movz_x(a, 0, 1, 0);       /* mov x0, #1 */
    a_ret(a);

    /* Fail label: patch all FX_BCOND_FAIL to here! */
    int fail_idx = a->ncode;
    for (int i = 0; i < a->nfixups; i++)
    {
        if (a->fixups[i].kind == FX_BCOND_FAIL)
        {
            int delta = fail_idx - a->fixups[i].word_idx;
            a->code[a->fixups[i].word_idx] |= ((uint32_t)(delta & 0x7FFFF) << 5);
        }
    }
    a_strb(a, 31, 2, 0);        /* strb wzr, [x2] */
    a_movz_x(a, 0, 0, 0);       /* mov x0, #0 */
    a_ret(a);
}

/* ============================================================================
 * Pass 2B: Emit Leaf Transactional Dataflow AGG Function
 *   Phase 1: Guard slot + all_pergroups[setoff] + all pergroup init states
 *   Phase 2: Wire-routed CSE DAG compute + new accumulator values in regs
 *   Phase 3: Atomic commit to pergroup[0..K-1].transValue, return 0!
 * ============================================================================ */
static void
emit_agg_fn(DfAsm *a, DfGraph *g, DfRegPool *rp)
{
    /* Phase 1A: Tuple guard (loads x3 = tp) */
    emit_tuple_guard(a, g);

    /* Phase 1B: Load x4 = ((AggState*)state->parent)->all_pergroups[setoff] */
    a_ldr_x(a, REG_PG, 0, (uint32_t) offsetof(ExprState, parent));
    a_ldr_x(a, REG_PG, REG_PG, (uint32_t) offsetof(AggState, all_pergroups));
    a_ldr_x(a, REG_PG, REG_PG, (uint32_t)(g->agg_setoff * sizeof(AggStatePerGroup)));
    a_cbz_x_fallback(a, REG_PG);

    if (g->uses_fp_check)
        a_movz_x(a, REG_INFMASK, 0x7FF0, 3);
    if (g->uses_avg)
        a_ldr_lit_d(a, FREG_ONE, 0x3FF0000000000000ULL); /* 1.0 */

    /* Phase 1C: Verify EVERY aggregate's pergroup slot is initialized & non-NULL
     * BEFORE mutating anything -> 100% atomic fallback on row #1 of each group! */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC || ai->kind == DAGG_INT4_SUM)
        {
            a_ldrb(a, REG_TMP0, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            a_cbnz_w_fallback(a, REG_TMP0);
        }
        else if (ai->kind == DAGG_FLOAT8_SUM)
        {
            /* Load BOTH transValueIsNull (off 8) & noTransValue (off 9) in one LDRH! */
            a_ldrh(a, REG_TMP0, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            a_cbnz_w_fallback(a, REG_TMP0);
        }
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            a_ldrh(a, REG_TMP0, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            a_cbnz_w_fallback(a, REG_TMP0);
            ai->arr_reg = rp_alloc_gpr(rp);
            a_ldr_x(a, ai->arr_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            a_cbz_x_fallback(a, ai->arr_reg);
            /* Verify uncompressed 4-byte varlena ((vl_len_ & 3) == 0) */
            a_ldr_w(a, REG_TMP0, ai->arr_reg, 0);
            a_tst_w_3(a, REG_TMP0);
            a_bcond_fallback(a, COND_NE);
            /* Verify ndim == 1 (off 4) AND dataoffset == 0 (off 8) */
            a_ldr_w(a, REG_TMP0, ai->arr_reg, (uint32_t) offsetof(ArrayType, ndim));
            a_cmp_w_imm(a, REG_TMP0, 1);
            a_bcond_fallback(a, COND_NE);
            a_ldr_w(a, REG_TMP0, ai->arr_reg, (uint32_t) offsetof(ArrayType, dataoffset));
            a_cbnz_w_fallback(a, REG_TMP0);
        }
    }

    /* Phase 2: Compute all CSE wires + new accumulator values in registers (NO stores yet!) */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC)
        {
            ai->res_reg = rp_alloc_gpr(rp);
            a_ldr_x(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            a_adds_x_imm(a, ai->res_reg, ai->res_reg, 1);
            a_bcond_fallback(a, COND_VS);
        }
        else if (ai->kind == DAGG_INT4_SUM)
        {
            int8_t rv = emit_wire(a, g, rp, ai->val_node);
            ai->res_reg = rp_alloc_gpr(rp);
            a_ldr_x(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            a_adds_x_sxtw(a, ai->res_reg, ai->res_reg, rv);
            a_bcond_fallback(a, COND_VS);
            df_release_use(g, rp, ai->val_node);
        }
        else if (ai->kind == DAGG_FLOAT8_SUM)
        {
            int8_t dv = emit_wire(a, g, rp, ai->val_node);
            ai->res_reg = rp_alloc_fpr(rp);
            a_ldr_d(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            a_fadd_d(a, ai->res_reg, ai->res_reg, dv);
            emit_check_f8_finite(a, ai->res_reg);
            df_release_use(g, rp, ai->val_node);
        }
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            /* Exact PostgreSQL float8_accum Youngs-Cramer update on ArrayType float8[3] */
            int8_t dx = emit_wire(a, g, rp, ai->val_node);
            emit_check_f8_finite(a, dx);

            ai->res_reg  = rp_alloc_fpr(rp); /* N2 */
            ai->aux_reg1 = rp_alloc_fpr(rp); /* Sx2 */
            ai->aux_reg2 = rp_alloc_fpr(rp); /* Sxx2 */

            /* FREG_TMP0 = oldN = tv[0]; require oldN > 0.0 (first row handled by fallback) */
            a_ldr_d(a, FREG_TMP0, ai->arr_reg, 24);
            a_fcmp_d_zero(a, FREG_TMP0);
            a_bcond_fallback(a, COND_LE);

            a_ldr_d(a, ai->aux_reg1, ai->arr_reg, 32); /* old Sx */
            a_ldr_d(a, ai->aux_reg2, ai->arr_reg, 40); /* old Sxx */

            /* N2 = oldN + 1.0; Sx2 = Sx + x */
            a_fadd_d(a, ai->res_reg, FREG_TMP0, FREG_ONE);
            a_fadd_d(a, ai->aux_reg1, ai->aux_reg1, dx);
            emit_check_f8_finite(a, ai->aux_reg1);

            /* tmp = x * N2 - Sx2; denom = N2 * oldN; Sxx2 = Sxx + (tmp * tmp) / denom */
            a_fmul_d(a, FREG_TMP1, dx, ai->res_reg);
            a_fsub_d(a, FREG_TMP1, FREG_TMP1, ai->aux_reg1);
            a_fmul_d(a, FREG_TMP1, FREG_TMP1, FREG_TMP1);
            a_fmul_d(a, FREG_TMP2, ai->res_reg, FREG_TMP0);
            a_fdiv_d(a, FREG_TMP1, FREG_TMP1, FREG_TMP2);
            a_fadd_d(a, ai->aux_reg2, ai->aux_reg2, FREG_TMP1);
            emit_check_f8_finite(a, ai->aux_reg2);
            df_release_use(g, rp, ai->val_node);
        }
    }

    /* Phase 3: Atomic Commit — all guards & overflow checks passed! */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC || ai->kind == DAGG_INT4_SUM)
            a_str_x(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
        else if (ai->kind == DAGG_FLOAT8_SUM)
            a_str_d(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            a_str_d(a, ai->res_reg,  ai->arr_reg, 24);
            a_str_d(a, ai->aux_reg1, ai->arr_reg, 32);
            a_str_d(a, ai->aux_reg2, ai->arr_reg, 40);
        }
    }

    a_movz_x(a, 0, 0, 0);
    a_ret(a);
}

/* ============================================================================
 * Public Entry Point: Try Tier 2 Dataflow Compilation (~5–15 us)
 * ============================================================================ */
bool
cpjit_try_compile_dataflow(CpJitContext *ctx,
                           ExprState *state,
                           uint8_t *tier1_fallback)
{
    if (!tier1_fallback || !(ctx->base.flags & PGJIT_DEFORM))
        return false;

    DfGraph g;
    bool is_qual = false, is_agg = false;
    if (!df_lift_expr(state, &g, &is_qual, &is_agg))
        return false;

    if (is_qual)
        df_fuse_qual_ranges(&g);

    df_compute_uses(&g, is_qual);

    DfAsm a;
    memset(&a, 0, sizeof(a));
    DfRegPool rp;
    rp_init(&rp, 0x00003FC0U, 0x0FFF00FFU);

    if (is_qual)
        emit_qual_fn(&a, &g, &rp);
    else
        emit_agg_fn(&a, &g, &rp);

    if (a.overflow || rp.oom)
        return false;

    /* Append cold fallback trampoline at end of function if tier1_fallback
     * is ever out of B.cond ±1 MB range (always reachable via B26 or indirect br!) */
    int fb_tramp_idx = a.ncode;
    /* Trampoline: ldr x15, #lit_tier1; br x15  (works at ANY 64-bit distance!) */
    a_ldr_lit_x(&a, REG_TMP1, (uint64_t)(uintptr_t) tier1_fallback);
    int fb_lit = a.nlits - 1;      /* tier1_fallback is the last literal added */
    a_emit(&a, 0xD61F0000U | ((uint32_t) REG_TMP1 << 5)); /* br x15 */

    if (a.overflow)
        return false;

    /* Align literal pool to 8 bytes */
    if (a.ncode & 1)
        a_emit(&a, 0xD503201FU); /* NOP */
    int lit_base_word = a.ncode;
    ctx->tier2_fb_off = (size_t) lit_base_word + (size_t) fb_lit * 8;

    /* Patch all fallback and literal-pool fixups */
    for (int i = 0; i < a.nfixups; i++)
    {
        DfFixup *fx = &a.fixups[i];
        int w = fx->word_idx;
        switch (fx->kind)
        {
            case FX_B26_FALLBACK:
                a.code[w] |= (uint32_t)((fb_tramp_idx - w) & 0x03FFFFFF);
                break;
            case FX_BCOND_FALLBACK:
            case FX_CBZ64_FALLBACK:
            case FX_CBNZ64_FALLBACK:
            case FX_CBZ32_FALLBACK:
            case FX_CBNZ32_FALLBACK:
                a.code[w] |= (uint32_t)(((fb_tramp_idx - w) & 0x7FFFF) << 5);
                break;
            case FX_BCOND_FAIL:
                /* Already patched inside emit_qual_fn */
                break;
            case FX_LIT_X:
            case FX_LIT_D:
            {
                int target_word = lit_base_word + (int) fx->aux * 2;
                a.code[w] |= (uint32_t)(((target_word - w) & 0x7FFFF) << 5);
                break;
            }
        }
    }

    size_t code_bytes = (size_t) a.ncode * 4;
    size_t lit_bytes  = (size_t) a.nlits * 8;
    size_t total_bytes = code_bytes + lit_bytes;

    uint8_t *buf = cpjit_mem_alloc(&ctx->mem, total_bytes);
    if (!buf)
        return false;

    cpjit_mem_write_enable(buf, total_bytes);
    memcpy(buf, a.code, code_bytes);
    if (lit_bytes > 0)
        memcpy(buf + code_bytes, a.lits, lit_bytes);
    cpjit_mem_exec_enable(buf, total_bytes);

    state->evalfunc = (ExprStateEvalFunc) buf;
    state->evalfunc_private = ctx;
    ctx->tier2_installed = true;
    ctx->tier2_bytes = total_bytes;
    return true;
}
#elif defined(__x86_64__) || defined(_M_X64)
/* ============================================================================
 * x86-64 Condition Codes & Byte-Level Instruction Encoders (SysV)
 *
 * Calling convention: rdi = state, rsi = econtext, rdx = isNull, rax = Datum.
 * Only SysV caller-saved registers are touched (rax rcx rdx rsi rdi r8-r11)
 * so the emitted function needs no frame, no spills, and no register restore.
 *
 * Register roles:
 *   rdx (isNull) is pinned for the whole function and NEVER clobbered.
 *   rcx holds the raw tuple payload (tp) after emit_tuple_guard().
 *   rax is the general scratch; r10 is the literal/range-check scratch and
 *   is wire-allocatable (nothing needs it between guard and trampoline).
 *   rsi is pinned to the float8 inf-mask whenever the graph has FP.
 *   r8 holds the AggStatePerGroup base in aggregate graphs.
 *   Wire GPR pool: rdi, rsi, r8, r9, r10, r11 (minus rsi/r8 per graph).
 *
 * Cold-fallback contract: Tier 1 re-executes the whole expression, so the
 * trampoline must restore (state, econtext, isNull).  Guard-phase fallbacks
 * happen before any wire register is touched, but graphs that can *also*
 * fall back after the wire phase (overflow / finite / NaN / zero-div) set
 * stksave=true: the entry spilled rdi/rsi to [rsp]/[rsp+8] (16 bytes, red
 * zone is bypassed with an explicit sub) and the trampoline reloads them.
 * Pure-comparison graphs skip the spill and keep the zero-frame path.
 * ============================================================================ */
#define CC_O  0x0
#define CC_E  0x4
#define CC_NE 0x5
#define CC_B  0x2
#define CC_AE 0x3
#define CC_A  0x7
#define CC_BE 0x6
#define CC_P  0xA
#define CC_L  0xC
#define CC_GE 0xD
#define CC_LE 0xE
#define CC_G  0xF

#define OP_ADD 0
#define OP_AND 4
#define OP_SUB 5
#define OP_XOR 6
#define OP_CMP 7

#define DF_MAX_CODE_BYTES 4096
#define DF_MAX_FIXUPS     256

#define REG_TP    1              /* rcx: raw tuple payload pointer          */
#define REG_SCR1  0              /* rax: scratch (also the return register) */
#define REG_SCR2 10              /* r10: literal / range-check scratch      */
#define REG_PG    8              /* r8:  AggStatePerGroup base (agg graphs) */
#define REG_MASK  6              /* rsi: float8 inf-mask (uses_fp_check)    */

/* Call-argument registers (same numbers as the hardware encoding indices) */
#define ABI_STATE 7              /* rdi: ExprState *  */
#define ABI_ECTX  6              /* rsi: ExprContext * */
#define ABI_ISNULL 2             /* rdx: bool *isNull */

#define FREG_ONE 12              /* 1.0 for AVG (pinned) */
#define FREG_T0  13              /* FP scratch */
#define FREG_T1  14              /* FP scratch */

#define X86_FPR_POOL  0x00000FFFU    /* xmm0..xmm11 */

typedef enum DfXFixupKind
{
    FXJ_FALLBACK = 0,   /* rel32 -> cold fallback trampoline */
    FXJ_FAIL,           /* rel32 -> qual fail epilogue       */
    FXJ_LIT             /* disp32 -> literal pool word       */
} DfXFixupKind;

typedef struct DfFixup
{
    uint16_t     off;  /* byte offset of the displacement field */
    DfXFixupKind kind;
    uint16_t     aux;  /* literal index for FXJ_LIT */
} DfFixup;

typedef struct DfAsm
{
    uint8_t  code[DF_MAX_CODE_BYTES];
    int      ncode;
    uint64_t lits[DF_MAX_LITERALS];
    int      nlits;
    DfFixup  fixups[DF_MAX_FIXUPS];
    int      nfixups;
    int      fail_off;  /* byte offset of qual fail label (-1 if none) */
    bool     stksave;   /* entry spilled rdi/rsi for reloadable fallbacks */
    bool     overflow;
} DfAsm;

static inline void
x_put(DfAsm *a, const uint8_t *p, int n)
{
    if (a->ncode + n > DF_MAX_CODE_BYTES)
    {
        a->overflow = true;
        return;
    }
    memcpy(a->code + a->ncode, p, n);
    a->ncode += n;
}

static inline void
x_add_fixup(DfAsm *a, int off, DfXFixupKind kind, uint16_t aux)
{
    if (a->nfixups >= DF_MAX_FIXUPS)
    {
        a->overflow = true;
        return;
    }
    a->fixups[a->nfixups].off = (uint16_t) (off < 0 ? 0 : off);
    a->fixups[a->nfixups].kind = kind;
    a->fixups[a->nfixups].aux = aux;
    a->nfixups++;
}

static inline int
x_add_lit(DfAsm *a, uint64_t val)
{
    for (int i = 0; i < a->nlits; i++)
        if (a->lits[i] == val)
            return i;
    if (a->nlits >= DF_MAX_LITERALS)
    {
        a->overflow = true;
        return 0;
    }
    a->lits[a->nlits] = val;
    return a->nlits++;
}

static inline uint8_t x_rexb(int w, int r, int b) { return (uint8_t)(0x40 | (w << 3) | (r << 2) | b); }
static inline uint8_t x_modrm(int mod, int reg, int rm) { return (uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)); }

/* register-immediate ALU (83 /op ib, else 81 /op id, sign-extended imm32) */
static inline void
x_alu_ri(DfAsm *a, int op, int w, int rm, int32_t imm)
{
    uint8_t b[8];
    int n = 0;
    if (w || rm >= 8)
        b[n++] = x_rexb(w, 0, rm >= 8);
    if (imm >= -128 && imm <= 127)
    {
        b[n++] = 0x83;
        b[n++] = x_modrm(3, op, rm);
        b[n++] = (uint8_t) imm;
    }
    else
    {
        b[n++] = 0x81;
        b[n++] = x_modrm(3, op, rm);
        memcpy(b + n, &imm, 4);
        n += 4;
    }
    x_put(a, b, n);
}

/* MOV r/m, r (89): rm <- reg (mod=3); 32-bit form zero-extends */
static inline void
x_mov_rr(DfAsm *a, int w, int rm, int reg)
{
    uint8_t b[3];
    int n = 0;
    if (w || rm >= 8 || reg >= 8)
        b[n++] = x_rexb(w, reg >= 8, rm >= 8);
    b[n++] = 0x89;
    b[n++] = x_modrm(3, reg, rm);
    x_put(a, b, n);
}

/* legacy ALU / MOV-rr family, register-register: rm <- rm OP reg (mod=3) */
static inline void
x_alu_rr(DfAsm *a, int op, int w, int rm, int reg)
{
    uint8_t b[3];
    int high = (rm >= 8) || (reg >= 8);
    int n = 0;
    if (w || high)
        b[n++] = x_rexb(w, reg >= 8, rm >= 8);
    /* 0x01/0x09/... = 32-bit form; REX.W (w) selects the 64-bit form */
    b[n++] = (uint8_t)((op << 3) | 1);
    b[n++] = x_modrm(3, reg, rm);
    x_put(a, b, n);
}

/* TEST r/m, r (85 /r) */
static inline void
x_test_rr(DfAsm *a, int w, int rm, int reg)
{
    uint8_t b[3];
    int n = 0;
    if (w || rm >= 8 || reg >= 8)
        b[n++] = x_rexb(w, reg >= 8, rm >= 8);
    b[n++] = 0x85;
    b[n++] = x_modrm(3, reg, rm);
    x_put(a, b, n);
}

/* TEST r/m, imm (F6/F7 /0): use for varlena header bits & co */
static inline void
x_test_ri(DfAsm *a, int w, int rm, uint32_t imm)
{
    uint8_t b[7];
    int n = 0;
    if (w || rm >= 8)
        b[n++] = x_rexb(w, 0, rm >= 8);
    b[n++] = (uint8_t) (0xF6 + w);
    b[n++] = x_modrm(3, 0, rm);
    if (w)
    {
        memcpy(b + n, &imm, 4);
        n += 4;
    }
    else
        b[n++] = (uint8_t) imm;
    x_put(a, b, n);
}

/* reg <- imm32 (B8+r id, zero-extends) */
static inline void
x_mov_imm32(DfAsm *a, int rd, int32_t imm)
{
    uint8_t b[6];
    int n = 0;
    if (rd >= 8)
        b[n++] = x_rexb(0, 0, 1);
    b[n++] = (uint8_t)(0xB8 + (rd & 7));
    memcpy(b + n, &imm, 4);
    n += 4;
    x_put(a, b, n);
}

/* load immediate: short encodings for 32-bit / sign-extended imm32 values */
static inline void
x_load_imm64(DfAsm *a, int rd, uint64_t val)
{
    uint8_t b[10];
    int n = 0;
    if (val <= 0xFFFFFFFFULL)
    {
        if (rd >= 8)
            b[n++] = x_rexb(0, 0, 1);
        b[n++] = (uint8_t)(0xB8 + (rd & 7));
        uint32_t v = (uint32_t) val;
        memcpy(b + n, &v, 4);
        n += 4;
    }
    else if ((uint64_t)(int64_t)(int32_t) (uint32_t) val == val)
    {
        /* 0xFFFFFFFF80000000..0xFFFFFFFFFFFFFFFF: mov r/m64, imm32 */
        b[n++] = x_rexb(1, 0, rd >= 8);   /* REX.W required for 64-bit */
        b[n++] = 0xC7;
        b[n++] = x_modrm(3, 0, rd);
        int32_t v = (int32_t) (uint32_t) val;
        memcpy(b + n, &v, 4);
        n += 4;
    }
    else
    {
        /* movabs r64, imm64 */
        b[n++] = x_rexb(1, 0, rd >= 8);   /* REX.W required for 64-bit */
        b[n++] = (uint8_t)(0xB8 + (rd & 7));
        memcpy(b + n, &val, 8);
        n += 8;
    }
    x_put(a, b, n);
}

/* load reg <- [base + disp32] (8B /r); 32-bit zero-extends like ARM ldr_w */
static inline void
x_mov_rm(DfAsm *a, int w, int rd, int base, uint32_t disp)
{
    uint8_t b[7];
    int n = 0;
    if (w || rd >= 8 || base >= 8)
        b[n++] = x_rexb(w, rd >= 8, base >= 8);
    b[n++] = 0x8B;
    b[n++] = x_modrm(2, rd, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

/* store [base + disp32] <- reg (89 /r); rs is the rm-form source */
static inline void
x_mov_mr(DfAsm *a, int w, int base, uint32_t disp, int rs)
{
    uint8_t b[7];
    int n = 0;
    if (w || rs >= 8 || base >= 8)
        b[n++] = x_rexb(w, rs >= 8, base >= 8);
    b[n++] = 0x89;
    b[n++] = x_modrm(2, rs, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

/* ALU r/m64/r32 <- reg, memory form: [base+disp32] OP reg */
static inline void
x_alu_rm_r(DfAsm *a, int op, int w, int base, uint32_t disp, int rs)
{
    uint8_t b[7];
    int n = 0;
    if (w || rs >= 8 || base >= 8)
        b[n++] = x_rexb(w, rs >= 8, base >= 8);
    /* 0x01/0x09/... = 32-bit form; REX.W (w) selects the 64-bit form */
    b[n++] = (uint8_t)((op << 3) | 1);
    b[n++] = x_modrm(2, rs, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

/* movsxd r64 <- r32 (REX.W 63 /r mod=3) */
static inline void
x_movsxd(DfAsm *a, int rd, int rs)
{
    uint8_t b[3];
    int n = 0;
    /* MOVSXD always sign-extends a 32-bit source into a 64-bit destination,
     * so REX.W is mandatory even when both regs are in the low bank.
     * Without it, `movsxd eax,edi` is a plain 32-bit move that zeroes the
     * upper half of rax -- negative int4 inputs turn into positive 64-bit
     * values (off by 2^32). */
    b[n++] = x_rexb(1, rd >= 8, rs >= 8);
    b[n++] = 0x63;
    b[n++] = x_modrm(3, rd, rs);
    x_put(a, b, n);
}

/* imul r <- r/m (0F AF /r): two-operand form sets CF/OF on full-width overflow */
static inline void
x_imul_rr(DfAsm *a, int w, int rd, int rs)
{
    uint8_t b[4];
    int n = 0;
    if (w || rd >= 8 || rs >= 8)
        b[n++] = x_rexb(w, rd >= 8, rs >= 8);
    b[n++] = 0x0F;
    b[n++] = 0xAF;
    b[n++] = x_modrm(3, rd, rs);
    x_put(a, b, n);
}

/* zero/sign extending loads from [base + disp32] */
static inline void
x_zxld(DfAsm *a, int op2, int sw, int rd, int base, uint32_t disp)
{
    uint8_t b[8];
    int n = 0;
    int high = (rd >= 8) || (base >= 8);
    if (sw || high)
        b[n++] = x_rexb(sw, rd >= 8, base >= 8);
    b[n++] = 0x0F;
    b[n++] = (uint8_t) op2;
    b[n++] = x_modrm(2, rd, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

static inline void
x_movzx_rm8(DfAsm *a, int rd, int base, uint32_t disp)
{
    x_zxld(a, 0xB6, 0, rd, base, disp);
}
static inline void
x_movzx_rm16(DfAsm *a, int rd, int base, uint32_t disp)
{
    x_zxld(a, 0xB7, 0, rd, base, disp);
}
static inline void
x_movsx_rm8(DfAsm *a, int rd, int base, uint32_t disp)
{
    x_zxld(a, 0xBE, 1, rd, base, disp);
}
static inline void
x_movsx_rm16(DfAsm *a, int rd, int base, uint32_t disp)
{
    x_zxld(a, 0xBF, 1, rd, base, disp);
}

/* ---- SSE2 scalar double ---- */

/* addsd/subsd/mulsd/divsd xmm <- xmm (mod=3) with F2 mandatory prefix */
static inline void
x_sse_rr(DfAsm *a, int op2, int xd, int xs)
{
    uint8_t b[5];
    int n = 0;
    b[n++] = 0xF2;
    if (xd >= 8 || xs >= 8)
        b[n++] = (uint8_t)(0x40 | (xd >= 8 ? 4 : 0) | (xs >= 8 ? 1 : 0));
    b[n++] = 0x0F;
    b[n++] = (uint8_t) op2;
    b[n++] = x_modrm(3, xd, xs);
    x_put(a, b, n);
}

/* two-operand FP op with an internal copy when dst != src1 */
static inline void
x_fop(DfAsm *a, int op2, int xd, int s1, int s2)
{
    if (xd != s1)
        x_sse_rr(a, 0x10, xd, s1);      /* movsd xd, s1 */
    x_sse_rr(a, op2, xd, s2);
}

/* ucomisd op1, op2 (66 0F 2E /r): unordered sets ZF=PF=CF=1 */
static inline void
x_ucomisd_rr(DfAsm *a, int xd, int xs)
{
    uint8_t b[5];
    int n = 0;
    b[n++] = 0x66;
    if (xd >= 8 || xs >= 8)
        b[n++] = (uint8_t)(0x40 | (xd >= 8 ? 4 : 0) | (xs >= 8 ? 1 : 0));
    b[n++] = 0x0F;
    b[n++] = 0x2E;
    b[n++] = x_modrm(3, xd, xs);
    x_put(a, b, n);
}

static inline void
x_xorps(DfAsm *a, int xd)
{
    uint8_t b[4];
    int n = 0;
    if (xd >= 8)
        /* REX.R extends the reg field (both operands are xd).  Using REX.B
         * here produced `xorps xmm5,xmm13` instead of `xorps xmm13,xmm13`,
         * leaving the scratch register non-zero. */
        b[n++] = x_rexb(0, 1, 0);
    b[n++] = 0x0F;
    b[n++] = 0x57;
    b[n++] = x_modrm(3, xd, xd);
    x_put(a, b, n);
}

/* movsd xd <- [base + disp32] (F2 0F 10 /r, mod=2) */
static inline void
x_movsd_load(DfAsm *a, int xd, int base, uint32_t disp)
{
    uint8_t b[10];
    int n = 0;
    b[n++] = 0xF2;
    if (xd >= 8 || base >= 8)
        b[n++] = (uint8_t)(0x40 | (xd >= 8 ? 4 : 0) | (base >= 8 ? 1 : 0));
    b[n++] = 0x0F;
    b[n++] = 0x10;
    b[n++] = x_modrm(2, xd, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

/* movsd [base + disp32] <- xs (F2 0F 11 /r, mod=2) */
static inline void
x_movsd_store(DfAsm *a, int base, uint32_t disp, int xs)
{
    uint8_t b[10];
    int n = 0;
    b[n++] = 0xF2;
    if (xs >= 8 || base >= 8)
        b[n++] = (uint8_t)(0x40 | (xs >= 8 ? 4 : 0) | (base >= 8 ? 1 : 0));
    b[n++] = 0x0F;
    b[n++] = 0x11;
    b[n++] = x_modrm(2, xs, base & 7);
    memcpy(b + n, &disp, 4);
    n += 4;
    x_put(a, b, n);
}

/* movq r64 <- xmm (66 REX.W 0F 7E /r): bit-copy double bits for masking */
static inline void
x_movq_gpr_xmm(DfAsm *a, int gpr, int sx)
{
    uint8_t b[5];
    int n = 0;
    b[n++] = 0x66;
    if (gpr >= 8 || sx >= 8)
        b[n++] = x_rexb(1, sx >= 8, gpr >= 8);
    b[n++] = 0x0F;
    b[n++] = 0x7E;
    b[n++] = x_modrm(3, sx, gpr);
    x_put(a, b, n);
}

/* gpr <- *rip_disp32* (8B with mod=0 rm=101): literal pool pointer load */
static inline int
x_lit_gpr(DfAsm *a, int rd, uint16_t lit)
{
    uint8_t b[8];
    int n = 0;
    if (rd >= 8)
        b[n++] = x_rexb(1, rd >= 8, 0);
    b[n++] = 0x8B;
    b[n++] = x_modrm(0, rd, 5);
    int pos = a->ncode + n;
    uint32_t zero = 0;
    memcpy(b + n, &zero, 4);
    n += 4;
    x_put(a, b, n);
    if (a->overflow)
        return -1;
    x_add_fixup(a, pos, FXJ_LIT, lit);
    return pos;
}

/* xmm <- *rip_disp32* (F2 0F 10 /r, mod=0 rm=101): 64-bit double literal */
static inline int
x_lit_fpr(DfAsm *a, int xd, uint16_t lit)
{
    uint8_t b[10];
    int n = 0;
    b[n++] = 0xF2;
    if (xd >= 8)
        b[n++] = x_rexb(0, 1, 0);
    b[n++] = 0x0F;
    b[n++] = 0x10;
    b[n++] = (uint8_t)(0x05 | ((xd & 7) << 3));
    int pos = a->ncode + n;
    uint32_t zero = 0;
    memcpy(b + n, &zero, 4);
    n += 4;
    x_put(a, b, n);
    if (a->overflow)
        return -1;
    x_add_fixup(a, pos, FXJ_LIT, lit);
    return pos;
}

/* jmp *rip_disp32* (FF 25): absolute indirect through literal pool word */
static inline int
x_jmp_lit(DfAsm *a, uint16_t lit)
{
    const uint8_t op[2] = {0xFF, 0x25};
    uint8_t b[6];
    int pos;
    memcpy(b, op, 2);
    pos = a->ncode + 2;
    memset(b + 2, 0, 4);
    x_put(a, b, 6);
    if (a->overflow)
        return -1;
    x_add_fixup(a, pos, FXJ_LIT, lit);
    return pos;
}

/* jcc rel32: returns displacement-field byte offset, or -1 on overflow */
static inline int
x_jcc32(DfAsm *a, int cc)
{
    uint8_t b[6];
    b[0] = 0x0F;
    b[1] = (uint8_t)(0x80 + cc);
    memset(b + 2, 0, 4);
    int pos = a->ncode + 2;
    x_put(a, b, 6);
    if (a->overflow)
        return -1;
    return pos;
}

/* jcc rel8: returns displacement byte offset */
static inline int
x_jcc8(DfAsm *a, int cc)
{
    uint8_t b[2];
    b[0] = (uint8_t)(0x70 + cc);
    b[1] = 0;
    int pos = a->ncode + 1;
    x_put(a, b, 2);
    if (a->overflow)
        return -1;
    return pos;
}

static inline void
x_patch_rel8(DfAsm *a, int pos, int target_off)
{
    if (pos < 0 || pos + 1 >= DF_MAX_CODE_BYTES)
    {
        a->overflow = true;
        return;
    }
    int32_t d = target_off - (pos + 1);
    if (d < -128 || d > 127)
    {
        a->overflow = true;
        return;
    }
    a->code[pos] = (uint8_t) d;
}

static inline void
x_ret(DfAsm *a)
{
    const uint8_t b = 0xC3;
    x_put(a, &b, 1);
}

/* entry prologue/epilogue for reloadable-fallback graphs (spill rdi/rsi) */
static inline void
x_save_args(DfAsm *a)
{
    static const uint8_t sub16[] = {0x48, 0x83, 0xEC, 0x10};            /* sub rsp, 16 */
    static const uint8_t s1[]    = {0x48, 0x89, 0x3C, 0x24};            /* mov [rsp], rdi */
    static const uint8_t s2[]    = {0x48, 0x89, 0x74, 0x24, 0x08};      /* mov [rsp+8], rsi */
    x_put(a, sub16, 4);
    x_put(a, s1, 4);
    x_put(a, s2, 5);
}

static inline void
x_restore_sp(DfAsm *a)
{
    static const uint8_t b[] = {0x48, 0x83, 0xC4, 0x10};                /* add rsp, 16 */
    x_put(a, b, 4);
}

#define X86_FB(a, cc)   do { int p_ = x_jcc32((a), (cc)); if (p_ >= 0) x_add_fixup((a), p_, FXJ_FALLBACK, 0); } while (0)
#define X86_FAIL(a, cc) do { int p_ = x_jcc32((a), (cc)); if (p_ >= 0) x_add_fixup((a), p_, FXJ_FAIL, 0); } while (0)

/* Emit finite check on FP reg `dx`: if (bits & infmask) == infmask -> fallback! */
static void
emit_check_f8_finite(DfAsm *a, int dx)
{
    x_movq_gpr_xmm(a, REG_SCR1, dx);
    x_alu_rr(a, OP_AND, 1, REG_SCR1, REG_MASK);
    x_alu_rr(a, OP_CMP, 1, REG_SCR1, REG_MASK);
    X86_FB(a, CC_E);
}

/* Recursively emit a wire node on demand into its allocated register (CSE!) */
static int8_t
emit_wire(DfAsm *a, DfGraph *g, DfRegPool *rp, int16_t nid)
{
    DfNode *n = &g->nodes[nid];
    if (n->emitted)
        return n->reg;

    switch (n->op)
    {
        case DF_COL_I32:
            n->reg = rp_alloc_gpr(rp);
            x_mov_rm(a, 0, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I64:
            n->reg = rp_alloc_gpr(rp);
            x_mov_rm(a, 1, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_F64:
            n->reg = rp_alloc_fpr(rp);
            x_movsd_load(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I16:
            n->reg = rp_alloc_gpr(rp);
            x_movsx_rm16(a, n->reg, REG_TP, (uint32_t) n->b);
            break;
        case DF_COL_I8:
            n->reg = rp_alloc_gpr(rp);
            x_movsx_rm8(a, n->reg, REG_TP, (uint32_t) n->b);
            break;

        case DF_CONST_I64:
            n->reg = rp_alloc_gpr(rp);
            x_load_imm64(a, n->reg, n->imm64);
            break;
        case DF_CONST_F64:
            n->reg = rp_alloc_fpr(rp);
            x_lit_fpr(a, n->reg, (uint16_t) x_add_lit(a, n->imm64));
            break;

        case DF_I4_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 0, n->reg, rl);
            x_alu_rr(a, OP_ADD, 0, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I4_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 0, n->reg, rl);
            x_alu_rr(a, OP_SUB, 0, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I4_MUL:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 0, n->reg, rl);
            x_imul_rr(a, 0, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        case DF_I8_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 1, n->reg, rl);
            x_alu_rr(a, OP_ADD, 1, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I8_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 1, n->reg, rl);
            x_alu_rr(a, OP_SUB, 1, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_I8_MUL:
        {
            /* two-operand 64-bit imul sets OF iff the 128-bit product's high
             * half differs from the low 64 bits (same check as smulh+asr) */
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_gpr(rp);
            x_mov_rr(a, 1, n->reg, rl);
            x_imul_rr(a, 1, n->reg, rr);
            X86_FB(a, CC_O);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        case DF_F8_ADD:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            x_fop(a, 0x58, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_SUB:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            x_fop(a, 0x5C, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_MUL:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            x_fop(a, 0x59, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            /* Underflow guard: if result == 0.0 and both inputs != 0.0 -> fallback */
            x_xorps(a, FREG_T0);
            x_ucomisd_rr(a, FREG_T0, n->reg);
            int sk1 = x_jcc8(a, CC_NE);
            x_ucomisd_rr(a, FREG_T0, rl);
            int sk2 = x_jcc8(a, CC_E);
            x_ucomisd_rr(a, FREG_T0, rr);
            X86_FB(a, CC_NE);
            x_patch_rel8(a, sk1, a->ncode);
            x_patch_rel8(a, sk2, a->ncode);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }
        case DF_F8_DIV:
        {
            int8_t rl = emit_wire(a, g, rp, n->a);
            int8_t rr = emit_wire(a, g, rp, n->b);
            n->reg = rp_alloc_fpr(rp);
            x_xorps(a, FREG_T0);
            x_ucomisd_rr(a, FREG_T0, rr);
            X86_FB(a, CC_E);
            x_fop(a, 0x5E, n->reg, rl, rr);
            emit_check_f8_finite(a, n->reg);
            /* Underflow guard: if result == 0.0 and lhs != 0.0 -> fallback */
            x_xorps(a, FREG_T0);
            x_ucomisd_rr(a, FREG_T0, n->reg);
            int sk = x_jcc8(a, CC_NE);
            x_ucomisd_rr(a, FREG_T0, rl);
            X86_FB(a, CC_NE);
            x_patch_rel8(a, sk, a->ncode);
            df_release_use(g, rp, n->a);
            df_release_use(g, rp, n->b);
            break;
        }

        default:
            rp->oom = true;
            return 0;
    }

    n->emitted = true;
    return n->reg;
}

/* mov r10d, rx / sub imm / cmp imm / jcc fail — signed int32, full range */
static void
x_i4_range_fail(DfAsm *a, int8_t rx, int32_t lo, uint32_t span, bool inclusive)
{
    x_mov_rr(a, 0, REG_SCR2, rx);
    x_alu_ri(a, OP_SUB, 0, REG_SCR2, lo);
    x_alu_ri(a, OP_CMP, 0, REG_SCR2, (int32_t) span);
    X86_FAIL(a, inclusive ? CC_A : CC_AE);
}

/* Map DfCmp -> x86 CC that triggers when the predicate FAILS (signed int) */
static int
df_cmp_fail_cc(DfCmp c)
{
    switch (c)
    {
        case DCMP_EQ: return CC_NE;
        case DCMP_NE: return CC_E;
        case DCMP_LT: return CC_GE;
        case DCMP_LE: return CC_G;
        case DCMP_GT: return CC_LE;
        case DCMP_GE: return CC_L;
    }
    return CC_NE;
}

/* Map DfCmp -> x86 CC for FAIL after comparing (dl, dr) with ucomisd.
 * Unordered was already diverted to the fallback by the caller. */
static int
df_f8_fail_cc(DfCmp c)
{
    switch (c)
    {
        case DCMP_EQ: return CC_NE;     /* !equal            */
        case DCMP_NE: return CC_E;      /* equal             */
        case DCMP_LT: return CC_AE;     /* !(dl < dr)        */
        case DCMP_LE: return CC_A;      /* dl > dr           */
        case DCMP_GT: return CC_BE;     /* !(dl > dr)        */
        case DCMP_GE: return CC_B;      /* dl < dr           */
    }
    return CC_NE;
}

/* Emit upfront HeapTuple/BufferHeapTuple + !HEAP_HASNULL + tup_natts guard */
static void
emit_tuple_guard(DfAsm *a, const DfGraph *g)
{
    if (g->slot_src == DF_SLOT_NONE || g->max_attnum == 0)
        return;

    uint32_t slot_off = (g->slot_src == DF_SLOT_SCAN)  ? (uint32_t) offsetof(ExprContext, ecxt_scantuple) :
                        (g->slot_src == DF_SLOT_INNER) ? (uint32_t) offsetof(ExprContext, ecxt_innertuple) :
                                                         (uint32_t) offsetof(ExprContext, ecxt_outertuple);
    /* rax = slot = econtext->ecxt_*tuple */
    x_mov_rm(a, 1, REG_SCR1, ABI_ECTX, slot_off);
    x_test_rr(a, 1, REG_SCR1, REG_SCR1);
    X86_FB(a, CC_E);

    /* Check slot->tts_ops == &TTSOpsBufferHeapTuple || == &TTSOpsHeapTuple */
    x_lit_gpr(a, REG_SCR2, (uint16_t) x_add_lit(a, (uint64_t)(uintptr_t) &TTSOpsBufferHeapTuple));
    x_alu_rm_r(a, OP_CMP, 1, REG_SCR1, (uint32_t) offsetof(TupleTableSlot, tts_ops), REG_SCR2);
    int ok_disp = x_jcc8(a, CC_E);
    x_lit_gpr(a, REG_SCR2, (uint16_t) x_add_lit(a, (uint64_t)(uintptr_t) &TTSOpsHeapTuple));
    x_alu_rm_r(a, OP_CMP, 1, REG_SCR1, (uint32_t) offsetof(TupleTableSlot, tts_ops), REG_SCR2);
    X86_FB(a, CC_NE);
    x_patch_rel8(a, ok_disp, a->ncode);

    /* rax = hslot->tuple; check != NULL */
    x_mov_rm(a, 1, REG_SCR1, REG_SCR1, (uint32_t) offsetof(HeapTupleTableSlot, tuple));
    x_test_rr(a, 1, REG_SCR1, REG_SCR1);
    X86_FB(a, CC_E);

    /* rcx = tp: tup->t_data (HeapTupleHeader) */
    x_mov_rm(a, 1, REG_TP, REG_SCR1, (uint32_t) offsetof(HeapTupleData, t_data));

    /* Check (tuphdr->t_infomask & HEAP_HASNULL) == 0 */
    x_movzx_rm16(a, REG_SCR1, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_infomask));
    x_alu_ri(a, OP_AND, 0, REG_SCR1, HEAP_HASNULL);
    x_test_rr(a, 0, REG_SCR1, REG_SCR1);
    X86_FB(a, CC_NE);

    /* Check (tuphdr->t_infomask2 & HEAP_NATTS_MASK) >= max_attnum */
    x_movzx_rm16(a, REG_SCR1, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_infomask2));
    x_alu_ri(a, OP_AND, 0, REG_SCR1, 0x7FF);
    x_alu_ri(a, OP_CMP, 0, REG_SCR1, (int32_t) g->max_attnum);
    X86_FB(a, CC_L);

    /* rcx = tp = (char *)tuphdr + tuphdr->t_hoff */
    x_movzx_rm8(a, REG_SCR1, REG_TP, (uint32_t) offsetof(HeapTupleHeaderData, t_hoff));
    x_alu_rr(a, OP_ADD, 1, REG_TP, REG_SCR1);
}

/* ============================================================================
 * Pass 2A: Emit Leaf On-Demand Dataflow QUAL Function
 * ============================================================================ */
static void
emit_qual_fn(DfAsm *a, DfGraph *g, DfRegPool *rp)
{
    emit_tuple_guard(a, g);

    if (g->uses_fp_check)
        x_load_imm64(a, REG_MASK, 0x7FF0000000000000ULL);

    for (int i = 0; i < g->nquals; i++)
    {
        DfNode *q = &g->nodes[g->quals[i]];
        switch (q->op)
        {
            case DF_I4_RANGE:
            {
                /* Unsigned wrap range trick: (uint32)(x - lo) < span (or <= span) */
                int8_t rx = emit_wire(a, g, rp, q->a);
                int32_t lo = (int32_t)(q->imm64 & 0xFFFFFFFFULL);
                uint32_t span = (uint32_t)(q->imm64 >> 32);
                x_i4_range_fail(a, rx, lo, span, q->subop != 0);
                df_release_use(g, rp, q->a);
                break;
            }
            case DF_F8_RANGE:
            {
                /* x86 has no conditional compare; decompose into two ucomisd.
                 * NaN must funnel to the cold fallback (PG total order). */
                int8_t dx = emit_wire(a, g, rp, q->a);
                x_lit_fpr(a, FREG_T0, (uint16_t) x_add_lit(a, q->imm64));
                x_lit_fpr(a, FREG_T1, (uint16_t) x_add_lit(a, q->imm64_hi));
                x_ucomisd_rr(a, dx, FREG_T0);   /* dx vs lo */
                X86_FB(a, CC_P);                /* NaN -> exact PG total order */
                X86_FAIL(a, CC_B);              /* dx < lo */
                x_ucomisd_rr(a, FREG_T1, dx);   /* hi vs dx */
                X86_FAIL(a, q->subop ? CC_B : CC_BE);   /* incl: dx>hi; excl: dx>=hi */
                df_release_use(g, rp, q->a);
                break;
            }
            case DF_I4_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                x_alu_rr(a, OP_CMP, 0, rl, rr);
                X86_FAIL(a, df_cmp_fail_cc((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I8_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                x_alu_rr(a, OP_CMP, 1, rl, rr);
                X86_FAIL(a, df_cmp_fail_cc((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I48_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                x_movsxd(a, REG_SCR1, rl);
                x_alu_rr(a, OP_CMP, 1, REG_SCR1, rr);
                X86_FAIL(a, df_cmp_fail_cc((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_I84_CMP:
            {
                int8_t rl = emit_wire(a, g, rp, q->a);
                int8_t rr = emit_wire(a, g, rp, q->b);
                x_movsxd(a, REG_SCR1, rr);
                x_alu_rr(a, OP_CMP, 1, rl, REG_SCR1);
                X86_FAIL(a, df_cmp_fail_cc((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            case DF_F8_CMP:
            {
                int8_t dl = emit_wire(a, g, rp, q->a);
                int8_t dr = emit_wire(a, g, rp, q->b);
                x_ucomisd_rr(a, dl, dr);
                X86_FB(a, CC_P);                /* NaN -> exact PG total order */
                X86_FAIL(a, df_f8_fail_cc((DfCmp) q->subop));
                df_release_use(g, rp, q->a);
                df_release_use(g, rp, q->b);
                break;
            }
            default:
                rp->oom = true;
                return;
        }
    }

    /* All predicates passed -> *isNull = false; return BoolGetDatum(true) */
    {
        const uint8_t b[] = {0xC6, 0x02, 0x00};     /* mov byte [rdx], 0 */
        x_put(a, b, 3);
    }
    if (a->stksave)
        x_restore_sp(a);
    x_mov_imm32(a, REG_SCR1, 1);
    x_ret(a);

    /* Fail label: patch all FXJ_FAIL to here! */
    a->fail_off = a->ncode;
    {
        const uint8_t b[] = {0xC6, 0x02, 0x00};     /* mov byte [rdx], 0 */
        x_put(a, b, 3);
    }
    if (a->stksave)
        x_restore_sp(a);
    x_alu_rr(a, OP_XOR, 0, REG_SCR1, REG_SCR1);
    x_ret(a);
}

/* ============================================================================
 * Pass 2B: Emit Leaf Transactional Dataflow AGG Function
 *   Phase 1: Guard slot + all_pergroups[setoff] + all pergroup init states
 *   Phase 2: Wire-routed CSE DAG compute + new accumulator values in regs
 *   Phase 3: Atomic commit to pergroup[0..K-1].transValue, return 0!
 * ============================================================================ */
static void
emit_agg_fn(DfAsm *a, DfGraph *g, DfRegPool *rp)
{
    /* Phase 1A: Tuple guard (loads rcx = tp) */
    emit_tuple_guard(a, g);

    /* Phase 1B: Load r8 = ((AggState*)state->parent)->all_pergroups[setoff] */
    x_mov_rm(a, 1, REG_PG, ABI_STATE, (uint32_t) offsetof(ExprState, parent));
    x_mov_rm(a, 1, REG_PG, REG_PG, (uint32_t) offsetof(AggState, all_pergroups));
    x_mov_rm(a, 1, REG_PG, REG_PG, (uint32_t)(g->agg_setoff * sizeof(AggStatePerGroup)));
    x_test_rr(a, 1, REG_PG, REG_PG);
    X86_FB(a, CC_E);

    if (g->uses_fp_check)
        x_load_imm64(a, REG_MASK, 0x7FF0000000000000ULL);
    if (g->uses_avg)
        x_lit_fpr(a, FREG_ONE, (uint16_t) x_add_lit(a, 0x3FF0000000000000ULL));

    /* Phase 1C: Verify EVERY aggregate's pergroup slot is initialized & non-NULL
     * BEFORE mutating anything -> 100% atomic fallback on row #1 of each group! */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC || ai->kind == DAGG_INT4_SUM)
        {
            x_movzx_rm8(a, REG_SCR1, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            x_test_rr(a, 0, REG_SCR1, REG_SCR1);
            X86_FB(a, CC_NE);
        }
        else if (ai->kind == DAGG_FLOAT8_SUM)
        {
            /* Load BOTH transValueIsNull & noTransValue in one 16-bit load! */
            x_movzx_rm16(a, REG_SCR1, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            x_test_rr(a, 0, REG_SCR1, REG_SCR1);
            X86_FB(a, CC_NE);
        }
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            x_movzx_rm16(a, REG_SCR1, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValueIsNull));
            x_test_rr(a, 0, REG_SCR1, REG_SCR1);
            X86_FB(a, CC_NE);
            ai->arr_reg = rp_alloc_gpr(rp);
            x_mov_rm(a, 1, ai->arr_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            x_test_rr(a, 1, ai->arr_reg, ai->arr_reg);
            X86_FB(a, CC_E);
            /* Verify uncompressed 4-byte varlena ((vl_len_ & 3) == 0) */
            x_mov_rm(a, 0, REG_SCR1, ai->arr_reg, 0);
            x_test_ri(a, 0, REG_SCR1, 3);
            X86_FB(a, CC_NE);
            /* Verify ndim == 1 AND dataoffset == 0 */
            x_mov_rm(a, 0, REG_SCR1, ai->arr_reg, (uint32_t) offsetof(ArrayType, ndim));
            x_alu_ri(a, OP_CMP, 0, REG_SCR1, 1);
            X86_FB(a, CC_NE);
            x_mov_rm(a, 0, REG_SCR1, ai->arr_reg, (uint32_t) offsetof(ArrayType, dataoffset));
            x_test_rr(a, 0, REG_SCR1, REG_SCR1);
            X86_FB(a, CC_NE);
        }
    }

    /* Phase 2: Compute all CSE wires + new accumulator values in registers (NO stores yet!) */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC)
        {
            ai->res_reg = rp_alloc_gpr(rp);
            x_mov_rm(a, 1, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            x_alu_ri(a, OP_ADD, 1, ai->res_reg, 1);
            X86_FB(a, CC_O);
        }
        else if (ai->kind == DAGG_INT4_SUM)
        {
            int8_t rv = emit_wire(a, g, rp, ai->val_node);
            ai->res_reg = rp_alloc_gpr(rp);
            x_mov_rm(a, 1, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            x_movsxd(a, REG_SCR1, rv);
            x_alu_rr(a, OP_ADD, 1, ai->res_reg, REG_SCR1);
            X86_FB(a, CC_O);
            df_release_use(g, rp, ai->val_node);
        }
        else if (ai->kind == DAGG_FLOAT8_SUM)
        {
            int8_t dv = emit_wire(a, g, rp, ai->val_node);
            ai->res_reg = rp_alloc_fpr(rp);
            x_movsd_load(a, ai->res_reg, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue));
            x_sse_rr(a, 0x58, ai->res_reg, dv);
            emit_check_f8_finite(a, ai->res_reg);
            df_release_use(g, rp, ai->val_node);
        }
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            /* Exact PostgreSQL float8_accum Youngs-Cramer update on ArrayType float8[3] */
            int8_t dx = emit_wire(a, g, rp, ai->val_node);
            emit_check_f8_finite(a, dx);

            ai->res_reg  = rp_alloc_fpr(rp); /* N2 */
            ai->aux_reg1 = rp_alloc_fpr(rp); /* Sx2 */
            ai->aux_reg2 = rp_alloc_fpr(rp); /* Sxx2 */
            int8_t oldn = rp_alloc_fpr(rp);  /* old N (dies in the denom mul) */

            x_movsd_load(a, oldn, ai->arr_reg, 24);
            x_xorps(a, FREG_T0);
            /* jbe after `ucomisd oldN, 0` fires when oldN <= 0 (or NaN):
             * first row of each group must be handled by the interpreter. */
            x_ucomisd_rr(a, oldn, FREG_T0);
            X86_FB(a, CC_BE);                /* oldN <= 0.0 -> first row fallback */

            x_movsd_load(a, ai->aux_reg1, ai->arr_reg, 32); /* old Sx */
            x_movsd_load(a, ai->aux_reg2, ai->arr_reg, 40); /* old Sxx */

            x_fop(a, 0x58, ai->res_reg, oldn, FREG_ONE);    /* N2 = oldN + 1.0 */
            x_fop(a, 0x58, ai->aux_reg1, ai->aux_reg1, dx); /* Sx2 = Sx + x */
            emit_check_f8_finite(a, ai->aux_reg1);

            /* tmp = x * N2 - Sx2; denom = N2 * oldN; Sxx2 = Sxx + (tmp * tmp) / denom */
            x_fop(a, 0x59, FREG_T1, dx, ai->res_reg);
            x_fop(a, 0x5C, FREG_T1, FREG_T1, ai->aux_reg1);
            x_fop(a, 0x59, FREG_T1, FREG_T1, FREG_T1);
            x_fop(a, 0x59, oldn, oldn, ai->res_reg);        /* oldn reg now holds denom */
            x_fop(a, 0x5E, FREG_T1, FREG_T1, oldn);
            x_fop(a, 0x58, ai->aux_reg2, ai->aux_reg2, FREG_T1);
            emit_check_f8_finite(a, ai->aux_reg2);
            df_release_use(g, rp, ai->val_node);
        }
    }

    /* Phase 3: Atomic Commit — all guards & overflow checks passed! */
    for (int i = 0; i < g->naggs; i++)
    {
        DfAggItem *ai = &g->aggs[i];
        uint32_t pg_off = (uint32_t)(ai->transno * sizeof(AggStatePerGroupData));

        if (ai->kind == DAGG_INT8INC || ai->kind == DAGG_INT4_SUM)
            x_mov_mr(a, 1, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue), ai->res_reg);
        else if (ai->kind == DAGG_FLOAT8_SUM)
            x_movsd_store(a, REG_PG, pg_off + (uint32_t) offsetof(AggStatePerGroupData, transValue), ai->res_reg);
        else if (ai->kind == DAGG_FLOAT8_AVG)
        {
            x_movsd_store(a, ai->arr_reg, 24, ai->res_reg);
            x_movsd_store(a, ai->arr_reg, 32, ai->aux_reg1);
            x_movsd_store(a, ai->arr_reg, 40, ai->aux_reg2);
        }
    }

    if (a->stksave)
        x_restore_sp(a);
    x_alu_rr(a, OP_XOR, 0, REG_SCR1, REG_SCR1);
    x_ret(a);
}

/* ============================================================================
 * Pass 1.9: detect graphs whose guards can fire after the argument registers
 * have been recycled (overflow / finite / NaN / zero-div / any aggregate row).
 * Those need the 16-byte entry spill of rdi/rsi so the cold trampoline can
 * restore (state, econtext) for the Tier 1 fallback.
 * ============================================================================ */
static bool
df_walk_spill(DfGraph *g, int16_t nid, bool visited[DF_MAX_NODES])
{
    if (nid < 0 || nid >= g->nnodes || visited[nid])
        return false;
    visited[nid] = true;
    DfNode *n = &g->nodes[nid];
    switch (n->op)
    {
        case DF_I4_ADD: case DF_I4_SUB: case DF_I4_MUL:
        case DF_I8_ADD: case DF_I8_SUB: case DF_I8_MUL:
        case DF_F8_ADD: case DF_F8_SUB: case DF_F8_MUL: case DF_F8_DIV:
        case DF_F8_CMP:
        case DF_F8_RANGE:
            return true;
        case DF_I4_RANGE:
            return df_walk_spill(g, n->a, visited);
        case DF_I4_CMP: case DF_I8_CMP: case DF_I48_CMP: case DF_I84_CMP:
            return df_walk_spill(g, n->a, visited) || df_walk_spill(g, n->b, visited);
        default:
            return false;
    }
    return false;
}

static bool
df_graph_needs_arg_spill(DfGraph *g, bool is_qual)
{
    bool visited[DF_MAX_NODES];

    /* Aggregates always have at least one overflow / init guard after phase 1 */
    if (!is_qual)
        return true;

    memset(visited, 0, sizeof(visited));
    for (int i = 0; i < g->nquals; i++)
        if (df_walk_spill(g, g->quals[i], visited))
            return true;
    return false;
}

/* ============================================================================
 * Public Entry Point: Try Tier 2 Dataflow Compilation (~5–15 us)
 * ============================================================================ */
bool
cpjit_try_compile_dataflow(CpJitContext *ctx,
                           ExprState *state,
                           uint8_t *tier1_fallback)
{
    if (!tier1_fallback || !(ctx->base.flags & PGJIT_DEFORM))
        return false;

    DfGraph g;
    bool is_qual = false, is_agg = false;
    if (!df_lift_expr(state, &g, &is_qual, &is_agg))
        return false;

    if (is_qual)
        df_fuse_qual_ranges(&g);

    bool stksave = df_graph_needs_arg_spill(&g, is_qual);

    df_compute_uses(&g, is_qual);

    DfAsm a;
    memset(&a, 0, sizeof(a));
    a.fail_off = -1;
    a.stksave = stksave;
    DfRegPool rp;

    uint32_t gpr_mask = 0x00000FC0U;                /* rdi, rsi, r8, r9, r10, r11 */
    if (g.uses_fp_check)
        gpr_mask &= ~(1U << REG_MASK);              /* rsi pinned to inf-mask  */
    if (!is_qual)
        gpr_mask &= ~(1U << REG_PG);                /* r8 pinned to pergroups  */
    rp_init(&rp, gpr_mask, X86_FPR_POOL);

    if (stksave)
        x_save_args(&a);

    if (is_qual)
        emit_qual_fn(&a, &g, &rp);
    else
        emit_agg_fn(&a, &g, &rp);

    if (a.overflow || rp.oom)
        return false;

    /* Append cold fallback trampoline: (optional arg reload), jmp via literal.
     * fb_tramp_off MUST be the start of the reload sequence (or the jmp when
     * there is nothing to reload), because every failure branch targets it.
     * If we pointed past the reload, the C fallback would run with the 16-byte
     * spill still on the stack and return to the saved rdi instead of the
     * caller's return address. */
    int fb_tramp_off = a.ncode;
    if (a.stksave)
    {
        static const uint8_t r1[] = {0x48, 0x8B, 0x3C, 0x24};           /* mov rdi, [rsp] */
        static const uint8_t r2[] = {0x48, 0x8B, 0x74, 0x24, 0x08};     /* mov rsi, [rsp+8] */
        x_put(&a, r1, 4);
        x_put(&a, r2, 5);
        x_restore_sp(&a);
    }
    int fb_lit = x_add_lit(&a, (uint64_t)(uintptr_t) tier1_fallback);
    x_jmp_lit(&a, (uint16_t) fb_lit);

    if (a.overflow)
        return false;

    /* Pad code so the literal pool sits 8-byte aligned */
    while (a.ncode & 7)
    {
        const uint8_t nop = 0x90;
        x_put(&a, &nop, 1);
    }
    if (a.overflow)
        return false;
    int lit_base_off = a.ncode;
    ctx->tier2_fb_off = (size_t) lit_base_off + (size_t) fb_lit * 8;

    /* Patch all fallback, fail and literal-pool fixups */
    for (int i = 0; i < a.nfixups; i++)
    {
        DfFixup *fx = &a.fixups[i];
        if (fx->off + 4 > (uint16_t) a.ncode)
            continue;
        int32_t rel;
        switch (fx->kind)
        {
            case FXJ_FALLBACK:
                rel = (int32_t)(fb_tramp_off - (fx->off + 4));
                break;
            case FXJ_FAIL:
                if (a.fail_off < 0)
                    continue;
                rel = (int32_t)(a.fail_off - (fx->off + 4));
                break;
            case FXJ_LIT:
                rel = (int32_t)(lit_base_off + (int) fx->aux * 8 - (fx->off + 4));
                break;
            default:
                continue;
        }
        memcpy(a.code + fx->off, &rel, 4);
    }

    size_t code_bytes = (size_t) a.ncode;
    size_t lit_bytes  = (size_t) a.nlits * 8;
    size_t total_bytes = code_bytes + lit_bytes;

    uint8_t *buf = cpjit_mem_alloc(&ctx->mem, total_bytes);
    if (!buf)
        return false;

    cpjit_mem_write_enable(buf, total_bytes);
    memcpy(buf, a.code, code_bytes);
    if (lit_bytes > 0)
        memcpy(buf + code_bytes, a.lits, lit_bytes);
    cpjit_mem_exec_enable(buf, total_bytes);

    state->evalfunc = (ExprStateEvalFunc) buf;
    state->evalfunc_private = ctx;
    ctx->tier2_installed = true;
    ctx->tier2_bytes = total_bytes;
    return true;
}

#else

bool
cpjit_try_compile_dataflow(CpJitContext *ctx,
                           ExprState *state,
                           uint8_t *tier1_fallback)
{
    (void) ctx;
    (void) state;
    (void) tier1_fallback;
    return false;
}

#endif
