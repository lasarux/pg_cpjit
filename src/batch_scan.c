/* ============================================================================
 * pg_cpjit — Tier 3: Page-Batch CustomScan + ARM64 NEON SIMD Engine
 *
 * Breaks PostgreSQL's tuple-at-a-time Volcano ceiling without forking PG:
 *   • Hooks `create_upper_paths_hook` (UPPERREL_GROUP_AGG) for single-table
 *     heap scans + filters + plain/grouped aggregates.
 *   • Scans whole 8 KB heap pages under one BUFFER_LOCK_SHARE, using
 *     `PageIsAllVisible(page)` on clean MVCC pages (and exact per-tuple
 *     `HeapTupleSatisfiesVisibility` on dirty pages).
 *   • Evaluates filter predicates and CSE aggregate DAGs column-vector-at-a-time
 *     inside L1 cache using explicit ARM64 NEON SIMD (`<arm_neon.h>`), with
 *     exact PostgreSQL integer overflow, float8 overflow/div0, NaN, and
 *     `HEAP_HASNULL` handling.
 * ============================================================================ */
#include "batch_scan.h"

#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/table.h"
#include "catalog/pg_aggregate.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_type_d.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/pathnodes.h"
#include "nodes/plannodes.h"
#include "optimizer/cost.h"
#include "optimizer/optimizer.h"
#include "optimizer/pathnode.h"
#include "optimizer/paths.h"
#include "optimizer/planner.h"
#include "optimizer/tlist.h"
#include "parser/parsetree.h"
#include "pgstat.h"
#include "storage/bufmgr.h"
#include "storage/bufpage.h"
#include "utils/builtins.h"
#include "utils/fmgroids.h"
#include "utils/guc.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "utils/selfuncs.h"
#include "utils/snapmgr.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define CPJIT_HAVE_NEON 1
static inline uint64x2_t neon_not_u64(uint64x2_t v)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(v)));
}
#else
#define CPJIT_HAVE_NEON 0
#endif

/* ============================================================================
 * Configuration & Limits
 * ============================================================================ */
#define CB_MAX_BATCH      384   /* > MaxHeapTuplesPerPage (~291 on 8 KB page) */
#define CB_MAX_COLS       64
#define CB_MAX_EXPR_NODES 64
#define CB_MAX_PREDS      24
#define CB_MAX_AGGS       16
#define CB_MAX_GRP_COLS   4
#define CB_INIT_HT_CAP    256

static bool cpjit_batch_scan_enabled = true;
static create_upper_paths_hook_type prev_create_upper_paths_hook = NULL;

/* ============================================================================
 * Compact Vectorized Expression DAG & Plan Structures
 * ============================================================================ */
typedef enum CbType
{
    CTY_I32 = 0,
    CTY_I64,
    CTY_F64
} CbType;

typedef enum CbOp
{
    COP_COL_I32 = 0,
    COP_COL_I64,
    COP_COL_F64,
    COP_CONST_I32,
    COP_CONST_I64,
    COP_CONST_F64,
    COP_I4_ADD,
    COP_I4_SUB,
    COP_I4_MUL,
    COP_I8_ADD,
    COP_I8_SUB,
    COP_I8_MUL,
    COP_F8_ADD,
    COP_F8_SUB,
    COP_F8_MUL,
    COP_F8_DIV
} CbOp;

typedef enum CbCmp
{
    CCMP_EQ = 0,
    CCMP_NE,
    CCMP_LT,
    CCMP_LE,
    CCMP_GT,
    CCMP_GE
} CbCmp;

typedef enum CbPredKind
{
    CPRED_I32_RANGE = 0,  /* lo <= col_i32 < hi (incl=0) or <= hi (incl=1) */
    CPRED_F64_RANGE,      /* lo <= col_f64 <= hi (incl=1) or < hi (incl=0) */
    CPRED_COL_I32_CONST,  /* col_i32 <cmp> imm_i32 */
    CPRED_COL_I32_COL,    /* col_i32 <cmp> col_i32 */
    CPRED_COL_F64_CONST,  /* col_f64 <cmp> imm_f64 */
    CPRED_EXPR_I32,       /* dag_node(lhs) <cmp> dag_node(rhs) */
    CPRED_EXPR_I64,
    CPRED_EXPR_I48,
    CPRED_EXPR_I84,
    CPRED_EXPR_F64
} CbPredKind;

typedef enum CbAggKind
{
    CAGG_COUNT_STAR = 0,
    CAGG_COUNT_EXPR,
    CAGG_SUM_I32,
    CAGG_SUM_F64,
    CAGG_AVG_F64,
    CAGG_MIN_I32,
    CAGG_MAX_I32,
    CAGG_MIN_F64,
    CAGG_MAX_F64
} CbAggKind;

typedef struct CbNode
{
    CbOp     op;
    CbType   ty;
    int16_t  a;       /* lhs node id or attnum (0-based) */
    int16_t  b;       /* rhs node id or byte offset */
    int64_t  imm_i64;
    double   imm_f64;
} CbNode;

typedef struct CbPred
{
    CbPredKind kind;
    CbCmp      cmp;
    bool       incl;
    int16_t    att_a;
    int16_t    att_b;
    uint16_t   off_a;
    uint16_t   off_b;
    int16_t    node_l;
    int16_t    node_r;
    uint64_t   dep_mask;  /* bitmask of pred_dag nodes needed by THIS predicate */
    int32_t    lo_i32;
    uint32_t   span_u32;
    double     lo_f64;
    double     hi_f64;
} CbPred;

typedef struct CbAggSpec
{
    CbAggKind kind;
    int16_t   out_col;  /* index in output tuple (0-based) */
    int16_t   val_node; /* node in agg_dag, or -1 for COUNT(*) */
} CbAggSpec;

typedef struct CbGrpColSpec
{
    int16_t  out_col;   /* index in output tuple (0-based) */
    int16_t  attnum;    /* 0-based table col */
    uint16_t col_off;
    CbType   ty;
} CbGrpColSpec;

typedef struct CbDag
{
    CbNode nodes[CB_MAX_EXPR_NODES];
    int    nnodes;
} CbDag;

typedef struct CbPlanSpec
{
    Oid          relid;
    Index        rti;
    int          fast_prefix;
    int          max_attnum; /* 1-based max col referenced */
    uint16_t     col_off[CB_MAX_COLS];
    uint8_t      col_len[CB_MAX_COLS];
    CbType       col_ty[CB_MAX_COLS];

    CbDag        pred_dag;
    CbPred       preds[CB_MAX_PREDS];
    int          npreds;

    CbDag        agg_dag;
    CbAggSpec    aggs[CB_MAX_AGGS];
    int          naggs;

    CbGrpColSpec grp_cols[CB_MAX_GRP_COLS];
    int          ngrp_cols;
    int          n_out_cols;
} CbPlanSpec;

/* Runtime aggregate accumulator per group */
typedef struct CbAggState
{
    int64_t i64_val;  /* COUNT, SUM_I32, AVG count, MIN/MAX_I32 */
    double  f64_val;  /* SUM_F64, AVG sum, MIN/MAX_F64 */
    bool    has_val;  /* false until first non-NULL input */
} CbAggState;

typedef struct CbGroupEntry
{
    bool       occupied;
    uint8_t    null_mask;  /* bit k = 1 if keys[k] IS NULL */
    uint64_t   hash;
    int64_t    keys[CB_MAX_GRP_COLS];
    CbAggState aggs[CB_MAX_AGGS];
} CbGroupEntry;

typedef struct CpBatchScanState
{
    CustomScanState      css;
    Oid                  relid;
    Relation             rel;
    BufferAccessStrategy bstrategy;
    CbPlanSpec           spec;

    /* Group hash table / plain group storage */
    CbGroupEntry        *ht;
    uint32_t             ht_cap;
    uint32_t             ht_count;
    uint32_t            *group_order; /* dense indices of occupied groups */
    uint32_t             group_order_cap;

    /* Execution cursor & EXPLAIN stats */
    bool                 executed;
    uint32_t             out_idx;
    uint64_t             stat_pages;
    uint64_t             stat_all_vis_pages;
    uint64_t             stat_fast_rows;
    uint64_t             stat_slow_rows;
} CpBatchScanState;

/* ============================================================================
 * DAG Interning (CSE) & AST Lifting (Planner & BeginCustomScan)
 * ============================================================================ */
static bool
cb_load_tupdesc(CbPlanSpec *sp, TupleDesc desc)
{
    if (!desc)
        return false;
    int limit = desc->natts < CB_MAX_COLS ? desc->natts : CB_MAX_COLS;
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
        if (off > 32000)
            break;
        sp->col_off[i] = (uint16_t) off;
        sp->col_len[i] = (uint8_t) att->attlen;
        if (att->atttypid == FLOAT8OID)
            sp->col_ty[i] = CTY_F64;
        else if (att->attlen == 8)
            sp->col_ty[i] = CTY_I64;
        else
            sp->col_ty[i] = CTY_I32;
        off += att->attlen;
        prefix++;
    }
    sp->fast_prefix = prefix;
    return prefix > 0;
}

static int16_t
cb_intern(CbDag *dag, CbOp op, CbType ty, int16_t a, int16_t b, int64_t imm_i64, double imm_f64)
{
    uint64_t fbits = 0;
    memcpy(&fbits, &imm_f64, 8);
    for (int i = 0; i < dag->nnodes; i++)
    {
        CbNode *n = &dag->nodes[i];
        uint64_t nbits = 0;
        memcpy(&nbits, &n->imm_f64, 8);
        if (n->op == op && n->ty == ty && n->a == a && n->b == b &&
            n->imm_i64 == imm_i64 && nbits == fbits)
            return (int16_t) i;
    }
    if (dag->nnodes >= CB_MAX_EXPR_NODES)
        return -1;
    int16_t id = (int16_t) dag->nnodes++;
    CbNode *n = &dag->nodes[id];
    n->op = op;
    n->ty = ty;
    n->a = a;
    n->b = b;
    n->imm_i64 = imm_i64;
    n->imm_f64 = imm_f64;
    return id;
}

static int16_t
cb_lift_expr(CbPlanSpec *sp, CbDag *dag, Expr *expr)
{
    if (!expr)
        return -1;

    if (IsA(expr, RelabelType))
        return cb_lift_expr(sp, dag, ((RelabelType *) expr)->arg);

    if (IsA(expr, Var))
    {
        Var *v = (Var *) expr;
        if ((Index) v->varno != sp->rti || v->varattno <= 0)
            return -1;
        int att = v->varattno - 1;
        if (att >= sp->fast_prefix)
            return -1;
        /* Only support 4-byte int/date and 8-byte int8/timestamp/float8 cleanly */
        if (sp->col_len[att] != 4 && sp->col_len[att] != 8)
            return -1;
        if (att + 1 > sp->max_attnum)
            sp->max_attnum = att + 1;
        CbOp op = (sp->col_ty[att] == CTY_F64) ? COP_COL_F64 :
                  (sp->col_ty[att] == CTY_I64) ? COP_COL_I64 : COP_COL_I32;
        return cb_intern(dag, op, sp->col_ty[att], (int16_t) att, (int16_t) sp->col_off[att], 0, 0.0);
    }

    if (IsA(expr, Const))
    {
        Const *c = (Const *) expr;
        if (c->constisnull)
            return -1;
        if (c->consttype == INT4OID || c->consttype == DATEOID)
        {
            int32_t v = DatumGetInt32(c->constvalue);
            return cb_intern(dag, COP_CONST_I32, CTY_I32, -1, -1, (int64_t) v, 0.0);
        }
        if (c->consttype == INT8OID || c->consttype == TIMESTAMPOID || c->consttype == TIMESTAMPTZOID)
        {
            int64_t v = DatumGetInt64(c->constvalue);
            return cb_intern(dag, COP_CONST_I64, CTY_I64, -1, -1, v, 0.0);
        }
        if (c->consttype == FLOAT8OID)
        {
            double v = DatumGetFloat8(c->constvalue);
            return cb_intern(dag, COP_CONST_F64, CTY_F64, -1, -1, 0, v);
        }
        return -1;
    }

    if (IsA(expr, OpExpr))
    {
        OpExpr *op = (OpExpr *) expr;
        if (list_length(op->args) != 2)
            return -1;
        Oid fn = op->opfuncid;
        if (!OidIsValid(fn))
            fn = get_opcode(op->opno);

        CbOp bop;
        CbType bty;
        switch (fn)
        {
            case F_INT4PL:    bop = COP_I4_ADD; bty = CTY_I32; break;
            case F_INT4MI:    bop = COP_I4_SUB; bty = CTY_I32; break;
            case F_INT4MUL:   bop = COP_I4_MUL; bty = CTY_I32; break;
            case F_INT8PL:    bop = COP_I8_ADD; bty = CTY_I64; break;
            case F_INT8MI:    bop = COP_I8_SUB; bty = CTY_I64; break;
            case F_INT8MUL:   bop = COP_I8_MUL; bty = CTY_I64; break;
            case F_FLOAT8PL:  bop = COP_F8_ADD; bty = CTY_F64; break;
            case F_FLOAT8MI:  bop = COP_F8_SUB; bty = CTY_F64; break;
            case F_FLOAT8MUL: bop = COP_F8_MUL; bty = CTY_F64; break;
            case F_FLOAT8DIV: bop = COP_F8_DIV; bty = CTY_F64; break;
            default:
                return -1;
        }
        int16_t lhs = cb_lift_expr(sp, dag, (Expr *) linitial(op->args));
        int16_t rhs = cb_lift_expr(sp, dag, (Expr *) lsecond(op->args));
        if (lhs < 0 || rhs < 0)
            return -1;
        if (dag->nodes[lhs].ty != bty || dag->nodes[rhs].ty != bty)
            return -1;
        return cb_intern(dag, bop, bty, lhs, rhs, 0, 0.0);
    }

    return -1;
}

static bool
cb_match_cmp_oid(Oid fn, CbPredKind *out_kind, CbCmp *out_cmp)
{
    switch (fn)
    {
        case F_INT4EQ: case F_DATE_EQ: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_EQ; return true;
        case F_INT4NE: case F_DATE_NE: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_NE; return true;
        case F_INT4LT: case F_DATE_LT: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_LT; return true;
        case F_INT4LE: case F_DATE_LE: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_LE; return true;
        case F_INT4GT: case F_DATE_GT: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_GT; return true;
        case F_INT4GE: case F_DATE_GE: *out_kind = CPRED_EXPR_I32; *out_cmp = CCMP_GE; return true;

        case F_INT8EQ: case F_TIMESTAMP_EQ: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_EQ; return true;
        case F_INT8NE: case F_TIMESTAMP_NE: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_NE; return true;
        case F_INT8LT: case F_TIMESTAMP_LT: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_LT; return true;
        case F_INT8LE: case F_TIMESTAMP_LE: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_LE; return true;
        case F_INT8GT: case F_TIMESTAMP_GT: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_GT; return true;
        case F_INT8GE: case F_TIMESTAMP_GE: *out_kind = CPRED_EXPR_I64; *out_cmp = CCMP_GE; return true;

        case F_INT48EQ: *out_kind = CPRED_EXPR_I48; *out_cmp = CCMP_EQ; return true;
        case F_INT48LT: *out_kind = CPRED_EXPR_I48; *out_cmp = CCMP_LT; return true;
        case F_INT48LE: *out_kind = CPRED_EXPR_I48; *out_cmp = CCMP_LE; return true;
        case F_INT48GT: *out_kind = CPRED_EXPR_I48; *out_cmp = CCMP_GT; return true;
        case F_INT48GE: *out_kind = CPRED_EXPR_I48; *out_cmp = CCMP_GE; return true;

        case F_INT84EQ: *out_kind = CPRED_EXPR_I84; *out_cmp = CCMP_EQ; return true;
        case F_INT84LT: *out_kind = CPRED_EXPR_I84; *out_cmp = CCMP_LT; return true;
        case F_INT84LE: *out_kind = CPRED_EXPR_I84; *out_cmp = CCMP_LE; return true;
        case F_INT84GT: *out_kind = CPRED_EXPR_I84; *out_cmp = CCMP_GT; return true;
        case F_INT84GE: *out_kind = CPRED_EXPR_I84; *out_cmp = CCMP_GE; return true;

        case F_FLOAT8EQ: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_EQ; return true;
        case F_FLOAT8NE: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_NE; return true;
        case F_FLOAT8LT: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_LT; return true;
        case F_FLOAT8LE: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_LE; return true;
        case F_FLOAT8GT: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_GT; return true;
        case F_FLOAT8GE: *out_kind = CPRED_EXPR_F64; *out_cmp = CCMP_GE; return true;
        default:
            return false;
    }
}

static uint64_t
cb_node_deps(const CbDag *dag, int16_t nid)
{
    if (nid < 0 || nid >= dag->nnodes || nid >= 64)
        return 0;
    uint64_t m = 1ULL << nid;
    const CbNode *n = &dag->nodes[nid];
    if (n->op >= COP_I4_ADD)
        m |= cb_node_deps(dag, n->a) | cb_node_deps(dag, n->b);
    return m;
}

static bool
cb_lift_pred(CbPlanSpec *sp, Expr *clause)
{
    if (!clause || !IsA(clause, OpExpr) || sp->npreds >= CB_MAX_PREDS)
        return false;
    OpExpr *op = (OpExpr *) clause;
    if (list_length(op->args) != 2)
        return false;
    Oid fn = op->opfuncid;
    if (!OidIsValid(fn))
        fn = get_opcode(op->opno);

    CbPredKind pk;
    CbCmp cmp;
    if (!cb_match_cmp_oid(fn, &pk, &cmp))
        return false;

    int16_t lhs = cb_lift_expr(sp, &sp->pred_dag, (Expr *) linitial(op->args));
    int16_t rhs = cb_lift_expr(sp, &sp->pred_dag, (Expr *) lsecond(op->args));
    if (lhs < 0 || rhs < 0)
        return false;

    CbPred *p = &sp->preds[sp->npreds];
    memset(p, 0, sizeof(*p));
    p->kind = pk;
    p->cmp = cmp;
    p->node_l = lhs;
    p->node_r = rhs;
    p->dep_mask = cb_node_deps(&sp->pred_dag, lhs) | cb_node_deps(&sp->pred_dag, rhs);

    /* Specialize simple single-column NEON fast-path predicates */
    CbNode *nl = &sp->pred_dag.nodes[lhs];
    CbNode *nr = &sp->pred_dag.nodes[rhs];
    if (pk == CPRED_EXPR_I32 && nl->op == COP_COL_I32 && nr->op == COP_CONST_I32)
    {
        p->kind = CPRED_COL_I32_CONST;
        p->att_a = nl->a;
        p->off_a = (uint16_t) nl->b;
        p->lo_i32 = (int32_t) nr->imm_i64;
    }
    else if (pk == CPRED_EXPR_I32 && nl->op == COP_COL_I32 && nr->op == COP_COL_I32)
    {
        p->kind = CPRED_COL_I32_COL;
        p->att_a = nl->a;
        p->off_a = (uint16_t) nl->b;
        p->att_b = nr->a;
        p->off_b = (uint16_t) nr->b;
    }
    else if (pk == CPRED_EXPR_F64 && nl->op == COP_COL_F64 && nr->op == COP_CONST_F64 &&
             !isnan(nr->imm_f64))
    {
        p->kind = CPRED_COL_F64_CONST;
        p->att_a = nl->a;
        p->off_a = (uint16_t) nl->b;
        p->lo_f64 = nr->imm_f64;
    }

    sp->npreds++;
    return true;
}

/* Fuse adjacent same-column range checks into single SIMD range predicates */
static void
cb_fuse_ranges(CbPlanSpec *sp)
{
    int out = 0;
    for (int i = 0; i < sp->npreds; i++)
    {
        if (i + 1 < sp->npreds)
        {
            CbPred *p0 = &sp->preds[i];
            CbPred *p1 = &sp->preds[i + 1];
            if (p0->kind == CPRED_COL_I32_CONST && p1->kind == CPRED_COL_I32_CONST &&
                p0->att_a == p1->att_a && p0->cmp == CCMP_GE &&
                (p1->cmp == CCMP_LT || p1->cmp == CCMP_LE) &&
                p1->lo_i32 > p0->lo_i32)
            {
                CbPred fused = *p0;
                fused.kind = CPRED_I32_RANGE;
                fused.incl = (p1->cmp == CCMP_LE);
                fused.span_u32 = (uint32_t) p1->lo_i32 - (uint32_t) p0->lo_i32;
                sp->preds[out++] = fused;
                i++;
                continue;
            }
            if (p0->kind == CPRED_COL_F64_CONST && p1->kind == CPRED_COL_F64_CONST &&
                p0->att_a == p1->att_a && p0->cmp == CCMP_GE &&
                (p1->cmp == CCMP_LE || p1->cmp == CCMP_LT) &&
                p1->lo_f64 >= p0->lo_f64)
            {
                CbPred fused = *p0;
                fused.kind = CPRED_F64_RANGE;
                fused.incl = (p1->cmp == CCMP_LE);
                fused.hi_f64 = p1->lo_f64;
                sp->preds[out++] = fused;
                i++;
                continue;
            }
        }
        sp->preds[out++] = sp->preds[i];
    }
    sp->npreds = out;

    /* Order cheap direct-column NEON predicates before complex DAG predicates */
    CbPred ordered[CB_MAX_PREDS];
    int k = 0;
    for (int i = 0; i < sp->npreds; i++)
        if (sp->preds[i].kind <= CPRED_COL_F64_CONST)
            ordered[k++] = sp->preds[i];
    for (int i = 0; i < sp->npreds; i++)
        if (sp->preds[i].kind > CPRED_COL_F64_CONST)
            ordered[k++] = sp->preds[i];
    memcpy(sp->preds, ordered, sizeof(CbPred) * (size_t) sp->npreds);
}

static bool
cb_build_plan_spec(CbPlanSpec *sp, Oid relid, Index rti, TupleDesc desc,
                   List *qual_clauses, List *target_exprs)
{
    memset(sp, 0, sizeof(*sp));
    sp->relid = relid;
    sp->rti = rti;

    if (!cb_load_tupdesc(sp, desc))
        return false;

    ListCell *lc;
    foreach(lc, qual_clauses)
    {
        Expr *cl = (Expr *) lfirst(lc);
        if (IsA(cl, RestrictInfo))
        {
            RestrictInfo *rinfo = (RestrictInfo *) cl;
            if (rinfo->pseudoconstant || rinfo->orclause != NULL)
                return false;
            cl = rinfo->clause;
        }
        if (!cb_lift_pred(sp, cl))
            return false;
    }
    cb_fuse_ranges(sp);

    int col_idx = 0;
    foreach(lc, target_exprs)
    {
        Node *n = (Node *) lfirst(lc);
        Expr *ex = IsA(n, TargetEntry) ? ((TargetEntry *) n)->expr : (Expr *) n;
        if (IsA(ex, RelabelType))
            ex = ((RelabelType *) ex)->arg;

        if (IsA(ex, Var))
        {
            Var *v = (Var *) ex;
            if ((Index) v->varno != rti || v->varattno <= 0 || sp->ngrp_cols >= CB_MAX_GRP_COLS)
                return false;
            int att = v->varattno - 1;
            if (att >= sp->fast_prefix || (sp->col_len[att] != 4 && sp->col_len[att] != 8))
                return false;
            if (sp->col_ty[att] == CTY_F64)
                return false; /* Keep group keys clean integer/date/timestamp */
            if (att + 1 > sp->max_attnum)
                sp->max_attnum = att + 1;
            CbGrpColSpec *gc = &sp->grp_cols[sp->ngrp_cols++];
            gc->out_col = (int16_t) col_idx;
            gc->attnum = (int16_t) att;
            gc->col_off = sp->col_off[att];
            gc->ty = sp->col_ty[att];
        }
        else if (IsA(ex, Aggref))
        {
            Aggref *agg = (Aggref *) ex;
            if (sp->naggs >= CB_MAX_AGGS)
                return false;
            if (agg->aggdistinct != NIL || agg->aggorder != NIL ||
                agg->aggfilter != NULL || agg->aggvariadic ||
                agg->aggkind != AGGKIND_NORMAL)
                return false;

            CbAggSpec *as = &sp->aggs[sp->naggs];
            as->out_col = (int16_t) col_idx;
            as->val_node = -1;

            if (agg->aggfnoid == F_COUNT_ && agg->aggstar)
            {
                as->kind = CAGG_COUNT_STAR;
            }
            else if (list_length(agg->args) == 1)
            {
                TargetEntry *arg_te = (TargetEntry *) linitial(agg->args);
                int16_t vn = cb_lift_expr(sp, &sp->agg_dag, arg_te->expr);
                if (vn < 0)
                    return false;
                CbType vty = sp->agg_dag.nodes[vn].ty;
                as->val_node = vn;

                if (agg->aggfnoid == F_COUNT_ANY)
                    as->kind = CAGG_COUNT_EXPR;
                else if (agg->aggfnoid == F_SUM_INT4 && vty == CTY_I32)
                    as->kind = CAGG_SUM_I32;
                else if (agg->aggfnoid == F_SUM_FLOAT8 && vty == CTY_F64)
                    as->kind = CAGG_SUM_F64;
                else if (agg->aggfnoid == F_AVG_FLOAT8 && vty == CTY_F64)
                    as->kind = CAGG_AVG_F64;
                else if (agg->aggfnoid == F_MIN_INT4 && vty == CTY_I32)
                    as->kind = CAGG_MIN_I32;
                else if (agg->aggfnoid == F_MAX_INT4 && vty == CTY_I32)
                    as->kind = CAGG_MAX_I32;
                else if (agg->aggfnoid == F_MIN_FLOAT8 && vty == CTY_F64)
                    as->kind = CAGG_MIN_F64;
                else if (agg->aggfnoid == F_MAX_FLOAT8 && vty == CTY_F64)
                    as->kind = CAGG_MAX_F64;
                else
                    return false;
            }
            else
                return false;

            sp->naggs++;
        }
        else
            return false;

        col_idx++;
    }

    sp->n_out_cols = col_idx;
    return (sp->naggs > 0 && sp->n_out_cols > 0);
}

/* ============================================================================
 * Error Helpers & Exact Scalar Helpers
 * ============================================================================ */
static void
cb_err_int4_ovf(void)
{
    ereport(ERROR, (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE), errmsg("integer out of range")));
}

static void
cb_err_int8_ovf(void)
{
    ereport(ERROR, (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE), errmsg("bigint out of range")));
}

static void
cb_err_f8_ovf(void)
{
    ereport(ERROR, (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE), errmsg("value out of range: overflow")));
}

static void
cb_err_f8_underflow(void)
{
    ereport(ERROR, (errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE), errmsg("value out of range: underflow")));
}

static void
cb_err_div0(void)
{
    ereport(ERROR, (errcode(ERRCODE_DIVISION_BY_ZERO), errmsg("division by zero")));
}

static inline bool
cb_cmp_i64(int64_t a, int64_t b, CbCmp cmp)
{
    switch (cmp)
    {
        case CCMP_EQ: return a == b;
        case CCMP_NE: return a != b;
        case CCMP_LT: return a <  b;
        case CCMP_LE: return a <= b;
        case CCMP_GT: return a >  b;
        case CCMP_GE: return a >= b;
    }
    return false;
}

/* Exact PostgreSQL float8 total order (NaN == NaN, NaN > all non-NaN) */
static inline int
cb_f8_total_cmp(double a, double b)
{
    bool na = isnan(a), nb = isnan(b);
    if (na)
        return nb ? 0 : 1;
    if (nb)
        return -1;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

static inline bool
cb_cmp_f64_pg(double a, double b, CbCmp cmp)
{
    int c = cb_f8_total_cmp(a, b);
    switch (cmp)
    {
        case CCMP_EQ: return c == 0;
        case CCMP_NE: return c != 0;
        case CCMP_LT: return c <  0;
        case CCMP_LE: return c <= 0;
        case CCMP_GT: return c >  0;
        case CCMP_GE: return c >= 0;
    }
    return false;
}

/* ============================================================================
 * L1-Resident Open-Addressed Group Hash Table
 * ============================================================================ */
static inline uint64_t
cb_hash_keys(const int64_t *keys, uint8_t null_mask, int nkeys)
{
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ ((uint64_t) null_mask * 0x517CC1B727220A95ULL);
    for (int i = 0; i < nkeys; i++)
    {
        uint64_t k = (null_mask & (1U << i)) ? 0ULL : (uint64_t) keys[i];
        h ^= k * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 30)) * 0x94D049BB133111EBULL;
    }
    return h ? h : 1;
}

static void
cb_ht_init(CpBatchScanState *st)
{
    st->ht_cap = (st->spec.ngrp_cols == 0) ? 1 : CB_INIT_HT_CAP;
    st->ht = (CbGroupEntry *) palloc0(sizeof(CbGroupEntry) * st->ht_cap);
    st->ht_count = 0;
    st->group_order_cap = st->ht_cap;
    st->group_order = (uint32_t *) palloc(sizeof(uint32_t) * st->group_order_cap);

    if (st->spec.ngrp_cols == 0)
    {
        st->ht[0].occupied = true;
        st->ht_count = 1;
        st->group_order[0] = 0;
    }
}

static void
cb_ht_grow(CpBatchScanState *st)
{
    uint32_t new_cap = st->ht_cap * 2;
    size_t max_bytes = (size_t) work_mem * 1024ULL;
    size_t min_bytes = (size_t) CB_INIT_HT_CAP * sizeof(CbGroupEntry);
    if (max_bytes < min_bytes)
        max_bytes = min_bytes;
    if ((size_t) new_cap * sizeof(CbGroupEntry) > max_bytes)
        ereport(ERROR,
                (errcode(ERRCODE_INSUFFICIENT_RESOURCES),
                 errmsg("pg_cpjit.batch_scan group hash table exceeded work_mem (%d kB)", work_mem),
                 errhint("Increase work_mem or set pg_cpjit.batch_scan = off.")));

    CbGroupEntry *new_ht = (CbGroupEntry *) palloc0(sizeof(CbGroupEntry) * new_cap);
    uint32_t mask = new_cap - 1;
    uint32_t new_count = 0;

    if (new_cap > st->group_order_cap)
    {
        st->group_order_cap = new_cap;
        st->group_order = (uint32_t *) repalloc(st->group_order, sizeof(uint32_t) * new_cap);
    }

    for (uint32_t i = 0; i < st->ht_cap; i++)
    {
        if (!st->ht[i].occupied)
            continue;
        uint32_t slot = (uint32_t)(st->ht[i].hash & mask);
        while (new_ht[slot].occupied)
            slot = (slot + 1) & mask;
        new_ht[slot] = st->ht[i];
        st->group_order[new_count++] = slot;
    }

    pfree(st->ht);
    st->ht = new_ht;
    st->ht_cap = new_cap;
    st->ht_count = new_count;
}

static inline uint32_t
cb_ht_find_or_insert(CpBatchScanState *st, const int64_t *keys, uint8_t null_mask)
{
    int nk = st->spec.ngrp_cols;
    if (__builtin_expect((st->ht_count + 1) * 2 > st->ht_cap, 0))
        cb_ht_grow(st);

    uint64_t h = cb_hash_keys(keys, null_mask, nk);
    uint32_t mask = st->ht_cap - 1;
    uint32_t slot = (uint32_t)(h & mask);
    while (st->ht[slot].occupied)
    {
        if (st->ht[slot].hash == h && st->ht[slot].null_mask == null_mask)
        {
            bool match = true;
            for (int k = 0; k < nk; k++)
            {
                if (!(null_mask & (1U << k)) && st->ht[slot].keys[k] != keys[k])
                {
                    match = false;
                    break;
                }
            }
            if (match)
                return slot;
        }
        slot = (slot + 1) & mask;
    }

    st->ht[slot].occupied = true;
    st->ht[slot].null_mask = null_mask;
    st->ht[slot].hash = h;
    for (int k = 0; k < nk; k++)
        st->ht[slot].keys[k] = (null_mask & (1U << k)) ? 0 : keys[k];
    st->group_order[st->ht_count++] = slot;
    return slot;
}

/* ============================================================================
 * Page-Batch Vectorized DAG Evaluator (ARM64 NEON SIMD + Exact Overflow)
 * ============================================================================ */
typedef struct CbVecBuf
{
    int32_t i32[CB_MAX_BATCH];
    int64_t i64[CB_MAX_BATCH];
    double  f64[CB_MAX_BATCH];
} CbVecBuf;

static void
cb_eval_dag_vec(const CbDag *dag, const uint8_t *const *ptrs,
                const uint16_t *sel, int nsel, CbVecBuf *vbufs,
                uint64_t active_mask)
{
    for (int nid = 0; nid < dag->nnodes; nid++)
    {
        if (active_mask != ~0ULL && !(active_mask & (1ULL << nid)))
            continue;
        const CbNode *n = &dag->nodes[nid];
        switch (n->op)
        {
            case COP_COL_I32:
            {
                int32_t *dst = vbufs[nid].i32;
                uint16_t off = (uint16_t) n->b;
                for (int i = 0; i < nsel; i++)
                    memcpy(&dst[i], ptrs[sel[i]] + off, 4);
                break;
            }
            case COP_COL_I64:
            {
                int64_t *dst = vbufs[nid].i64;
                uint16_t off = (uint16_t) n->b;
                for (int i = 0; i < nsel; i++)
                    memcpy(&dst[i], ptrs[sel[i]] + off, 8);
                break;
            }
            case COP_COL_F64:
            {
                double *dst = vbufs[nid].f64;
                uint16_t off = (uint16_t) n->b;
                for (int i = 0; i < nsel; i++)
                    memcpy(&dst[i], ptrs[sel[i]] + off, 8);
                break;
            }
            case COP_CONST_I32:
            {
                int32_t *dst = vbufs[nid].i32;
                int32_t c = (int32_t) n->imm_i64;
                int i = 0;
#if CPJIT_HAVE_NEON
                int32x4_t vc = vdupq_n_s32(c);
                for (; i + 4 <= nsel; i += 4)
                    vst1q_s32(dst + i, vc);
#endif
                for (; i < nsel; i++)
                    dst[i] = c;
                break;
            }
            case COP_CONST_I64:
            {
                int64_t *dst = vbufs[nid].i64;
                int64_t c = n->imm_i64;
                for (int i = 0; i < nsel; i++)
                    dst[i] = c;
                break;
            }
            case COP_CONST_F64:
            {
                double *dst = vbufs[nid].f64;
                double c = n->imm_f64;
                int i = 0;
#if CPJIT_HAVE_NEON
                float64x2_t vc = vdupq_n_f64(c);
                for (; i + 2 <= nsel; i += 2)
                    vst1q_f64(dst + i, vc);
#endif
                for (; i < nsel; i++)
                    dst[i] = c;
                break;
            }

            case COP_I4_ADD:
            case COP_I4_SUB:
            case COP_I4_MUL:
            {
                const int32_t *la = vbufs[n->a].i32;
                const int32_t *rb = vbufs[n->b].i32;
                int32_t *dst = vbufs[nid].i32;
                int i = 0;
#if CPJIT_HAVE_NEON
                int64x2_t vmin = vdupq_n_s64((int64_t) INT32_MIN);
                int64x2_t vmax = vdupq_n_s64((int64_t) INT32_MAX);
                uint64x2_t ovf_acc = vdupq_n_u64(0);
                for (; i + 4 <= nsel; i += 4)
                {
                    int32x4_t va = vld1q_s32(la + i);
                    int32x4_t vb = vld1q_s32(rb + i);
                    int64x2_t lo, hi;
                    if (n->op == COP_I4_ADD)
                    {
                        lo = vaddl_s32(vget_low_s32(va), vget_low_s32(vb));
                        hi = vaddl_s32(vget_high_s32(va), vget_high_s32(vb));
                    }
                    else if (n->op == COP_I4_SUB)
                    {
                        lo = vsubl_s32(vget_low_s32(va), vget_low_s32(vb));
                        hi = vsubl_s32(vget_high_s32(va), vget_high_s32(vb));
                    }
                    else
                    {
                        lo = vmull_s32(vget_low_s32(va), vget_low_s32(vb));
                        hi = vmull_s32(vget_high_s32(va), vget_high_s32(vb));
                    }
                    ovf_acc = vorrq_u64(ovf_acc, vcltq_s64(lo, vmin));
                    ovf_acc = vorrq_u64(ovf_acc, vcgtq_s64(lo, vmax));
                    ovf_acc = vorrq_u64(ovf_acc, vcltq_s64(hi, vmin));
                    ovf_acc = vorrq_u64(ovf_acc, vcgtq_s64(hi, vmax));
                    int32x4_t res = vcombine_s32(vmovn_s64(lo), vmovn_s64(hi));
                    vst1q_s32(dst + i, res);
                }
                if (__builtin_expect((vgetq_lane_u64(ovf_acc, 0) | vgetq_lane_u64(ovf_acc, 1)) != 0, 0))
                    cb_err_int4_ovf();
#endif
                for (; i < nsel; i++)
                {
                    int32_t r;
                    bool ovf = (n->op == COP_I4_ADD) ? __builtin_add_overflow(la[i], rb[i], &r) :
                               (n->op == COP_I4_SUB) ? __builtin_sub_overflow(la[i], rb[i], &r) :
                                                       __builtin_mul_overflow(la[i], rb[i], &r);
                    if (__builtin_expect(ovf, 0))
                        cb_err_int4_ovf();
                    dst[i] = r;
                }
                break;
            }

            case COP_I8_ADD:
            case COP_I8_SUB:
            case COP_I8_MUL:
            {
                const int64_t *la = vbufs[n->a].i64;
                const int64_t *rb = vbufs[n->b].i64;
                int64_t *dst = vbufs[nid].i64;
                for (int i = 0; i < nsel; i++)
                {
                    int64_t r;
                    bool ovf = (n->op == COP_I8_ADD) ? __builtin_add_overflow(la[i], rb[i], &r) :
                               (n->op == COP_I8_SUB) ? __builtin_sub_overflow(la[i], rb[i], &r) :
                                                       __builtin_mul_overflow(la[i], rb[i], &r);
                    if (__builtin_expect(ovf, 0))
                        cb_err_int8_ovf();
                    dst[i] = r;
                }
                break;
            }

            case COP_F8_ADD:
            case COP_F8_SUB:
            case COP_F8_MUL:
            case COP_F8_DIV:
            {
                const double *la = vbufs[n->a].f64;
                const double *rb = vbufs[n->b].f64;
                double *dst = vbufs[nid].f64;
                int i = 0;
#if CPJIT_HAVE_NEON
                uint64x2_t vinf = vdupq_n_u64(0x7FF0000000000000ULL);
                uint64x2_t bad_acc = vdupq_n_u64(0);
                float64x2_t vzero = vdupq_n_f64(0.0);
                for (; i + 2 <= nsel; i += 2)
                {
                    float64x2_t va = vld1q_f64(la + i);
                    float64x2_t vb = vld1q_f64(rb + i);
                    float64x2_t vr;
                    if (n->op == COP_F8_ADD)
                        vr = vaddq_f64(va, vb);
                    else if (n->op == COP_F8_SUB)
                        vr = vsubq_f64(va, vb);
                    else if (n->op == COP_F8_MUL)
                    {
                        vr = vmulq_f64(va, vb);
                        /* Check potential underflow (r==0 && a!=0 && b!=0) */
                        uint64x2_t rz = vceqq_f64(vr, vzero);
                        uint64x2_t anz = neon_not_u64(vceqq_f64(va, vzero));
                        uint64x2_t bnz = neon_not_u64(vceqq_f64(vb, vzero));
                        bad_acc = vorrq_u64(bad_acc, vandq_u64(rz, vandq_u64(anz, bnz)));
                    }
                    else
                    {
                        bad_acc = vorrq_u64(bad_acc, vceqq_f64(vb, vzero));
                        vr = vdivq_f64(va, vb);
                        uint64x2_t rz = vceqq_f64(vr, vzero);
                        uint64x2_t anz = neon_not_u64(vceqq_f64(va, vzero));
                        bad_acc = vorrq_u64(bad_acc, vandq_u64(rz, anz));
                    }
                    uint64x2_t r_inf = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vr), vinf), vinf);
                    bad_acc = vorrq_u64(bad_acc, r_inf);
                    vst1q_f64(dst + i, vr);
                }
                if (__builtin_expect((vgetq_lane_u64(bad_acc, 0) | vgetq_lane_u64(bad_acc, 1)) != 0, 0))
                {
                    /* Exact scalar error check for NaN/Inf/div0/underflow */
                    for (int k = 0; k < i; k++)
                    {
                        double a = la[k], b = rb[k], r = dst[k];
                        if (n->op == COP_F8_DIV && b == 0.0) cb_err_div0();
                        if (isinf(r) && !isinf(a) && !isinf(b)) cb_err_f8_ovf();
                        if ((n->op == COP_F8_MUL && r == 0.0 && a != 0.0 && b != 0.0) ||
                            (n->op == COP_F8_DIV && r == 0.0 && a != 0.0 && !isinf(b)))
                            cb_err_f8_underflow();
                    }
                }
#endif
                for (; i < nsel; i++)
                {
                    double a = la[i], b = rb[i], r;
                    if (n->op == COP_F8_ADD) r = a + b;
                    else if (n->op == COP_F8_SUB) r = a - b;
                    else if (n->op == COP_F8_MUL) r = a * b;
                    else
                    {
                        if (b == 0.0) cb_err_div0();
                        r = a / b;
                    }
                    if (__builtin_expect(isinf(r) && !isinf(a) && !isinf(b), 0))
                        cb_err_f8_ovf();
                    if (__builtin_expect((n->op == COP_F8_MUL && r == 0.0 && a != 0.0 && b != 0.0) ||
                                         (n->op == COP_F8_DIV && r == 0.0 && a != 0.0 && !isinf(b)), 0))
                        cb_err_f8_underflow();
                    dst[i] = r;
                }
                break;
            }
        }
    }
}

/* ============================================================================
 * Page-Batch Vectorized Filter (ARM64 NEON SIMD Selection Vector)
 * ============================================================================ */
static int
cb_filter_page(const CbPlanSpec *sp, const uint8_t *const *ptrs, int nbatch,
               uint16_t *sel, CbVecBuf *pred_bufs)
{
    int nsel = nbatch;
    for (int i = 0; i < nbatch; i++)
        sel[i] = (uint16_t) i;

    if (sp->npreds == 0)
        return nsel;

    for (int pi = 0; pi < sp->npreds && nsel > 0; pi++)
    {
        const CbPred *p = &sp->preds[pi];
        int out = 0;

        if (p->kind == CPRED_I32_RANGE)
        {
            uint16_t off = p->off_a;
            uint32_t lo = (uint32_t) p->lo_i32;
            uint32_t span = p->span_u32;
            int i = 0;
#if CPJIT_HAVE_NEON
            uint32x4_t vlo = vdupq_n_u32(lo);
            uint32x4_t vspan = vdupq_n_u32(span);
            for (; i + 4 <= nsel; i += 4)
            {
                uint32_t tmp[4];
                memcpy(&tmp[0], ptrs[sel[i + 0]] + off, 4);
                memcpy(&tmp[1], ptrs[sel[i + 1]] + off, 4);
                memcpy(&tmp[2], ptrs[sel[i + 2]] + off, 4);
                memcpy(&tmp[3], ptrs[sel[i + 3]] + off, 4);
                uint32x4_t vd = vsubq_u32(vld1q_u32(tmp), vlo);
                uint32x4_t m = p->incl ? vcleq_u32(vd, vspan) : vcltq_u32(vd, vspan);
                if (vmaxvq_u32(m) == 0)
                    continue; /* All 4 rows rejected in 1 SIMD check! */
                if (vgetq_lane_u32(m, 0)) sel[out++] = sel[i + 0];
                if (vgetq_lane_u32(m, 1)) sel[out++] = sel[i + 1];
                if (vgetq_lane_u32(m, 2)) sel[out++] = sel[i + 2];
                if (vgetq_lane_u32(m, 3)) sel[out++] = sel[i + 3];
            }
#endif
            for (; i < nsel; i++)
            {
                uint32_t v;
                memcpy(&v, ptrs[sel[i]] + off, 4);
                uint32_t d = v - lo;
                if (p->incl ? (d <= span) : (d < span))
                    sel[out++] = sel[i];
            }
        }
        else if (p->kind == CPRED_F64_RANGE)
        {
            uint16_t off = p->off_a;
            double lo = p->lo_f64, hi = p->hi_f64;
            int i = 0;
#if CPJIT_HAVE_NEON
            float64x2_t vlo = vdupq_n_f64(lo);
            float64x2_t vhi = vdupq_n_f64(hi);
            for (; i + 2 <= nsel; i += 2)
            {
                double tmp[2];
                memcpy(&tmp[0], ptrs[sel[i + 0]] + off, 8);
                memcpy(&tmp[1], ptrs[sel[i + 1]] + off, 8);
                float64x2_t v = vld1q_f64(tmp);
                uint64x2_t m1 = vcgeq_f64(v, vlo);
                uint64x2_t m2 = p->incl ? vcleq_f64(v, vhi) : vcltq_f64(v, vhi);
                uint64x2_t m = vandq_u64(m1, m2);
                if ((vgetq_lane_u64(m, 0) | vgetq_lane_u64(m, 1)) == 0)
                    continue;
                if (vgetq_lane_u64(m, 0)) sel[out++] = sel[i + 0];
                if (vgetq_lane_u64(m, 1)) sel[out++] = sel[i + 1];
            }
#endif
            for (; i < nsel; i++)
            {
                double v;
                memcpy(&v, ptrs[sel[i]] + off, 8);
                if (v >= lo && (p->incl ? (v <= hi) : (v < hi)))
                    sel[out++] = sel[i];
            }
        }
        else if (p->kind == CPRED_COL_I32_CONST)
        {
            uint16_t off = p->off_a;
            int32_t c = p->lo_i32;
            int i = 0;
#if CPJIT_HAVE_NEON
            int32x4_t vc = vdupq_n_s32(c);
            for (; i + 4 <= nsel; i += 4)
            {
                int32_t tmp[4];
                memcpy(&tmp[0], ptrs[sel[i + 0]] + off, 4);
                memcpy(&tmp[1], ptrs[sel[i + 1]] + off, 4);
                memcpy(&tmp[2], ptrs[sel[i + 2]] + off, 4);
                memcpy(&tmp[3], ptrs[sel[i + 3]] + off, 4);
                int32x4_t v = vld1q_s32(tmp);
                uint32x4_t m;
                switch (p->cmp)
                {
                    case CCMP_EQ: m = vceqq_s32(v, vc); break;
                    case CCMP_NE: m = vmvnq_u32(vceqq_s32(v, vc)); break;
                    case CCMP_LT: m = vcltq_s32(v, vc); break;
                    case CCMP_LE: m = vcleq_s32(v, vc); break;
                    case CCMP_GT: m = vcgtq_s32(v, vc); break;
                    default:      m = vcgeq_s32(v, vc); break;
                }
                if (vmaxvq_u32(m) == 0)
                    continue;
                if (vgetq_lane_u32(m, 0)) sel[out++] = sel[i + 0];
                if (vgetq_lane_u32(m, 1)) sel[out++] = sel[i + 1];
                if (vgetq_lane_u32(m, 2)) sel[out++] = sel[i + 2];
                if (vgetq_lane_u32(m, 3)) sel[out++] = sel[i + 3];
            }
#endif
            for (; i < nsel; i++)
            {
                int32_t v;
                memcpy(&v, ptrs[sel[i]] + off, 4);
                if (cb_cmp_i64((int64_t) v, (int64_t) c, p->cmp))
                    sel[out++] = sel[i];
            }
        }
        else if (p->kind == CPRED_COL_I32_COL)
        {
            uint16_t offa = p->off_a, offb = p->off_b;
            int i = 0;
#if CPJIT_HAVE_NEON
            for (; i + 4 <= nsel; i += 4)
            {
                int32_t ta[4], tb[4];
                memcpy(&ta[0], ptrs[sel[i + 0]] + offa, 4);
                memcpy(&ta[1], ptrs[sel[i + 1]] + offa, 4);
                memcpy(&ta[2], ptrs[sel[i + 2]] + offa, 4);
                memcpy(&ta[3], ptrs[sel[i + 3]] + offa, 4);
                memcpy(&tb[0], ptrs[sel[i + 0]] + offb, 4);
                memcpy(&tb[1], ptrs[sel[i + 1]] + offb, 4);
                memcpy(&tb[2], ptrs[sel[i + 2]] + offb, 4);
                memcpy(&tb[3], ptrs[sel[i + 3]] + offb, 4);
                int32x4_t va = vld1q_s32(ta);
                int32x4_t vb = vld1q_s32(tb);
                uint32x4_t m;
                switch (p->cmp)
                {
                    case CCMP_EQ: m = vceqq_s32(va, vb); break;
                    case CCMP_NE: m = vmvnq_u32(vceqq_s32(va, vb)); break;
                    case CCMP_LT: m = vcltq_s32(va, vb); break;
                    case CCMP_LE: m = vcleq_s32(va, vb); break;
                    case CCMP_GT: m = vcgtq_s32(va, vb); break;
                    default:      m = vcgeq_s32(va, vb); break;
                }
                if (vmaxvq_u32(m) == 0)
                    continue;
                if (vgetq_lane_u32(m, 0)) sel[out++] = sel[i + 0];
                if (vgetq_lane_u32(m, 1)) sel[out++] = sel[i + 1];
                if (vgetq_lane_u32(m, 2)) sel[out++] = sel[i + 2];
                if (vgetq_lane_u32(m, 3)) sel[out++] = sel[i + 3];
            }
#endif
            for (; i < nsel; i++)
            {
                int32_t va, vb;
                memcpy(&va, ptrs[sel[i]] + offa, 4);
                memcpy(&vb, ptrs[sel[i]] + offb, 4);
                if (cb_cmp_i64((int64_t) va, (int64_t) vb, p->cmp))
                    sel[out++] = sel[i];
            }
        }
        else if (p->kind == CPRED_COL_F64_CONST)
        {
            uint16_t off = p->off_a;
            double c = p->lo_f64;
            int i = 0;
#if CPJIT_HAVE_NEON
            float64x2_t vc = vdupq_n_f64(c);
            for (; i + 2 <= nsel; i += 2)
            {
                double tmp[2];
                memcpy(&tmp[0], ptrs[sel[i + 0]] + off, 8);
                memcpy(&tmp[1], ptrs[sel[i + 1]] + off, 8);
                float64x2_t v = vld1q_f64(tmp);
                /* Check for NaN: v != v */
                uint64x2_t nan_m = neon_not_u64(vceqq_f64(v, v));
                if (__builtin_expect((vgetq_lane_u64(nan_m, 0) | vgetq_lane_u64(nan_m, 1)) != 0, 0))
                {
                    if (cb_cmp_f64_pg(tmp[0], c, p->cmp)) sel[out++] = sel[i + 0];
                    if (cb_cmp_f64_pg(tmp[1], c, p->cmp)) sel[out++] = sel[i + 1];
                    continue;
                }
                uint64x2_t m;
                switch (p->cmp)
                {
                    case CCMP_EQ: m = vceqq_f64(v, vc); break;
                    case CCMP_NE: m = neon_not_u64(vceqq_f64(v, vc)); break;
                    case CCMP_LT: m = vcltq_f64(v, vc); break;
                    case CCMP_LE: m = vcleq_f64(v, vc); break;
                    case CCMP_GT: m = vcgtq_f64(v, vc); break;
                    default:      m = vcgeq_f64(v, vc); break;
                }
                if (vgetq_lane_u64(m, 0)) sel[out++] = sel[i + 0];
                if (vgetq_lane_u64(m, 1)) sel[out++] = sel[i + 1];
            }
#endif
            for (; i < nsel; i++)
            {
                double v;
                memcpy(&v, ptrs[sel[i]] + off, 8);
                if (cb_cmp_f64_pg(v, c, p->cmp))
                    sel[out++] = sel[i];
            }
        }
        else
        {
            /* General vectorized DAG predicate: evaluate ONLY nodes in p->dep_mask! */
            cb_eval_dag_vec(&sp->pred_dag, ptrs, sel, nsel, pred_bufs, p->dep_mask);

            for (int i = 0; i < nsel; i++)
            {
                bool pass = false;
                if (p->kind == CPRED_EXPR_I32)
                    pass = cb_cmp_i64((int64_t) pred_bufs[p->node_l].i32[i],
                                      (int64_t) pred_bufs[p->node_r].i32[i], p->cmp);
                else if (p->kind == CPRED_EXPR_I64)
                    pass = cb_cmp_i64(pred_bufs[p->node_l].i64[i],
                                      pred_bufs[p->node_r].i64[i], p->cmp);
                else if (p->kind == CPRED_EXPR_I48)
                    pass = cb_cmp_i64((int64_t) pred_bufs[p->node_l].i32[i],
                                      pred_bufs[p->node_r].i64[i], p->cmp);
                else if (p->kind == CPRED_EXPR_I84)
                    pass = cb_cmp_i64(pred_bufs[p->node_l].i64[i],
                                      (int64_t) pred_bufs[p->node_r].i32[i], p->cmp);
                else
                    pass = cb_cmp_f64_pg(pred_bufs[p->node_l].f64[i],
                                         pred_bufs[p->node_r].f64[i], p->cmp);
                if (pass)
                    sel[out++] = sel[i];
            }
        }

        nsel = out;
    }

    return nsel;
}

/* ============================================================================
 * Page-Batch Vectorized Aggregate Accumulator (Ungrouped NEON + Grouped Hash)
 * ============================================================================ */
static void
cb_accum_page(CpBatchScanState *st, const uint8_t *const *ptrs,
              const uint16_t *sel, int nsel, CbVecBuf *agg_bufs)
{
    const CbPlanSpec *sp = &st->spec;
    if (nsel == 0)
        return;

    if (sp->agg_dag.nnodes > 0)
        cb_eval_dag_vec(&sp->agg_dag, ptrs, sel, nsel, agg_bufs, ~0ULL);

    if (sp->ngrp_cols == 0)
    {
        /* Plain ungrouped aggregate -> horizontal ARM64 NEON reductions! */
        CbGroupEntry *g = &st->ht[0];
        for (int ai = 0; ai < sp->naggs; ai++)
        {
            const CbAggSpec *as = &sp->aggs[ai];
            CbAggState *acc = &g->aggs[ai];
            switch (as->kind)
            {
                case CAGG_COUNT_STAR:
                case CAGG_COUNT_EXPR:
                    acc->i64_val += nsel;
                    acc->has_val = true;
                    break;

                case CAGG_SUM_I32:
                {
                    const int32_t *v = agg_bufs[as->val_node].i32;
                    int64_t sum = acc->has_val ? acc->i64_val : 0;
                    int i = 0;
#if CPJIT_HAVE_NEON
                    int64x2_t vsum = vdupq_n_s64(0);
                    for (; i + 4 <= nsel; i += 4)
                    {
                        int32x4_t x = vld1q_s32(v + i);
                        vsum = vaddw_s32(vsum, vget_low_s32(x));
                        vsum = vaddw_s32(vsum, vget_high_s32(x));
                    }
                    int64_t part = vgetq_lane_s64(vsum, 0) + vgetq_lane_s64(vsum, 1);
                    if (__builtin_expect(__builtin_add_overflow(sum, part, &sum), 0))
                        cb_err_int8_ovf();
#endif
                    for (; i < nsel; i++)
                    {
                        if (__builtin_expect(__builtin_add_overflow(sum, (int64_t) v[i], &sum), 0))
                            cb_err_int8_ovf();
                    }
                    acc->i64_val = sum;
                    acc->has_val = true;
                    break;
                }

                case CAGG_SUM_F64:
                case CAGG_AVG_F64:
                {
                    const double *v = agg_bufs[as->val_node].f64;
                    double sum = acc->has_val ? acc->f64_val : 0.0;
                    int i = 0;
#if CPJIT_HAVE_NEON
                    float64x2_t vsum = vdupq_n_f64(0.0);
                    for (; i + 2 <= nsel; i += 2)
                        vsum = vaddq_f64(vsum, vld1q_f64(v + i));
                    sum += vgetq_lane_f64(vsum, 0) + vgetq_lane_f64(vsum, 1);
#endif
                    for (; i < nsel; i++)
                        sum += v[i];
                    if (__builtin_expect(isinf(sum), 0))
                        cb_err_f8_ovf();
                    acc->f64_val = sum;
                    if (as->kind == CAGG_AVG_F64)
                        acc->i64_val += nsel;
                    acc->has_val = true;
                    break;
                }

                case CAGG_MIN_I32:
                case CAGG_MAX_I32:
                {
                    const int32_t *v = agg_bufs[as->val_node].i32;
                    int32_t cur = acc->has_val ? (int32_t) acc->i64_val : v[0];
                    for (int i = 0; i < nsel; i++)
                    {
                        if (as->kind == CAGG_MIN_I32 ? (v[i] < cur) : (v[i] > cur))
                            cur = v[i];
                    }
                    acc->i64_val = (int64_t) cur;
                    acc->has_val = true;
                    break;
                }

                case CAGG_MIN_F64:
                case CAGG_MAX_F64:
                {
                    const double *v = agg_bufs[as->val_node].f64;
                    double cur = acc->has_val ? acc->f64_val : v[0];
                    for (int i = 0; i < nsel; i++)
                    {
                        int c = cb_f8_total_cmp(v[i], cur);
                        if (as->kind == CAGG_MIN_F64 ? (c < 0) : (c > 0))
                            cur = v[i];
                    }
                    acc->f64_val = cur;
                    acc->has_val = true;
                    break;
                }
            }
        }
        return;
    }

    /* Grouped aggregate: pre-grow hash table so it NEVER rehashes mid-batch
     * (which would invalidate earlier grp_slots[0..i-1] indices)! */
    while ((st->ht_count + (uint32_t) nsel) * 2 > st->ht_cap)
        cb_ht_grow(st);

    uint32_t grp_slots[CB_MAX_BATCH];
    int nk = sp->ngrp_cols;
    for (int i = 0; i < nsel; i++)
    {
        const uint8_t *tp = ptrs[sel[i]];
        int64_t keys[CB_MAX_GRP_COLS];
        for (int k = 0; k < nk; k++)
        {
            if (sp->grp_cols[k].ty == CTY_I32)
            {
                int32_t v;
                memcpy(&v, tp + sp->grp_cols[k].col_off, 4);
                keys[k] = (int64_t) v;
            }
            else
            {
                int64_t v;
                memcpy(&v, tp + sp->grp_cols[k].col_off, 8);
                keys[k] = v;
            }
        }
        grp_slots[i] = cb_ht_find_or_insert(st, keys, 0);
    }

    CbGroupEntry *ht = st->ht;
    for (int ai = 0; ai < sp->naggs; ai++)
    {
        const CbAggSpec *as = &sp->aggs[ai];
        switch (as->kind)
        {
            case CAGG_COUNT_STAR:
            case CAGG_COUNT_EXPR:
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    acc->i64_val++;
                    acc->has_val = true;
                }
                break;

            case CAGG_SUM_I32:
            {
                const int32_t *v = agg_bufs[as->val_node].i32;
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    int64_t sum = acc->has_val ? acc->i64_val : 0;
                    if (__builtin_expect(__builtin_add_overflow(sum, (int64_t) v[i], &sum), 0))
                        cb_err_int8_ovf();
                    acc->i64_val = sum;
                    acc->has_val = true;
                }
                break;
            }

            case CAGG_SUM_F64:
            {
                const double *v = agg_bufs[as->val_node].f64;
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    double sum = acc->has_val ? (acc->f64_val + v[i]) : v[i];
                    if (__builtin_expect(isinf(sum) && !isinf(v[i]), 0))
                        cb_err_f8_ovf();
                    acc->f64_val = sum;
                    acc->has_val = true;
                }
                break;
            }

            case CAGG_AVG_F64:
            {
                const double *v = agg_bufs[as->val_node].f64;
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    double sum = acc->has_val ? (acc->f64_val + v[i]) : v[i];
                    if (__builtin_expect(isinf(sum) && !isinf(v[i]), 0))
                        cb_err_f8_ovf();
                    acc->f64_val = sum;
                    acc->i64_val++;
                    acc->has_val = true;
                }
                break;
            }

            case CAGG_MIN_I32:
            case CAGG_MAX_I32:
            {
                const int32_t *v = agg_bufs[as->val_node].i32;
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    if (!acc->has_val || (as->kind == CAGG_MIN_I32 ? (v[i] < (int32_t) acc->i64_val)
                                                                   : (v[i] > (int32_t) acc->i64_val)))
                    {
                        acc->i64_val = (int64_t) v[i];
                        acc->has_val = true;
                    }
                }
                break;
            }

            case CAGG_MIN_F64:
            case CAGG_MAX_F64:
            {
                const double *v = agg_bufs[as->val_node].f64;
                for (int i = 0; i < nsel; i++)
                {
                    CbAggState *acc = &ht[grp_slots[i]].aggs[ai];
                    if (!acc->has_val)
                    {
                        acc->f64_val = v[i];
                        acc->has_val = true;
                    }
                    else
                    {
                        int c = cb_f8_total_cmp(v[i], acc->f64_val);
                        if (as->kind == CAGG_MIN_F64 ? (c < 0) : (c > 0))
                            acc->f64_val = v[i];
                    }
                }
                break;
            }
        }
    }
}

/* Exact scalar fallback for individual visible rows with HEAP_HASNULL or fewer cols */
static bool
cb_eval_dag_scalar(const CbDag *dag, const Datum *vals, const bool *nulls,
                   int64_t *i64_out, double *f64_out, bool *is_null_out)
{
    for (int nid = 0; nid < dag->nnodes; nid++)
    {
        const CbNode *n = &dag->nodes[nid];
        is_null_out[nid] = false;
        switch (n->op)
        {
            case COP_COL_I32:
                if (nulls[n->a]) { is_null_out[nid] = true; break; }
                i64_out[nid] = (int64_t) DatumGetInt32(vals[n->a]);
                break;
            case COP_COL_I64:
                if (nulls[n->a]) { is_null_out[nid] = true; break; }
                i64_out[nid] = DatumGetInt64(vals[n->a]);
                break;
            case COP_COL_F64:
                if (nulls[n->a]) { is_null_out[nid] = true; break; }
                f64_out[nid] = DatumGetFloat8(vals[n->a]);
                break;
            case COP_CONST_I32:
            case COP_CONST_I64:
                i64_out[nid] = n->imm_i64;
                break;
            case COP_CONST_F64:
                f64_out[nid] = n->imm_f64;
                break;
            case COP_I4_ADD:
            case COP_I4_SUB:
            case COP_I4_MUL:
            {
                if (is_null_out[n->a] || is_null_out[n->b]) { is_null_out[nid] = true; break; }
                int32_t a = (int32_t) i64_out[n->a], b = (int32_t) i64_out[n->b], r;
                bool ovf = (n->op == COP_I4_ADD) ? __builtin_add_overflow(a, b, &r) :
                           (n->op == COP_I4_SUB) ? __builtin_sub_overflow(a, b, &r) :
                                                   __builtin_mul_overflow(a, b, &r);
                if (ovf) cb_err_int4_ovf();
                i64_out[nid] = (int64_t) r;
                break;
            }
            case COP_I8_ADD:
            case COP_I8_SUB:
            case COP_I8_MUL:
            {
                if (is_null_out[n->a] || is_null_out[n->b]) { is_null_out[nid] = true; break; }
                int64_t a = i64_out[n->a], b = i64_out[n->b], r;
                bool ovf = (n->op == COP_I8_ADD) ? __builtin_add_overflow(a, b, &r) :
                           (n->op == COP_I8_SUB) ? __builtin_sub_overflow(a, b, &r) :
                                                   __builtin_mul_overflow(a, b, &r);
                if (ovf) cb_err_int8_ovf();
                i64_out[nid] = r;
                break;
            }
            case COP_F8_ADD:
            case COP_F8_SUB:
            case COP_F8_MUL:
            case COP_F8_DIV:
            {
                if (is_null_out[n->a] || is_null_out[n->b]) { is_null_out[nid] = true; break; }
                double a = f64_out[n->a], b = f64_out[n->b], r;
                if (n->op == COP_F8_ADD) r = a + b;
                else if (n->op == COP_F8_SUB) r = a - b;
                else if (n->op == COP_F8_MUL) r = a * b;
                else { if (b == 0.0) cb_err_div0(); r = a / b; }
                if (isinf(r) && !isinf(a) && !isinf(b)) cb_err_f8_ovf();
                f64_out[nid] = r;
                break;
            }
        }
    }
    return true;
}

static void
cb_eval_slow_tuple(CpBatchScanState *st, HeapTuple tup, TupleDesc tupdesc)
{
    const CbPlanSpec *sp = &st->spec;
    Datum vals[CB_MAX_COLS];
    bool  nulls[CB_MAX_COLS];
    int   natts = tupdesc->natts < CB_MAX_COLS ? tupdesc->natts : CB_MAX_COLS;
    heap_deform_tuple(tup, tupdesc, vals, nulls);
    for (int i = HeapTupleHeaderGetNatts(tup->t_data); i < natts; i++)
        nulls[i] = true;

    int64_t pi64[CB_MAX_EXPR_NODES];
    double  pf64[CB_MAX_EXPR_NODES];
    bool    pnull[CB_MAX_EXPR_NODES];
    if (sp->npreds > 0)
    {
        cb_eval_dag_scalar(&sp->pred_dag, vals, nulls, pi64, pf64, pnull);
        for (int pi = 0; pi < sp->npreds; pi++)
        {
            const CbPred *p = &sp->preds[pi];
            if (p->kind == CPRED_I32_RANGE)
            {
                if (nulls[p->att_a]) return;
                uint32_t d = (uint32_t) DatumGetInt32(vals[p->att_a]) - (uint32_t) p->lo_i32;
                if (!(p->incl ? (d <= p->span_u32) : (d < p->span_u32))) return;
            }
            else if (p->kind == CPRED_F64_RANGE)
            {
                if (nulls[p->att_a]) return;
                double v = DatumGetFloat8(vals[p->att_a]);
                if (!(cb_cmp_f64_pg(v, p->lo_f64, CCMP_GE) &&
                      cb_cmp_f64_pg(v, p->hi_f64, p->incl ? CCMP_LE : CCMP_LT)))
                    return;
            }
            else if (p->kind == CPRED_COL_I32_CONST)
            {
                if (nulls[p->att_a]) return;
                if (!cb_cmp_i64((int64_t) DatumGetInt32(vals[p->att_a]), (int64_t) p->lo_i32, p->cmp))
                    return;
            }
            else if (p->kind == CPRED_COL_I32_COL)
            {
                if (nulls[p->att_a] || nulls[p->att_b]) return;
                if (!cb_cmp_i64((int64_t) DatumGetInt32(vals[p->att_a]),
                                (int64_t) DatumGetInt32(vals[p->att_b]), p->cmp))
                    return;
            }
            else if (p->kind == CPRED_COL_F64_CONST)
            {
                if (nulls[p->att_a]) return;
                if (!cb_cmp_f64_pg(DatumGetFloat8(vals[p->att_a]), p->lo_f64, p->cmp))
                    return;
            }
            else
            {
                if (pnull[p->node_l] || pnull[p->node_r]) return;
                bool ok = (p->kind == CPRED_EXPR_F64)
                    ? cb_cmp_f64_pg(pf64[p->node_l], pf64[p->node_r], p->cmp)
                    : cb_cmp_i64(pi64[p->node_l], pi64[p->node_r], p->cmp);
                if (!ok) return;
            }
        }
    }

    /* Resolve group with exact NULL key tracking via null_mask */
    uint32_t gslot = 0;
    if (sp->ngrp_cols > 0)
    {
        int64_t keys[CB_MAX_GRP_COLS];
        uint8_t null_mask = 0;
        for (int k = 0; k < sp->ngrp_cols; k++)
        {
            int att = sp->grp_cols[k].attnum;
            if (nulls[att])
            {
                keys[k] = 0;
                null_mask |= (uint8_t)(1U << k);
            }
            else if (sp->grp_cols[k].ty == CTY_I32)
                keys[k] = (int64_t) DatumGetInt32(vals[att]);
            else
                keys[k] = DatumGetInt64(vals[att]);
        }
        gslot = cb_ht_find_or_insert(st, keys, null_mask);
    }

    int64_t ai64[CB_MAX_EXPR_NODES];
    double  af64[CB_MAX_EXPR_NODES];
    bool    anull[CB_MAX_EXPR_NODES];
    if (sp->agg_dag.nnodes > 0)
        cb_eval_dag_scalar(&sp->agg_dag, vals, nulls, ai64, af64, anull);

    CbGroupEntry *g = &st->ht[gslot];
    for (int ai = 0; ai < sp->naggs; ai++)
    {
        const CbAggSpec *as = &sp->aggs[ai];
        CbAggState *acc = &g->aggs[ai];
        if (as->kind == CAGG_COUNT_STAR)
        {
            acc->i64_val++;
            acc->has_val = true;
            continue;
        }
        if (anull[as->val_node])
            continue;
        switch (as->kind)
        {
            case CAGG_COUNT_EXPR:
                acc->i64_val++;
                acc->has_val = true;
                break;
            case CAGG_SUM_I32:
            {
                int64_t sum = acc->has_val ? acc->i64_val : 0;
                if (__builtin_add_overflow(sum, ai64[as->val_node], &sum))
                    cb_err_int8_ovf();
                acc->i64_val = sum;
                acc->has_val = true;
                break;
            }
            case CAGG_SUM_F64:
            case CAGG_AVG_F64:
            {
                double v = af64[as->val_node];
                double sum = acc->has_val ? (acc->f64_val + v) : v;
                if (isinf(sum) && !isinf(v)) cb_err_f8_ovf();
                acc->f64_val = sum;
                if (as->kind == CAGG_AVG_F64) acc->i64_val++;
                acc->has_val = true;
                break;
            }
            case CAGG_MIN_I32:
            case CAGG_MAX_I32:
            {
                int64_t v = ai64[as->val_node];
                if (!acc->has_val || (as->kind == CAGG_MIN_I32 ? (v < acc->i64_val) : (v > acc->i64_val)))
                {
                    acc->i64_val = v;
                    acc->has_val = true;
                }
                break;
            }
            case CAGG_MIN_F64:
            case CAGG_MAX_F64:
            {
                double v = af64[as->val_node];
                if (!acc->has_val || (as->kind == CAGG_MIN_F64 ? (cb_f8_total_cmp(v, acc->f64_val) < 0)
                                                               : (cb_f8_total_cmp(v, acc->f64_val) > 0)))
                {
                    acc->f64_val = v;
                    acc->has_val = true;
                }
                break;
            }
            default:
                break;
        }
    }
}

/* ============================================================================
 * Main Page-at-a-Time Heap Scan Driver
 * ============================================================================ */
static void
cb_run_full_scan(CpBatchScanState *st)
{
    Relation rel = st->rel;
    TupleDesc tupdesc = RelationGetDescr(rel);
    Snapshot snapshot = st->css.ss.ps.state->es_snapshot;
    BlockNumber nblocks = RelationGetNumberOfBlocks(rel);
    const CbPlanSpec *sp = &st->spec;

    /* Allocate vector scratch buffers once per query */
    int nbufs = sp->pred_dag.nnodes > sp->agg_dag.nnodes ? sp->pred_dag.nnodes : sp->agg_dag.nnodes;
    if (nbufs < 1) nbufs = 1;
    CbVecBuf *vbufs = (CbVecBuf *) palloc(sizeof(CbVecBuf) * (size_t) nbufs);

    const uint8_t *ptrs[CB_MAX_BATCH];
    uint16_t       sel[CB_MAX_BATCH];
    HeapTupleData  loctup;
    loctup.t_tableOid = RelationGetRelid(rel);

    bool mvcc_snap = (snapshot != NULL &&
                      snapshot->snapshot_type == SNAPSHOT_MVCC &&
                      !snapshot->takenDuringRecovery);

    /* Account sequential scan in pg_stat_user_tables */
    pgstat_count_heap_scan(rel);

    for (BlockNumber blkno = 0; blkno < nblocks; blkno++)
    {
        CHECK_FOR_INTERRUPTS();

        Buffer buf = ReadBufferExtended(rel, MAIN_FORKNUM, blkno, RBM_NORMAL, st->bstrategy);
        LockBuffer(buf, BUFFER_LOCK_SHARE);

        Page page = BufferGetPage(buf);
        OffsetNumber maxoff = PageGetMaxOffsetNumber(page);
        bool all_visible = mvcc_snap && PageIsAllVisible(page);

        st->stat_pages++;
        if (all_visible)
            st->stat_all_vis_pages++;

        int nbatch = 0;
        uint64_t page_slow = 0;
        for (OffsetNumber offnum = FirstOffsetNumber;
             offnum <= maxoff;
             offnum = OffsetNumberNext(offnum))
        {
            ItemId itemid = PageGetItemId(page, offnum);
            if (!ItemIdIsNormal(itemid))
                continue;
            HeapTupleHeader tuphdr = (HeapTupleHeader) PageGetItem(page, itemid);

            if (!all_visible)
            {
                loctup.t_len = ItemIdGetLength(itemid);
                loctup.t_data = tuphdr;
                ItemPointerSet(&loctup.t_self, blkno, offnum);
                if (!HeapTupleSatisfiesVisibility(&loctup, snapshot, buf))
                    continue;
            }

            if (__builtin_expect(!(tuphdr->t_infomask & HEAP_HASNULL) &&
                                 (int)(tuphdr->t_infomask2 & HEAP_NATTS_MASK) >= sp->max_attnum &&
                                 nbatch < CB_MAX_BATCH, 1))
            {
                ptrs[nbatch++] = (const uint8_t *) tuphdr + tuphdr->t_hoff;
            }
            else
            {
                loctup.t_len = ItemIdGetLength(itemid);
                loctup.t_data = tuphdr;
                ItemPointerSet(&loctup.t_self, blkno, offnum);
                cb_eval_slow_tuple(st, &loctup, tupdesc);
                st->stat_slow_rows++;
                page_slow++;
            }
        }

        if (nbatch > 0)
        {
            st->stat_fast_rows += (uint64_t) nbatch;
            int nsel = cb_filter_page(sp, ptrs, nbatch, sel, vbufs);
            if (st->css.ss.ps.instrument && nbatch > nsel)
                st->css.ss.ps.instrument->nfiltered1 += (double)(nbatch - nsel);
            if (nsel > 0)
                cb_accum_page(st, ptrs, sel, nsel, vbufs);
        }

        if ((nbatch > 0 || page_slow > 0) && pgstat_should_count_relation(rel))
            rel->pgstat_info->counts.tuples_returned += (PgStat_Counter)((uint64_t) nbatch + page_slow);

        UnlockReleaseBuffer(buf);
    }

    pfree(vbufs);
    st->executed = true;
    st->out_idx = 0;
}

/* ============================================================================
 * PostgreSQL CustomScan Callbacks
 * ============================================================================ */
static void
cp_batch_begin(CustomScanState *node, EState *estate, int eflags)
{
    CpBatchScanState *st = (CpBatchScanState *) node;
    CustomScan *cscan = (CustomScan *) node->ss.ps.plan;

    Oid   relid      = (Oid) intVal(linitial(cscan->custom_private));
    Index rti        = (Index) intVal(lsecond(cscan->custom_private));
    List *qual_list  = (List *) lthird(cscan->custom_private);
    List *orig_tlist = (List *) lfourth(cscan->custom_private);

    st->relid = relid;
    st->rel = table_open(relid, AccessShareLock);
    st->bstrategy = GetAccessStrategy(BAS_BULKREAD);

    if (!cb_build_plan_spec(&st->spec, relid, rti, RelationGetDescr(st->rel),
                            qual_list, orig_tlist))
        elog(ERROR, "pg_cpjit: failed to reconstruct CpBatchAgg plan spec");

    cb_ht_init(st);
    st->executed = false;
    st->out_idx = 0;
}

static TupleTableSlot *
cp_batch_exec(CustomScanState *node)
{
    CpBatchScanState *st = (CpBatchScanState *) node;
    if (!st->executed)
        cb_run_full_scan(st);

    if (st->out_idx >= st->ht_count)
        return NULL;

    uint32_t gslot = st->group_order[st->out_idx++];
    const CbGroupEntry *g = &st->ht[gslot];
    const CbPlanSpec *sp = &st->spec;

    TupleTableSlot *slot = node->ss.ss_ScanTupleSlot;
    ExecClearTuple(slot);

    for (int k = 0; k < sp->ngrp_cols; k++)
    {
        int oc = sp->grp_cols[k].out_col;
        if (g->null_mask & (1U << k))
        {
            slot->tts_isnull[oc] = true;
            slot->tts_values[oc] = (Datum) 0;
        }
        else
        {
            slot->tts_isnull[oc] = false;
            if (sp->grp_cols[k].ty == CTY_I32)
                slot->tts_values[oc] = Int32GetDatum((int32_t) g->keys[k]);
            else
                slot->tts_values[oc] = Int64GetDatum(g->keys[k]);
        }
    }

    for (int ai = 0; ai < sp->naggs; ai++)
    {
        const CbAggSpec *as = &sp->aggs[ai];
        const CbAggState *acc = &g->aggs[ai];
        int oc = as->out_col;

        if (as->kind == CAGG_COUNT_STAR || as->kind == CAGG_COUNT_EXPR)
        {
            slot->tts_isnull[oc] = false;
            slot->tts_values[oc] = Int64GetDatum(acc->i64_val);
        }
        else if (!acc->has_val)
        {
            slot->tts_isnull[oc] = true;
            slot->tts_values[oc] = (Datum) 0;
        }
        else
        {
            slot->tts_isnull[oc] = false;
            switch (as->kind)
            {
                case CAGG_SUM_I32:
                    slot->tts_values[oc] = Int64GetDatum(acc->i64_val);
                    break;
                case CAGG_MIN_I32:
                case CAGG_MAX_I32:
                    slot->tts_values[oc] = Int32GetDatum((int32_t) acc->i64_val);
                    break;
                case CAGG_SUM_F64:
                case CAGG_MIN_F64:
                case CAGG_MAX_F64:
                    slot->tts_values[oc] = Float8GetDatum(acc->f64_val);
                    break;
                case CAGG_AVG_F64:
                    slot->tts_values[oc] = Float8GetDatum(acc->f64_val / (double) acc->i64_val);
                    break;
                default:
                    slot->tts_isnull[oc] = true;
                    break;
            }
        }
    }

    ExecStoreVirtualTuple(slot);

    /* Apply optional projection (e.g. round(sum(...)::numeric, 4)) if present */
    if (node->ss.ps.ps_ProjInfo)
    {
        ExprContext *econtext = node->ss.ps.ps_ExprContext;
        ResetExprContext(econtext);
        econtext->ecxt_scantuple = slot;
        return ExecProject(node->ss.ps.ps_ProjInfo);
    }

    return slot;
}

static void
cp_batch_end(CustomScanState *node)
{
    CpBatchScanState *st = (CpBatchScanState *) node;
    if (st->bstrategy)
    {
        FreeAccessStrategy(st->bstrategy);
        st->bstrategy = NULL;
    }
    if (st->rel)
    {
        table_close(st->rel, AccessShareLock);
        st->rel = NULL;
    }
}

static void
cp_batch_rescan(CustomScanState *node)
{
    CpBatchScanState *st = (CpBatchScanState *) node;
    st->executed = false;
    st->out_idx = 0;
    st->stat_pages = 0;
    st->stat_all_vis_pages = 0;
    st->stat_fast_rows = 0;
    st->stat_slow_rows = 0;
    if (st->ht)
    {
        pfree(st->ht);
        pfree(st->group_order);
        cb_ht_init(st);
    }
}

static void
cp_batch_explain(CustomScanState *node, List *ancestors, ExplainState *es)
{
    CpBatchScanState *st = (CpBatchScanState *) node;
    char buf[160];
    if (es->analyze)
    {
        snprintf(buf, sizeof(buf),
                 "Page-Batch NEON SIMD (pages=%llu, all_vis=%llu, fast_rows=%llu, slow_rows=%llu, groups=%u)",
                 (unsigned long long) st->stat_pages,
                 (unsigned long long) st->stat_all_vis_pages,
                 (unsigned long long) st->stat_fast_rows,
                 (unsigned long long) st->stat_slow_rows,
                 st->ht_count);
    }
    else
    {
        snprintf(buf, sizeof(buf), "Page-Batch NEON SIMD (preds=%d, aggs=%d, grp_cols=%d)",
                 st->spec.npreds, st->spec.naggs, st->spec.ngrp_cols);
    }
    ExplainPropertyText("Batch Engine", buf, es);
}

static const CustomExecMethods cp_batch_exec_methods = {
    .CustomName      = "CpBatchAgg",
    .BeginCustomScan = cp_batch_begin,
    .ExecCustomScan  = cp_batch_exec,
    .EndCustomScan   = cp_batch_end,
    .ReScanCustomScan = cp_batch_rescan,
    .ExplainCustomScan = cp_batch_explain
};

static Node *
cp_batch_create_scan_state(CustomScan *cscan)
{
    CpBatchScanState *st = (CpBatchScanState *) newNode(sizeof(CpBatchScanState), T_CustomScanState);
    st->css.methods = &cp_batch_exec_methods;
    return (Node *) st;
}

static const CustomScanMethods cp_batch_scan_methods = {
    .CustomName            = "CpBatchAgg",
    .CreateCustomScanState = cp_batch_create_scan_state
};

static Plan *
cp_batch_plan_custom_path(PlannerInfo *root, RelOptInfo *rel,
                          CustomPath *best_path, List *tlist,
                          List *clauses, List *custom_plans)
{
    CustomScan *cscan = makeNode(CustomScan);
    cscan->scan.scanrelid = 0;
    cscan->scan.plan.targetlist = tlist;
    cscan->scan.plan.qual = NIL;
    cscan->flags = best_path->flags;
    cscan->custom_plans = NIL;
    cscan->custom_exprs = NIL;
    cscan->custom_relids = NULL;
    cscan->methods = &cp_batch_scan_methods;

    /* 4th element of custom_private is the bare [Var..., Aggref...] list;
     * expose it as custom_scan_tlist so setrefs.c automatically rewrites
     * outer expressions like round(sum(...)::numeric, 4) to INDEX_VAR! */
    List *bare_exprs = (List *) lfourth(best_path->custom_private);
    List *orig_tlist = NIL;
    AttrNumber resno = 1;
    ListCell *lc;
    foreach(lc, bare_exprs)
    {
        Expr *ex = (Expr *) lfirst(lc);
        orig_tlist = lappend(orig_tlist, makeTargetEntry(copyObject(ex), resno++, NULL, false));
    }
    cscan->custom_scan_tlist = copyObject(orig_tlist);
    cscan->custom_private = list_make4(copyObject(linitial(best_path->custom_private)),
                                       copyObject(lsecond(best_path->custom_private)),
                                       copyObject(lthird(best_path->custom_private)),
                                       orig_tlist);

    return &cscan->scan.plan;
}

static const CustomPathMethods cp_batch_path_methods = {
    .CustomName     = "CpBatchAgg",
    .PlanCustomPath = cp_batch_plan_custom_path
};

/* ============================================================================
 * Planner Hook: UPPERREL_GROUP_AGG -> Propose CpBatchAgg CustomPath
 * ============================================================================ */
static void
cpjit_upper_paths_hook(PlannerInfo *root, UpperRelationKind stage,
                       RelOptInfo *input_rel, RelOptInfo *output_rel,
                       void *extra)
{
    if (prev_create_upper_paths_hook)
        prev_create_upper_paths_hook(root, stage, input_rel, output_rel, extra);

    if (!cpjit_batch_scan_enabled || stage != UPPERREL_GROUP_AGG || !extra)
        return;

    Query *parse = root->parse;
    /* Zero-cost fast exit for non-aggregate OLTP queries */
    if (!parse->hasAggs && parse->groupClause == NIL)
        return;

    GroupPathExtraData *gd = (GroupPathExtraData *) extra;
    if (gd->havingQual != NULL)
        return;

    if (parse->groupingSets != NIL || parse->distinctClause != NIL ||
        parse->hasWindowFuncs || parse->hasTargetSRFs || parse->hasSubLinks)
        return;

    if (input_rel->reloptkind != RELOPT_BASEREL ||
        bms_num_members(input_rel->relids) != 1)
        return;

    /* NEVER hijack index scans! Only compete when the base relation's cheapest
     * access path is a sequential scan (not IndexScan / IndexOnlyScan / Bitmap). */
    if (!input_rel->cheapest_total_path ||
        input_rel->cheapest_total_path->pathtype != T_SeqScan)
        return;

    Index rti = bms_singleton_member(input_rel->relids);
    RangeTblEntry *rte = planner_rt_fetch(rti, root);
    if (!rte || rte->rtekind != RTE_RELATION || rte->inh || rte->securityQuals != NIL)
        return;

    /* Require every GROUP BY clause to be a bare Var on rti (not e.g. grp % 4) */
    List *group_exprs = NIL;
    ListCell *glc;
    foreach(glc, parse->groupClause)
    {
        SortGroupClause *sgc = (SortGroupClause *) lfirst(glc);
        Node *gexpr = get_sortgroupclause_expr(sgc, parse->targetList);
        if (gexpr && IsA(gexpr, RelabelType))
            gexpr = (Node *) ((RelabelType *) gexpr)->arg;
        if (!gexpr || !IsA(gexpr, Var) || (Index) ((Var *) gexpr)->varno != rti)
            return;
        group_exprs = lappend(group_exprs, gexpr);
    }

    /* Extract bare group Vars and Aggrefs from output_rel->reltarget->exprs
     * (handles outer wrappers like round(sum(x)::numeric, 4) automatically!) */
    List *raw_vars = pull_var_clause((Node *) output_rel->reltarget->exprs,
                                     PVC_INCLUDE_AGGREGATES | PVC_RECURSE_PLACEHOLDERS);
    List *bare_exprs = NIL;
    ListCell *lc;
    foreach(lc, raw_vars)
    {
        Node *n = (Node *) lfirst(lc);
        if (!list_member(bare_exprs, n))
            bare_exprs = lappend(bare_exprs, copyObject(n));
    }
    if (bare_exprs == NIL)
        return;

    Relation rel = table_open(rte->relid, NoLock);
    bool eligible = (rel->rd_rel->relkind == RELKIND_RELATION &&
                     rel->rd_rel->relam == HEAP_TABLE_AM_OID);

    CbPlanSpec probe;
    if (eligible)
    {
        eligible = cb_build_plan_spec(&probe, rte->relid, rti, RelationGetDescr(rel),
                                      input_rel->baserestrictinfo,
                                      bare_exprs);
    }
    /* Ensure groupClause count matches our lifted group cols */
    if (eligible && list_length(parse->groupClause) != probe.ngrp_cols)
        eligible = false;

    /* Estimate group cardinality via PG's own estimate_num_groups() and enforce
     * work_mem bound so high-cardinality GROUP BY uses PG's disk-spilling HashAgg! */
    double est_groups = 1.0;
    if (eligible && probe.ngrp_cols > 0)
    {
        double in_rows = input_rel->rows > 0.0 ? input_rel->rows :
                         (input_rel->tuples > 0.0 ? input_rel->tuples : 1000.0);
        est_groups = estimate_num_groups(root, group_exprs, in_rows, NULL, NULL);
        if (rel->rd_rel->reltuples < 0 && in_rows > est_groups)
            est_groups = in_rows;
        double max_mem = (double) work_mem * 1024.0;
        if (est_groups * 2.0 * (double) sizeof(CbGroupEntry) > max_mem)
            eligible = false;
    }

    table_close(rel, NoLock);

    if (!eligible)
        return;

    /* Extract plain qual Exprs (without RestrictInfo wrappers) for custom_private */
    List *qual_exprs = NIL;
    foreach(lc, input_rel->baserestrictinfo)
    {
        RestrictInfo *rinfo = (RestrictInfo *) lfirst(lc);
        qual_exprs = lappend(qual_exprs, copyObject(rinfo->clause));
    }

    CustomPath *cpath = makeNode(CustomPath);
    cpath->path.pathtype = T_CustomScan;
    cpath->path.parent = output_rel;
    cpath->path.pathtarget = output_rel->reltarget;
    cpath->path.param_info = NULL;
    cpath->path.parallel_aware = false;
    cpath->path.parallel_safe = false;
    cpath->path.parallel_workers = 0;
    cpath->path.rows = est_groups;

    /* Real PG cost model: identical sequential I/O cost (seq_page_cost * pages),
     * plus measured page-batch NEON CPU cost (~15% of tuple-at-a-time CPU cost). */
    double pages    = (double) input_rel->pages;
    double tuples   = (input_rel->tuples > 0.0) ? input_rel->tuples : 1.0;
    double out_rows = est_groups;
    Cost disk_cost  = seq_page_cost * pages;
    Cost cpu_cost   = tuples * (cpu_tuple_cost * 0.15 + cpu_operator_cost * 0.10 * probe.npreds)
                      + out_rows * cpu_tuple_cost;
    if (!enable_seqscan)
        disk_cost += disable_cost;

    cpath->path.startup_cost = disk_cost + cpu_cost;
    cpath->path.total_cost   = disk_cost + cpu_cost + out_rows * cpu_tuple_cost;

    cpath->flags = 0;
    cpath->custom_paths = NIL;
    cpath->custom_restrictinfo = NIL;
    cpath->custom_private = list_make4(makeInteger((int) rte->relid),
                                       makeInteger((int) rti),
                                       qual_exprs,
                                       bare_exprs);
    cpath->methods = &cp_batch_path_methods;

    add_path(output_rel, &cpath->path);
}

void
cpjit_batch_scan_init(void)
{
    static bool initialized = false;
    if (initialized)
        return;
    initialized = true;

    DefineCustomBoolVariable("pg_cpjit.batch_scan",
                             "Enable Tier 3 Page-Batch CustomScan + NEON SIMD aggregate engine.",
                             NULL,
                             &cpjit_batch_scan_enabled,
                             true,
                             PGC_USERSET,
                             0,
                             NULL, NULL, NULL);

    RegisterCustomScanMethods(&cp_batch_scan_methods);

    prev_create_upper_paths_hook = create_upper_paths_hook;
    create_upper_paths_hook = cpjit_upper_paths_hook;
}
