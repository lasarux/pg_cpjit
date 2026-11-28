/* ============================================================================
 * pg_cpjit — PostgreSQL 16–18 Pluggable JIT Provider Entry Point
 * Usage:
 *   SET jit_provider = 'pg_cpjit';
 *   SET jit = on;
 *   SET jit_above_cost = 0;
 * ============================================================================ */
#include "postgres.h"
#include "fmgr.h"
#include "jit/jit.h"
#include "nodes/execnodes.h"
#include "utils/guc.h"
#include "utils/memutils.h"

#include "batch_scan.h"
#include "patcher.h"

PG_MODULE_MAGIC;

/* Tier 2 dataflow upgrade enable flag (GUC: pg_cpjit.tier2) */
bool cpjit_tier2_enabled = true;

/* Standard extension init (runs via shared_preload_libraries = 'pg_cpjit' or LOAD 'pg_cpjit') */
PGDLLEXPORT void
_PG_init(void)
{
    cpjit_batch_scan_init();

    DefineCustomBoolVariable("pg_cpjit.tier2",
                             "Enable Tier 2 dataflow code generation for non-trivial expressions.",
                             NULL,
                             &cpjit_tier2_enabled,
                             true,
                             PGC_USERSET,
                             0,
                             NULL, NULL, NULL);
}

/* Track active contexts so reset_after_error can release leaked slabs cleanly */
static CpJitContext *active_contexts = NULL;

static CpJitContext *
cpjit_create_context(int flags)
{
    CpJitContext *ctx = (CpJitContext *) MemoryContextAllocZero(TopMemoryContext,
                                                                sizeof(CpJitContext));
    ctx->base.flags = flags;
    cpjit_mem_init(&ctx->mem);
    ctx->deform_mcxt = AllocSetContextCreate(TopMemoryContext,
                                             "pg_cpjit deform",
                                             ALLOCSET_SMALL_SIZES);
    ctx->next_active = active_contexts;
    active_contexts = ctx;
    return ctx;
}

static void
cpjit_release_context(JitContext *context)
{
    CpJitContext *ctx = (CpJitContext *) context;
    if (!ctx)
        return;

    /* Unlink from active_contexts list */
    CpJitContext **pp = &active_contexts;
    while (*pp)
    {
        if (*pp == ctx)
        {
            *pp = ctx->next_active;
            break;
        }
        pp = &(*pp)->next_active;
    }

    cpjit_mem_free_all(&ctx->mem);
    if (ctx->deform_mcxt)
    {
        MemoryContextDelete(ctx->deform_mcxt);
        ctx->deform_mcxt = NULL;
    }
    /* PostgreSQL's jit_release_context() calls pfree(context) immediately
     * after invoking provider.release_context(context). Do NOT double-free! */
}

static void
cpjit_reset_after_error(void)
{
    /* Nothing corrupts global state during compile, and PG calls release_context
       via FreeExecutorState on abort; ensure W^X is back in exec mode on macOS! */
#if defined(__APPLE__)
    cpjit_mem_exec_enable(NULL, 0);
#endif
}

static bool
cpjit_compile_expr(ExprState *state)
{
    PlanState *parent = state->parent;
    if (!parent || !parent->state)
        return false;

    EState *estate = parent->state;
    if (!(estate->es_jit_flags & PGJIT_EXPR))
        return false;

    CpJitContext *ctx = (CpJitContext *) estate->es_jit;
    if (!ctx)
    {
        ctx = cpjit_create_context(estate->es_jit_flags);
        estate->es_jit = &ctx->base;
    }

    return cpjit_compile_expr_impl(ctx, state);
}

/* PostgreSQL JIT Provider Initialization Entry Point */
PGDLLEXPORT void
_PG_jit_provider_init(JitProviderCallbacks *cb)
{
    cb->reset_after_error = cpjit_reset_after_error;
    cb->release_context   = cpjit_release_context;
    cb->compile_expr      = cpjit_compile_expr;
}
