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
#include "executor/execExpr.h"
#include "nodes/execnodes.h"
#include "utils/guc.h"
#include "utils/memutils.h"

#include <string.h>

#include "batch_scan.h"
#include "patcher.h"

PG_MODULE_MAGIC;

/* Tier 2 dataflow upgrade enable flag (GUC: pg_cpjit.tier2) */
bool cpjit_tier2_enabled = true;

/* Backend-local cache of compiled Tier 2 dataflow functions.
 *
 * Tier 2 code only embeds global constants (TTSOps, literals, the fallback
 * function) and derives everything else from (state, econtext) at runtime,
 * so it is safe to reuse across executions of the same cached plan.
 * A fresh ExprState is rebuilt on every executor start even for prepared
 * statements, so without this cache the compile cost is paid every time. */
#define CPJIT_CODE_CACHE_MAX 256

typedef struct CpCodeCacheEntry
{
    uint64_t  key;
    uint8_t  *code;         /* copy owned by cp_cache_mem */
    size_t    nbytes;
    size_t    fb_off;       /* tier1-fallback literal slot in the copy */
    bool      valid;
} CpCodeCacheEntry;

/*
 * Stable cold fallback for cached Tier 2 copies.
 *
 * The fallback target must stay live for the lifetime of the cached bytes, so
 * it cannot be that execution's Tier 1 function (freed with its JitContext).
 * This C function has the same ABI as ExprStateEvalFunc -- the x86-64 entry
 * convention is exactly (rdi=state, rsi=econtext, rdx=isNull) -- and simply
 * swaps the evaluator to PostgreSQL's interpreter for the current execution.
 * On ARM64 the emitter's trampoline passes (x0=state, x1=econtext, x2=isNull)
 * before branching here, which matches the AAPCS64 equivalent.
 */
static Datum
cpjit_interp_fallback(ExprState *state, ExprContext *econtext, bool *isNull)
{
    ExecReadyInterpretedExpr(state);
    return state->evalfunc(state, econtext, isNull);
}

static CpCodeCacheEntry cp_code_cache[CPJIT_CODE_CACHE_MAX];
static int             cp_code_cache_next = 0;
static bool            cpjit_code_cache_enabled = true;
static CpJitMemPool    cp_cache_mem;   /* persistent; never freed per query */

static uint64_t
cpjit_expr_key(const ExprState *state)
{
    uint64_t h = 1469598103934665603ULL;   /* FNV-1a 64-bit */
#define CP_MIX(v) do { h ^= (uint64_t)(v); h *= 1099511628211ULL; } while (0)
    CP_MIX((uintptr_t) state->expr);
    CP_MIX(state->parent ? (uintptr_t) state->parent->plan : 0);
    CP_MIX((uint32_t) state->steps_len);
    for (int i = 0; i < state->steps_len; i++)
        CP_MIX((uint32_t) state->steps[i].opcode);
#undef CP_MIX
    return h;
}

static CpCodeCacheEntry *
cpjit_cache_lookup(uint64_t key)
{
    for (int i = 0; i < CPJIT_CODE_CACHE_MAX; i++)
        if (cp_code_cache[i].valid && cp_code_cache[i].key == key)
            return &cp_code_cache[i];
    return NULL;
}

static void
cpjit_cache_insert(uint64_t key, ExprStateEvalFunc fn, size_t nbytes,
                   size_t fb_off)
{
    int      slot = cp_code_cache_next++ % CPJIT_CODE_CACHE_MAX;
    uint8_t *p = cpjit_mem_alloc(&cp_cache_mem, nbytes);

    if (!p)
        return;
    cpjit_mem_write_enable(p, nbytes);
    memcpy(p, (const void *) fn, nbytes);
    /* Re-point the cached copy's fallback literal at the stable C fallback.
     * Patching here keeps the non-cached path (Tier 1 as cold fallback)
     * untouched. */
    if (fb_off + 8 <= nbytes)
    {
        uintptr_t fb = (uintptr_t) cpjit_interp_fallback;
        memcpy(p + fb_off, &fb, 8);
    }
    cpjit_mem_exec_enable(p, nbytes);
    elog(DEBUG1, "[cpjit] code_cache insert key=%llu bytes=%zu fb_off=%zu",
         (unsigned long long) key, nbytes, fb_off);
    cp_code_cache[slot].key = key;
    cp_code_cache[slot].code = p;
    cp_code_cache[slot].nbytes = nbytes;
    cp_code_cache[slot].fb_off = fb_off;
    cp_code_cache[slot].valid = true;
}

/* Standard extension init (runs via shared_preload_libraries = 'pg_cpjit' or LOAD 'pg_cpjit') */
PGDLLEXPORT void
_PG_init(void)
{
    cpjit_batch_scan_init();
    cpjit_mem_init(&cp_cache_mem);

    DefineCustomBoolVariable("pg_cpjit.code_cache",
                             "Cache compiled Tier 2 functions across executions of a cached plan.",
                             NULL,
                             &cpjit_code_cache_enabled,
                             true,
                             PGC_USERSET,
                             0,
                             NULL, NULL, NULL);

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

    uint64_t key = cpjit_expr_key(state);
    if (cpjit_code_cache_enabled)
    {
        CpCodeCacheEntry *ent = cpjit_cache_lookup(key);
        if (ent)
        {
            /* The cached bytes are safe to share across executions: every
             * literal is either a global constant or the stable interpreter
             * fallback patched in at insert time, and the code derives all
             * per-execution state from (state, econtext) at runtime. */
            uint8_t *p = cpjit_mem_alloc(&ctx->mem, ent->nbytes);
            if (!p)
                return cpjit_compile_expr_impl(ctx, state); /* no room: compile fresh */
            cpjit_mem_write_enable(p, ent->nbytes);
            memcpy(p, ent->code, ent->nbytes);
            cpjit_mem_exec_enable(p, ent->nbytes);
            state->evalfunc = (ExprStateEvalFunc) p;
            state->evalfunc_private = ctx;
            elog(DEBUG1, "[cpjit] code_cache hit key=%llu bytes=%zu fb_off=%zu",
                 (unsigned long long) key, ent->nbytes, ent->fb_off);
            return true;
        }
    }

    bool ok = cpjit_compile_expr_impl(ctx, state);
    if (ok && cpjit_code_cache_enabled && ctx->tier2_installed && ctx->tier2_bytes)
        cpjit_cache_insert(key, state->evalfunc, ctx->tier2_bytes, ctx->tier2_fb_off);
    return ok;
}
/* PostgreSQL JIT Provider Initialization Entry Point */
PGDLLEXPORT void
_PG_jit_provider_init(JitProviderCallbacks *cb)
{
    cb->reset_after_error = cpjit_reset_after_error;
    cb->release_context   = cpjit_release_context;
    cb->compile_expr      = cpjit_compile_expr;
}
