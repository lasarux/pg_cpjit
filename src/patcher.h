#ifndef PG_CPJIT_PATCHER_H
#define PG_CPJIT_PATCHER_H

#include "postgres.h"
#include "executor/execExpr.h"
#include "jit/jit.h"
#include "jit_mem.h"

typedef struct CpJitContext
{
    JitContext    base;     /* MUST be first field (cast from/to JitContext*) */
    CpJitMemPool  mem;
    MemoryContext deform_mcxt;
    struct CpJitContext *next_active;
    /* Set by dataflow.c when a Tier 2 function replaced the Tier 1 one. */
    bool tier2_installed;
    size_t tier2_bytes;
    size_t tier2_fb_off;     /* byte offset of the tier1-fallback literal slot */
    bool reuse_tier2;        /* cache hit: compile Tier 1 only, reuse cached Tier 2 */
} CpJitContext;

bool cpjit_compile_expr_impl(CpJitContext *ctx, ExprState *state);

/* Defined in pg_cpjit.c; GUC: pg_cpjit.tier2 */
extern bool cpjit_tier2_enabled;

#endif /* PG_CPJIT_PATCHER_H */
