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
} CpJitContext;

bool cpjit_compile_expr_impl(CpJitContext *ctx, ExprState *state);

#endif /* PG_CPJIT_PATCHER_H */
