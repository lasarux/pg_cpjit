#ifndef PG_CPJIT_DEFORM_H
#define PG_CPJIT_DEFORM_H

#include "postgres.h"
#include "access/tupdesc.h"
#include "executor/tuptable.h"

#define CPJIT_MAX_FAST_COLS 32

typedef struct CpDeformPlan
{
    int      natts;                     /* total requested natts */
    int      fast_prefix;               /* leading fixed-width non-dropped cols */
    uint16_t col_off[CPJIT_MAX_FAST_COLS];
    uint8_t  col_len[CPJIT_MAX_FAST_COLS];  /* 1, 2, 4, or 8 */
    uint8_t  col_byval[CPJIT_MAX_FAST_COLS];
} CpDeformPlan;

CpDeformPlan *cpjit_build_deform_plan(MemoryContext mcxt, TupleDesc desc, int natts);
void          cpjit_deform_fast(TupleTableSlot *slot, int natts, void *plan_ptr);

#endif /* PG_CPJIT_DEFORM_H */
