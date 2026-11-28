#ifndef PG_CPJIT_DATAFLOW_H
#define PG_CPJIT_DATAFLOW_H

#include "patcher.h"

/*
 * Tier 2: PyFabric-inspired FPGA Dataflow DAG Compiler (ARM64).
 *
 * Applies four hardware-synthesis techniques directly to PostgreSQL ExprState:
 *   1. Wire Routing + Hash-Consing CSE (register-to-register DAG, zero RAM mailboxes)
 *   2. On-Demand Direct Tuple Slicing (reads [tp, #col_off] lazily, skips rejected cols)
 *   3. Branchless MUX/LUT Predicates (fused range checks & CCMP/FCCMP chains)
 *   4. Transactional DSP/PerGroup Fusion (inlined COUNT/SUM/AVG with atomic fallback)
 *
 * Returns true if compiled and installed into state->evalfunc (embedding `tier1_fallback`
 * as the atomic cold fallback for NULLs, virtual slots, group init, NaN, and overflow).
 * Returns false to let Tier 1 Copy-and-Patch handle the expression.
 */
bool cpjit_try_compile_dataflow(CpJitContext *ctx,
                                ExprState *state,
                                uint8_t *tier1_fallback);

#endif /* PG_CPJIT_DATAFLOW_H */
