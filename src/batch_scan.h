#ifndef PG_CPJIT_BATCH_SCAN_H
#define PG_CPJIT_BATCH_SCAN_H

#include "postgres.h"

/*
 * Tier 3: Page-Batch CustomScan + ARM64 NEON SIMD Aggregate Engine.
 * Registers GUC `pg_cpjit.batch_scan`, CustomScanMethods (`CpBatchAgg`),
 * and `create_upper_paths_hook` during `_PG_init()`.
 */
void cpjit_batch_scan_init(void);

#endif /* PG_CPJIT_BATCH_SCAN_H */
