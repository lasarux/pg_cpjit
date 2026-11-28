/* ============================================================================
 * pg_cpjit — Specialized Fixed-Width Heap Tuple Deformer
 * Precomputes exact byte offsets per TupleDesc for the leading fixed-width
 * NOT NULL prefix; falls back seamlessly to slot_getsomeattrs_int() whenever
 * HEAP_HASNULL is set, the tuple is shorter, or varlena/non-heap slots appear.
 * ============================================================================ */
#include "deform.h"
#include "access/htup_details.h"
#include "utils/memutils.h"

CpDeformPlan *
cpjit_build_deform_plan(MemoryContext mcxt, TupleDesc desc, int natts)
{
    if (!desc || natts <= 0)
        return NULL;

    int prefix = 0;
    int off = 0;
    int limit = natts < CPJIT_MAX_FAST_COLS ? natts : CPJIT_MAX_FAST_COLS;
    if (limit > desc->natts)
        limit = desc->natts;

    CpDeformPlan tmp;
    tmp.natts = natts;
    tmp.fast_prefix = 0;

    for (int i = 0; i < limit; i++)
    {
        Form_pg_attribute att = TupleDescAttr(desc, i);
        if (att->attisdropped || att->attlen <= 0 || !att->attbyval)
            break;
        if (att->attlen != 1 && att->attlen != 2 && att->attlen != 4 && att->attlen != 8)
            break;
        off = att_align_nominal(off, att->attalign);
        if (off > 65535)
            break;
        tmp.col_off[i] = (uint16_t) off;
        tmp.col_len[i] = (uint8_t) att->attlen;
        tmp.col_byval[i] = 1;
        off += att->attlen;
        prefix++;
    }

    if (prefix == 0)
        return NULL;

    tmp.fast_prefix = prefix;
    CpDeformPlan *plan = (CpDeformPlan *) MemoryContextAlloc(mcxt, sizeof(CpDeformPlan));
    *plan = tmp;
    return plan;
}

void
cpjit_deform_fast(TupleTableSlot *slot, int natts, void *plan_ptr)
{
    CpDeformPlan *plan = (CpDeformPlan *) plan_ptr;
    if (__builtin_expect(
            plan != NULL &&
            (TTS_IS_BUFFERTUPLE(slot) || TTS_IS_HEAPTUPLE(slot)) &&
            slot->tts_nvalid < plan->fast_prefix,
            1))
    {
        HeapTupleTableSlot *hslot = (HeapTupleTableSlot *) slot;
        HeapTuple tup = hslot->tuple;
        if (__builtin_expect(tup != NULL, 1))
        {
            HeapTupleHeader tuphdr = tup->t_data;
            bool hasnulls = HeapTupleNoNulls(tup) ? false : true;
            int tup_natts = HeapTupleHeaderGetNatts(tuphdr);
            if (__builtin_expect(!hasnulls && tup_natts >= plan->fast_prefix, 1))
            {
                const char *tp = (const char *) tuphdr + tuphdr->t_hoff;
                Datum *values = slot->tts_values;
                bool  *isnull = slot->tts_isnull;
                int n = plan->fast_prefix;
                for (int i = slot->tts_nvalid; i < n; i++)
                {
                    const char *p = tp + plan->col_off[i];
                    isnull[i] = false;
                    switch (plan->col_len[i])
                    {
                        case 4:
                            values[i] = Int32GetDatum(*(const int32 *) p);
                            break;
                        case 8:
                            values[i] = Int64GetDatum(*(const int64 *) p);
                            break;
                        case 2:
                            values[i] = Int16GetDatum(*(const int16 *) p);
                            break;
                        default:
                            values[i] = CharGetDatum(*(const char *) p);
                            break;
                    }
                }
                slot->tts_nvalid = n;
                /* Always update hslot->off so any subsequent partial fetch
                   (e.g. a Join/Agg node requesting more cols) resumes cleanly! */
                hslot->off = plan->col_off[n - 1] + plan->col_len[n - 1];
                if (n < natts)
                    slot_getsomeattrs_int(slot, natts);
                return;
            }
        }
    }
    slot_getsomeattrs_int(slot, natts);
}
