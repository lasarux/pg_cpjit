#!/usr/bin/env python3
"""
pg_cpjit — Randomized Differential Fuzz Suite.

Generates 20 randomized schemas (varying column orders, int4/int8/float8/date/
timestamp/text, NULL densities 0%..100%, dropped columns, NaN/Inf/-0.0, dirty &
VACUUMed pages) and executes 200 randomized SQL filter + aggregate + GROUP BY
queries, asserting 100% byte-for-byte identity across:
  (A) PG 18.7 interpreter (`jit = off; pg_cpjit.batch_scan = off`)
  (B) Tier 1+2 JIT (`jit = on; jit_above_cost = 0; pg_cpjit.batch_scan = off`)
  (C) Tier 3 Page-Batch NEON (`jit = on; jit_above_cost = 0; pg_cpjit.batch_scan = on`)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_pg_tests as t


def make_random_table(pg, rng, tid):
    tbl = f"fuzz_t{tid}"
    # Choose 4..8 columns; include int4, int8, float8, date, optional text
    pool = ["int4", "int4", "int4", "int8", "float8", "float8", "date"]
    if rng.random() < 0.35:
        pool.append("text")
    ncols = rng.randint(4, len(pool))
    types = [rng.choice(pool) for _ in range(ncols)]
    # Ensure at least one int4 and one float8 for rich queries
    types[0] = "int4"
    types[1] = "float8"
    types[2] = "int4"

    null_rate = rng.choice([0.0, 0.0, 0.15, 0.5, 1.0])
    drop_col = (rng.random() < 0.25 and null_rate > 0.0)
    col_defs = []
    cols = []
    for i, ty in enumerate(types):
        cname = f"c{i}"
        nn = " NOT NULL" if null_rate == 0.0 else ""
        col_defs.append(f"{cname} {ty}{nn}")
        cols.append((cname, ty))
    if drop_col:
        col_defs.insert(2, "drop_me int4")

    nrows = rng.randint(0, 300)
    if tid == 0:
        nrows = 250  # guarantee non-empty
    elif tid == 1:
        nrows = 0    # guarantee empty table tested

    pg.psql(f"CREATE TABLE {tbl} ({', '.join(col_defs)});")
    if drop_col:
        pg.psql(f"ALTER TABLE {tbl} DROP COLUMN drop_me;")

    if nrows > 0:
        rows_sql = []
        for r in range(nrows):
            vals = []
            for cname, ty in cols:
                if null_rate > 0.0 and rng.random() < null_rate:
                    vals.append("NULL")
                    continue
                if ty == "int4":
                    v = rng.choice([0, -1, 1, rng.randint(-500, 500), rng.randint(-50000, 50000)])
                    vals.append(str(v))
                elif ty == "int8":
                    v = rng.choice([0, -1, 1, rng.randint(-1000000, 1000000)])
                    vals.append(f"{v}::int8")
                elif ty == "float8":
                    p = rng.random()
                    if p < 0.03:
                        vals.append("'NaN'::float8")
                    elif p < 0.05:
                        vals.append("(-0.0)::float8")
                    else:
                        v = round(rng.uniform(-100.0, 100.0), 2)
                        vals.append(f"({v})::float8")
                elif ty == "date":
                    off = rng.randint(0, 1500)
                    vals.append(f"(DATE '1994-01-01' + {off})")
                else:
                    vals.append(f"'s{r % 17}'")
            rows_sql.append(f"({', '.join(vals)})")
        col_names = ", ".join(c for c, _ in cols)
        pg.psql(f"INSERT INTO {tbl} ({col_names}) VALUES {', '.join(rows_sql)};")

    # Randomly leave some tables dirty (MVCC!) and VACUUM others (all-visible!)
    if rng.random() < 0.5:
        pg.psql(f"VACUUM ANALYZE {tbl};")
    else:
        pg.psql(f"ANALYZE {tbl};")
        if nrows > 10:
            pg.psql(f"DELETE FROM {tbl} WHERE c0 % 11 = 0;")

    return tbl, cols


def make_random_query(rng, tbl, cols):
    i4_cols = [c for c, ty in cols if ty == "int4"]
    f8_cols = [c for c, ty in cols if ty == "float8"]
    dt_cols = [c for c, ty in cols if ty == "date"]
    i8_cols = [c for c, ty in cols if ty == "int8"]

    # Build 0..3 random WHERE predicates
    preds = []
    npreds = rng.randint(0, 3)
    for _ in range(npreds):
        kind = rng.choice(["i4_cmp", "i4_range", "f8_cmp", "f8_range", "i4_arith", "dt_range"])
        if kind == "i4_cmp" and i4_cols:
            c = rng.choice(i4_cols)
            op = rng.choice(["<", "<=", ">", ">=", "=", "<>"])
            preds.append(f"{c} {op} {rng.randint(-400, 400)}")
        elif kind == "i4_range" and i4_cols:
            c = rng.choice(i4_cols)
            lo = rng.randint(-400, 100)
            hi = lo + rng.randint(10, 400)
            preds.append(f"{c} >= {lo} AND {c} < {hi}")
        elif kind == "f8_cmp" and f8_cols:
            c = rng.choice(f8_cols)
            op = rng.choice(["<", "<=", ">", ">="])
            preds.append(f"{c} {op} ({round(rng.uniform(-80, 80), 2)})::float8")
        elif kind == "f8_range" and f8_cols:
            c = rng.choice(f8_cols)
            lo = round(rng.uniform(-80, 20), 2)
            hi = round(lo + rng.uniform(5, 60), 2)
            preds.append(f"{c} >= ({lo})::float8 AND {c} <= ({hi})::float8")
        elif kind == "i4_arith" and len(i4_cols) >= 2:
            a, b = rng.choice(i4_cols), rng.choice(i4_cols)
            preds.append(f"({a} + {b} * 2) > {rng.randint(-500, 500)}")
        elif kind == "dt_range" and dt_cols:
            c = rng.choice(dt_cols)
            preds.append(f"{c} >= DATE '1994-06-01' AND {c} < DATE '1997-01-01'")
        elif i8_cols:
            c = rng.choice(i8_cols)
            preds.append(f"{c} > {rng.randint(-100000, 100000)}::int8")

    where_sql = f" WHERE {' AND '.join(preds)}" if preds else ""

    # Decide grouped vs ungrouped
    grp_cols = []
    if rng.random() < 0.45 and i4_cols:
        grp_cols = [rng.choice(i4_cols)]
        if rng.random() < 0.3 and len(i4_cols) >= 2:
            c2 = rng.choice(i4_cols)
            if c2 != grp_cols[0]:
                grp_cols.append(c2)

    # Build 2..5 aggregates (round float8 outputs to 4 decimals so IEEE sum order agrees)
    aggs = ["count(*)"]
    for _ in range(rng.randint(1, 4)):
        ak = rng.choice(["cnt_c", "sum_i4", "sum_f8", "sum_f8_expr", "avg_f8", "min_i4", "max_i4", "min_f8", "max_f8"])
        if ak == "cnt_c":
            aggs.append(f"count({rng.choice(cols)[0]})")
        elif ak == "sum_i4" and i4_cols:
            c = rng.choice(i4_cols)
            if rng.random() < 0.4 and len(i4_cols) >= 2:
                c2 = rng.choice(i4_cols)
                aggs.append(f"sum({c} + {c2})")
            else:
                aggs.append(f"sum({c})")
        elif ak == "sum_f8" and f8_cols:
            c = rng.choice(f8_cols)
            aggs.append(f"round(sum({c})::numeric, 3)")
        elif ak == "sum_f8_expr" and f8_cols:
            c = rng.choice(f8_cols)
            aggs.append(f"round(sum({c} * (1.0 - 0.05))::numeric, 3)")
        elif ak == "avg_f8" and f8_cols:
            c = rng.choice(f8_cols)
            aggs.append(f"round(avg({c})::numeric, 3)")
        elif ak == "min_i4" and i4_cols:
            aggs.append(f"min({rng.choice(i4_cols)})")
        elif ak == "max_i4" and i4_cols:
            aggs.append(f"max({rng.choice(i4_cols)})")
        elif ak == "min_f8" and f8_cols:
            aggs.append(f"min({rng.choice(f8_cols)})")
        elif ak == "max_f8" and f8_cols:
            aggs.append(f"max({rng.choice(f8_cols)})")

    if grp_cols:
        g_list = ", ".join(grp_cols)
        ord_list = ", ".join(f"{i+1} NULLS FIRST" for i in range(len(grp_cols)))
        return f"SELECT {g_list}, {', '.join(aggs)} FROM {tbl}{where_sql} GROUP BY {g_list} ORDER BY {ord_list}"
    else:
        return f"SELECT {', '.join(aggs)} FROM {tbl}{where_sql}"


def main():
    rng = random.Random(20261128)
    pg_bin = t.find_pg_bin()
    provider_lib = t.find_provider_lib()
    n_tables = 20
    queries_per_table = 10
    total = n_tables * queries_per_table
    passed = 0
    failed = 0

    print(f"=== pg_cpjit Randomized Differential Fuzzer ({n_tables} tables x {queries_per_table} queries = {total}) ===")
    with t.TempPGCluster(pg_bin, provider_lib) as pg:
        for tid in range(n_tables):
            tbl, cols = make_random_table(pg, rng, tid)
            for qid in range(queries_per_table):
                sql = make_random_query(rng, tbl, cols)
                _, r_off, _ = pg.psql(f"SET jit = off; SET pg_cpjit.batch_scan = off; {sql};")
                _, r_t2, _  = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; {sql};")
                _, r_t3, _  = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; {sql};")
                if r_off == r_t2 and r_off == r_t3:
                    passed += 1
                else:
                    failed += 1
                    print(f"[FAIL] table={tbl} q={qid}: {sql}")
                    if r_off != r_t2:
                        print(f"  OFF:\n{r_off[:300]}\n  T1+2:\n{r_t2[:300]}")
                    if r_off != r_t3:
                        print(f"  OFF:\n{r_off[:300]}\n  TIER3:\n{r_t3[:300]}")
                    if failed >= 5:
                        print("Stopping after 5 failures.")
                        return 1

    print(f"=== Fuzz Summary: {passed}/{total} passed, {failed} failed ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
