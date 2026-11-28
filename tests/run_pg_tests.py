#!/usr/bin/env python3
"""
pg_cpjit — Live PostgreSQL 18.7 Differential Correctness & Unwinding Test Suite.

Spins up an isolated temporary PostgreSQL 18.7 cluster loaded with `pg_cpjit`,
executes a comprehensive battery of SQL queries with:
  (A) `SET jit = off` (reference PostgreSQL interpreter)
  (B) `SET jit = on; SET jit_above_cost = 0` (`pg_cpjit` native ARM64/x86-64 JIT)
and verifies byte-for-byte identical outputs, exact error/overflow unwinding,
and valid EXPLAIN (ANALYZE) JIT instrumentation.
"""
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_pg_bin():
    candidates = [
        "/opt/homebrew/Cellar/postgresql@18/18.7/bin",
        "/opt/homebrew/opt/postgresql@18/bin",
        "/usr/local/opt/postgresql@18/bin",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "initdb")):
            return c
    p = shutil.which("initdb")
    if p:
        return os.path.dirname(p)
    raise RuntimeError("Could not locate PostgreSQL initdb binary")


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_provider_lib():
    for name in ("pg_cpjit.dylib", "pg_cpjit.so"):
        p = os.path.join(PROJECT_DIR, name)
        if os.path.exists(p):
            return p
    raise RuntimeError("pg_cpjit.dylib / pg_cpjit.so not built yet (run `make`)")


def resolve_jit_provider(pg_bin, provider_lib):
    """PostgreSQL's provider_init() probes `<pkglibdir>/<jit_provider><DLSUFFIX>`.
    Use `'pg_cpjit'` if installed in pkglibdir, else relative path from pkglibdir."""
    pg_config = os.path.join(pg_bin, "pg_config")
    pkglibdir = subprocess.check_output([pg_config, "--pkglibdir"], text=True).strip()
    base = os.path.basename(provider_lib)
    installed = os.path.join(pkglibdir, base)
    if os.path.exists(installed):
        return os.path.splitext(base)[0]
    rel = os.path.relpath(os.path.splitext(provider_lib)[0], pkglibdir)
    return rel


class TempPGCluster:
    def __init__(self, pg_bin, provider_lib):
        self.pg_bin = pg_bin
        self.provider_lib = provider_lib
        self.jit_provider = resolve_jit_provider(pg_bin, provider_lib)
        self.port = find_free_port()
        self.tmpdir = tempfile.mkdtemp(prefix="pg_cpjit_test_")
        self.pgdata = os.path.join(self.tmpdir, "data")
        self.logfile = os.path.join(self.tmpdir, "postgres.log")
        self.started = False

    def __enter__(self):
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        subprocess.run(
            [os.path.join(self.pg_bin, "initdb"), "-D", self.pgdata,
             "--no-locale", "-E", "UTF8", "-U", "postgres"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
        conf_path = os.path.join(self.pgdata, "postgresql.conf")
        with open(conf_path, "a") as f:
            f.write(
                f"\nlisten_addresses = '127.0.0.1'\n"
                f"port = {self.port}\n"
                f"unix_socket_directories = '{self.tmpdir}'\n"
                f"shared_preload_libraries = '{self.jit_provider}'\n"
                f"jit = on\n"
                f"jit_provider = '{self.jit_provider}'\n"
                f"jit_above_cost = 0\n"
                f"jit_expressions = on\n"
                f"jit_tuple_deforming = on\n"
                f"max_parallel_workers_per_gather = 0\n"
                f"log_min_messages = warning\n"
            )
        res = subprocess.run(
            [os.path.join(self.pg_bin, "pg_ctl"), "-D", self.pgdata,
             "-l", self.logfile, "-w", "start"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        if res.returncode != 0:
            log = open(self.logfile).read() if os.path.exists(self.logfile) else ""
            raise RuntimeError(f"pg_ctl start failed:\n{res.stderr}\nLOG:\n{log}")
        self.started = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.started:
            subprocess.run(
                [os.path.join(self.pg_bin, "pg_ctl"), "-D", self.pgdata,
                 "-m", "fast", "-w", "stop"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def psql(self, sql, expect_error=False):
        cmd = [
            os.path.join(self.pg_bin, "psql"),
            "-h", "127.0.0.1", "-p", str(self.port), "-U", "postgres", "-d", "postgres",
            "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", sql,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if not expect_error and res.returncode != 0:
            log = open(self.logfile).read() if os.path.exists(self.logfile) else ""
            raise RuntimeError(
                f"psql failed (rc={res.returncode}):\nSQL: {sql}\nSTDERR: {res.stderr}\nPG LOG:\n{log[-2000:]}"
            )
        return res.returncode, res.stdout, res.stderr


SETUP_SQL = """
CREATE TABLE t_fixed (
    id   int4 NOT NULL,
    a    int4 NOT NULL,
    b    int4 NOT NULL,
    c    int8 NOT NULL,
    d    float8 NOT NULL,
    e    float8 NOT NULL,
    dt   date NOT NULL,
    ts   timestamp NOT NULL,
    flag bool NOT NULL,
    grp  int4 NOT NULL
);

INSERT INTO t_fixed
SELECT
    g,
    (g * 17) % 1000 - 500,
    (g * 31) % 200 - 100,
    g::int8 * 1000000 + (g % 97),
    (g % 100) * 1.25 - 50.0,
    ((g % 37) + 1) * 0.5,
    DATE '1994-01-01' + (g % 1500),
    TIMESTAMP '2024-01-01 00:00:00' + (g || ' seconds')::interval,
    (g % 3 = 0),
    g % 11
FROM generate_series(1, 2000) g;

CREATE TABLE t_nullable (
    id     int4,
    dropme int4,
    txt    text,
    a      int4,
    b      int8,
    f      float8,
    flag   bool,
    grp    int4
);
ALTER TABLE t_nullable DROP COLUMN dropme;

INSERT INTO t_nullable (id, txt, a, b, f, flag, grp)
SELECT
    g,
    CASE WHEN g % 5 = 0 THEN NULL ELSE 'row_' || g END,
    CASE WHEN g % 4 = 0 THEN NULL ELSE g - 50 END,
    CASE WHEN g % 6 = 0 THEN NULL ELSE g::int8 * 1000 END,
    CASE WHEN g % 7 = 0 THEN NULL ELSE (g - 50) * 0.25 END,
    CASE WHEN g % 3 = 0 THEN NULL ELSE (g % 2 = 0) END,
    CASE WHEN g % 9 = 0 THEN NULL ELSE g % 5 END
FROM generate_series(1, 500) g;

CREATE TABLE t_empty (
    a int4,
    b int8,
    f float8
);

CREATE TABLE t_special_f8 (
    id int4,
    x  float8,
    y  float8
);
INSERT INTO t_special_f8 VALUES
    (1, 5.0, -5.0),
    (2, 'NaN'::float8, 1.0),
    (3, 'NaN'::float8, 'NaN'::float8),
    (4, 'Infinity'::float8, 1.0),
    (5, '-Infinity'::float8, 'Infinity'::float8),
    (6, -0.0, 0.0),
    (7, NULL, 3.0);

CREATE FUNCTION pl_add_twice(x int4, y int4) RETURNS int4 AS $$
BEGIN
    RETURN x + y + y;
END;
$$ LANGUAGE plpgsql IMMUTABLE;

ANALYZE t_fixed;
ANALYZE t_nullable;
ANALYZE t_empty;
ANALYZE t_special_f8;
"""

DIFF_TESTS = [
    # 1. Fixed-width deform + int4/int8/float8 arithmetic & filters
    ("int4_arith_filter",
     "SELECT id, a + b, a - b, a * b FROM t_fixed WHERE a > 100 AND b < 50 AND a + b <> 0 ORDER BY id LIMIT 25"),
    ("int8_and_cross_cmp",
     "SELECT id, c + 42, c - a, c * 3 FROM t_fixed WHERE c > 500000000 AND a < c AND c >= 1000000000 ORDER BY id LIMIT 25"),
    ("float8_arith_cmp",
     "SELECT id, round((d + e)::numeric, 4), round((d - e)::numeric, 4), round((d * e)::numeric, 4), round((d / e)::numeric, 4) "
     "FROM t_fixed WHERE d >= -10.0 AND d <= 25.0 AND e > 1.0 ORDER BY id LIMIT 25"),
    ("date_timestamp_cmp",
     "SELECT count(*), sum(a) FROM t_fixed WHERE dt >= DATE '1994-06-01' AND dt < DATE '1996-01-01' "
     "AND ts > TIMESTAMP '2024-01-01 00:05:00'"),
    # 2. 3-valued boolean logic & CASE WHEN & NULL tests
    ("three_valued_bool",
     "SELECT id, (flag AND a > 0), (flag OR b > 50000), (NOT flag), (a IS NULL), (b IS NOT NULL) "
     "FROM t_nullable ORDER BY id LIMIT 50"),
    ("case_when_searched",
     "SELECT id, CASE WHEN a IS NULL THEN -999 WHEN a < 0 THEN a * 2 WHEN a < 50 THEN a + 10 ELSE a - 10 END "
     "FROM t_nullable ORDER BY id LIMIT 50"),
    ("case_when_simple",
     "SELECT id, CASE grp WHEN 0 THEN 'zero' WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END "
     "FROM t_nullable ORDER BY id LIMIT 40"),
    ("coalesce_nullif",
     "SELECT id, COALESCE(a, -1), NULLIF(grp, 2), GREATEST(a, 0, 10), LEAST(a, 100) "
     "FROM t_nullable ORDER BY id LIMIT 40"),
    # 3. Special IEEE 754 float8 semantics (NaN, Inf, -0.0, cancellation)
    ("float8_special_cmp",
     "SELECT id, x = y, x <> y, x < y, x <= y, x > y, x >= y, x + y FROM t_special_f8 ORDER BY id"),
    # 4. Aggregates (COUNT, SUM int4/int8/float8, MIN, MAX, AVG, STRING_AGG, GROUP BY, HAVING)
    ("agg_plain_fixed",
     "SELECT count(*), count(a), sum(a), sum(c), round(sum(d * e)::numeric, 4), min(a), max(d), round(avg(a)::numeric, 4) "
     "FROM t_fixed WHERE dt >= DATE '1994-03-01' AND d > -20.0"),
    ("agg_groupby_having",
     "SELECT grp, count(*), sum(a), sum(c), round(sum(d)::numeric, 4), min(b), max(b) "
     "FROM t_fixed GROUP BY grp HAVING count(*) > 50 AND sum(a) IS NOT NULL ORDER BY grp"),
    ("agg_nullable_and_byref",
     "SELECT grp, count(*), count(a), sum(a), sum(b), round(sum(f)::numeric, 4), count(txt), min(txt), max(txt) "
     "FROM t_nullable GROUP BY grp ORDER BY grp NULLS FIRST"),
    ("agg_empty_table",
     "SELECT count(*), count(a), sum(a), sum(b), sum(f), min(a), max(f) FROM t_empty"),
    ("agg_all_nulls",
     "SELECT count(*), count(a), sum(a), sum(b), sum(f) FROM t_nullable WHERE a IS NULL AND b IS NULL AND f IS NULL"),
    # 5. Joins (INNER_VAR / OUTER_VAR / ASSIGN_*_VAR)
    ("inner_join_expr",
     "SELECT f.id, f.a + n.a, f.d + n.f, n.txt FROM t_fixed f JOIN t_nullable n ON f.id = n.id "
     "WHERE f.a > 0 AND (n.a IS NULL OR n.a > 10) ORDER BY f.id LIMIT 30"),
    ("left_join_null_outer",
     "SELECT count(*), sum(f.a), sum(n.a) FROM t_fixed f LEFT JOIN t_nullable n ON f.id = n.id WHERE f.id <= 600"),
    # 6. Fallback opcodes (ScalarArrayOp, PL/pgSQL, LIKE, ParamExec)
    ("scalar_array_op",
     "SELECT count(*), sum(a) FROM t_fixed WHERE grp IN (1, 3, 5, 7, 9) AND a IN (-100, 0, 100, 200)"),
    ("plpgsql_and_like",
     "SELECT id, pl_add_twice(a, 7), txt FROM t_nullable WHERE txt LIKE 'row_1%' AND a IS NOT NULL ORDER BY id LIMIT 20"),
    ("correlated_subquery",
     "SELECT f.id, (SELECT max(n.a) FROM t_nullable n WHERE n.grp = f.grp) FROM t_fixed f WHERE f.id <= 15 ORDER BY f.id"),
    # 7. TPC-H Q6-style & Q1-style + AVG/STDDEV/VARIANCE (exercises Tier 2 Dataflow + CSE + Range + Youngs-Cramer)
    ("tpch_q6_style",
     "SELECT round(sum(d * e)::numeric, 4), count(*) FROM t_fixed "
     "WHERE dt >= DATE '1994-01-01' AND dt < DATE '1995-01-01' "
     "AND e >= 2.0 AND e <= 10.0 AND a < 200"),
    ("agg_float8_avg_stddev",
     "SELECT grp, count(*), sum(a), round(sum(d)::numeric, 4), "
     "round(avg(d)::numeric, 6), round(stddev(d)::numeric, 6), round(variance(d)::numeric, 6) "
     "FROM t_fixed WHERE dt >= DATE '1994-01-01' AND dt < DATE '1996-01-01' "
     "AND d >= -25.0 AND d <= 25.0 GROUP BY grp ORDER BY grp"),
    ("tpch_q1_style",
     "SELECT grp % 4, count(*), round(sum(d)::numeric, 4), round(sum(e)::numeric, 4), "
     "round(sum(d * (1.0 - e * 0.01))::numeric, 4), "
     "round(sum(d * (1.0 - e * 0.01) * (1.0 + e * 0.005))::numeric, 4), "
     "round(avg(d)::numeric, 6), round(avg(e)::numeric, 6) "
     "FROM t_fixed WHERE dt <= DATE '1997-01-01' GROUP BY grp % 4 ORDER BY grp % 4"),
]

ERROR_TESTS = [
    ("int4_add_overflow", "SELECT a + 2147483647 FROM t_fixed WHERE a > 0 LIMIT 1", "integer out of range"),
    ("int4_sub_overflow", "SELECT a - 2147483647 FROM t_fixed WHERE a < -10 LIMIT 1", "integer out of range"),
    ("int4_mul_overflow", "SELECT a * 100000000 FROM t_fixed WHERE a > 50 LIMIT 1", "integer out of range"),
    ("int8_add_overflow", "SELECT c + 9223372036854775807::int8 FROM t_fixed LIMIT 1", "bigint out of range"),
    ("int8_mul_overflow", "SELECT c * 9223372036854775807::int8 FROM t_fixed LIMIT 1", "bigint out of range"),
    ("float8_div_zero",   "SELECT d / (e - e) FROM t_fixed LIMIT 1", "division by zero"),
    ("float8_overflow",   "SELECT (d + 1e308::float8) * 10.0::float8 FROM t_fixed WHERE d > 0 LIMIT 1", "overflow"),
]


def main():
    pg_bin = find_pg_bin()
    provider_lib = find_provider_lib()
    print(f"PG bin:       {pg_bin}")
    print(f"JIT provider: {provider_lib}")

    passed = 0
    failed = 0

    with TempPGCluster(pg_bin, provider_lib) as pg:
        _, ver, _ = pg.psql("SELECT version();")
        _, prov, _ = pg.psql("SHOW jit_provider;")
        print(f"Server:       {ver.strip()}")
        print(f"Active prov:  {prov.strip()}\n")

        pg.psql(SETUP_SQL)

        # 1. Differential SQL tests (Interp vs Tier 1+2 vs Tier 3 Page-Batch NEON)
        for name, sql in DIFF_TESTS:
            _, ref_out, _ = pg.psql(f"SET jit = off; SET pg_cpjit.batch_scan = off; {sql};")
            _, jit_out, _ = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; {sql};")
            _, bch_out, _ = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; {sql};")
            if ref_out == jit_out and ref_out == bch_out:
                print(f"  [PASS] {name} (Tier1+2 & Tier3)")
                passed += 1
            else:
                print(f"  [FAIL] {name}")
                if ref_out != jit_out:
                    print(f"    REF:\n{ref_out[:300]}\n    T1+2:\n{jit_out[:300]}")
                if ref_out != bch_out:
                    print(f"    REF:\n{ref_out[:300]}\n    TIER3:\n{bch_out[:300]}")
                failed += 1

        # 1b. Tier 3 MVCC dirty-page visibility test (uncommitted INSERT/UPDATE/DELETE + ROLLBACK)
        mvcc_q = "SELECT count(*), sum(a), round(sum(d)::numeric, 4) FROM t_fixed WHERE id <= 50;"
        mvcc_script_ref = (
            "SET jit = off; SET pg_cpjit.batch_scan = off; "
            "BEGIN; "
            "DELETE FROM t_fixed WHERE id <= 10; "
            "UPDATE t_fixed SET a = a + 1000 WHERE id BETWEEN 11 AND 20; "
            "INSERT INTO t_fixed VALUES (0, 777, 1, 1, 12.5, 1.0, DATE '1994-05-01', TIMESTAMP '2024-01-01', true, 1); "
            f"{mvcc_q} "
            "ROLLBACK;"
        )
        mvcc_script_t3 = mvcc_script_ref.replace("SET jit = off; SET pg_cpjit.batch_scan = off;",
                                                 "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on;")
        _, mvcc_ref, _ = pg.psql(mvcc_script_ref)
        _, mvcc_t3, _ = pg.psql(mvcc_script_t3)
        if mvcc_ref == mvcc_t3:
            print(f"  [PASS] tier3_mvcc_dirty_pages ({mvcc_t3.strip()})")
            passed += 1
        else:
            print(f"  [FAIL] tier3_mvcc_dirty_pages\n    REF: {mvcc_ref}\n    T3:  {mvcc_t3}")
            failed += 1

        # 1c. Tier 3 EXPLAIN (ANALYZE) verification on VACUUMed all-visible pages
        pg.psql("VACUUM t_fixed;")
        _, bch_exp, _ = pg.psql(
            "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; "
            "EXPLAIN (ANALYZE) SELECT grp, count(*), sum(a), round(avg(d)::numeric, 4) "
            "FROM t_fixed WHERE dt >= DATE '1994-01-01' AND dt < DATE '1996-01-01' GROUP BY grp ORDER BY grp;"
        )
        if "CpBatchAgg" in bch_exp and "Page-Batch NEON SIMD" in bch_exp:
            print("  [PASS] explain_tier3_batch_neon")
            passed += 1
            print("\n--- Tier 3 EXPLAIN (ANALYZE) output ---")
            print(bch_exp.strip())
            print()
        else:
            print(f"  [FAIL] explain_tier3_batch_neon:\n{bch_exp}")
            failed += 1

        # 1d. Cost model guard: NEVER hijack index scans!
        pg.psql(
            "CREATE TABLE t_indexed (id int4 PRIMARY KEY, val int4 NOT NULL); "
            "INSERT INTO t_indexed SELECT g, g * 3 FROM generate_series(1, 20000) g;"
        )
        pg.psql("VACUUM ANALYZE t_indexed;")
        _, idx_exp, _ = pg.psql(
            "SET pg_cpjit.batch_scan = on; EXPLAIN SELECT count(*) FROM t_indexed WHERE id = 42;"
        )
        if "Index" in idx_exp and "CpBatchAgg" not in idx_exp:
            print("  [PASS] cost_model_no_index_hijack")
            passed += 1
        else:
            print(f"  [FAIL] cost_model_no_index_hijack:\n{idx_exp}")
            failed += 1

        # 1e. work_mem bound: high-cardinality GROUP BY declines to PG spilling HashAgg/GroupAgg!
        _, wm_exp, _ = pg.psql(
            "SET work_mem = '64kB'; SET pg_cpjit.batch_scan = on; "
            "EXPLAIN SELECT id, count(*), sum(val) FROM t_indexed GROUP BY id;"
        )
        _, wm_ref, _ = pg.psql(
            "SET work_mem = '64kB'; SET jit = off; SET pg_cpjit.batch_scan = off; "
            "SELECT count(*) FROM (SELECT id, sum(val) FROM t_indexed GROUP BY id) s;"
        )
        _, wm_t3, _ = pg.psql(
            "SET work_mem = '64kB'; SET jit = on; SET pg_cpjit.batch_scan = on; "
            "SELECT count(*) FROM (SELECT id, sum(val) FROM t_indexed GROUP BY id) s;"
        )
        if "CpBatchAgg" not in wm_exp and wm_ref == wm_t3:
            print("  [PASS] work_mem_group_ht_cap")
            passed += 1
        else:
            print(f"  [FAIL] work_mem_group_ht_cap:\n{wm_exp}\nREF={wm_ref} T3={wm_t3}")
            failed += 1

        # 1f. pg_stat_user_tables accounting check
        _, st_before, _ = pg.psql(
            "SELECT pg_stat_force_next_flush(); "
            "SELECT coalesce(seq_scan, 0), coalesce(seq_tup_read, 0) FROM pg_stat_user_tables WHERE relname = 't_fixed';"
        )
        pg.psql("SET pg_cpjit.batch_scan = on; SELECT count(*), sum(a) FROM t_fixed;")
        _, st_after, _ = pg.psql(
            "SELECT pg_stat_force_next_flush(); "
            "SELECT coalesce(seq_scan, 0), coalesce(seq_tup_read, 0) FROM pg_stat_user_tables WHERE relname = 't_fixed';"
        )
        sb = [int(x) for x in st_before.strip().splitlines()[-1].split("|")]
        sa = [int(x) for x in st_after.strip().splitlines()[-1].split("|")]
        if sa[0] >= sb[0] + 1 and sa[1] >= sb[1] + 2000:
            print(f"  [PASS] pgstat_seq_scan_accounting (+{sa[0]-sb[0]} scan, +{sa[1]-sb[1]} rows)")
            passed += 1
        else:
            print(f"  [FAIL] pgstat_seq_scan_accounting: before={sb} after={sa}")
            failed += 1

        # 1g. Two-session concurrent MVCC writer + mid-scan VACUUM invariant test
        pg.psql(
            "CREATE TABLE t_mvcc (id int4 NOT NULL, bal int4 NOT NULL, grp int4 NOT NULL); "
            "INSERT INTO t_mvcc SELECT g, 100, g % 7 FROM generate_series(1, 2000) g;"
        )
        pg.psql("VACUUM ANALYZE t_mvcc;")
        writer_err = []
        stop_ev = threading.Event()

        def mvcc_writer():
            try:
                for step in range(40):
                    if stop_ev.is_set():
                        break
                    a = (step * 37) % 2000 + 1
                    b = (step * 53 + 17) % 2000 + 1
                    if a == b:
                        b = (b % 2000) + 1
                    pg.psql(
                        f"BEGIN; "
                        f"UPDATE t_mvcc SET bal = bal - 10 WHERE id = {a}; "
                        f"UPDATE t_mvcc SET bal = bal + 10 WHERE id = {b}; "
                        f"COMMIT;"
                    )
                    if step % 10 == 5:
                        pg.psql("VACUUM t_mvcc;")
            except Exception as e:
                writer_err.append(str(e))

        wt = threading.Thread(target=mvcc_writer)
        wt.start()
        mvcc_ok = True
        mvcc_bad = None
        for _ in range(30):
            _, out, _ = pg.psql(
                "SET pg_cpjit.batch_scan = on; SELECT count(*), sum(bal) FROM t_mvcc;"
            )
            if out.strip() != "2000|200000":
                mvcc_ok = False
                mvcc_bad = out.strip()
                break
        stop_ev.set()
        wt.join(timeout=15)
        if mvcc_ok and not writer_err:
            print("  [PASS] concurrent_mvcc_writer_and_vacuum (30 snapshots == 2000|200000)")
            passed += 1
        else:
            print(f"  [FAIL] concurrent_mvcc_writer_and_vacuum: bad={mvcc_bad} errs={writer_err}")
            failed += 1

        # 1h. PostgreSQL regression-style GROUP BY / aggregate edge cases
        pg_reg_cases = [
            ("pgreg_grouping_sets",
             "SELECT grp, flag, count(*), sum(a) FROM t_fixed GROUP BY GROUPING SETS ((grp), (flag), ()) ORDER BY 1 NULLS FIRST, 2 NULLS FIRST"),
            ("pgreg_rollup_cube",
             "SELECT grp % 3, flag, count(*), sum(a) FROM t_fixed GROUP BY ROLLUP (grp % 3, flag) ORDER BY 1 NULLS FIRST, 2 NULLS FIRST"),
            ("pgreg_agg_filter_distinct",
             "SELECT count(*) FILTER (WHERE a > 0), count(DISTINCT grp), sum(a) FILTER (WHERE b < 0) FROM t_fixed"),
            ("pgreg_nan_min_max_sum",
             "SELECT count(*), min(x), max(x), sum(y) FROM t_special_f8"),
        ]
        for rname, rsql in pg_reg_cases:
            _, rr, _ = pg.psql(f"SET jit = off; SET pg_cpjit.batch_scan = off; {rsql};")
            _, rt3, _ = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; {rsql};")
            if rr == rt3:
                print(f"  [PASS] {rname}")
                passed += 1
            else:
                print(f"  [FAIL] {rname}\n    REF: {rr}\n    T3:  {rt3}")
                failed += 1

        # 2. Prepared statement test (ParamExtern)
        prep_sql = (
            "PREPARE q_prep(int4, float8) AS "
            "SELECT count(*), sum(a) FROM t_fixed WHERE a > $1 AND d < $2; "
            "EXECUTE q_prep(50, 20.0); EXECUTE q_prep(-200, 50.0);"
        )
        _, ref_p, _ = pg.psql(f"SET jit = off; SET pg_cpjit.batch_scan = off; {prep_sql}")
        _, jit_p, _ = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; {prep_sql}")
        if ref_p == jit_p:
            print("  [PASS] prepared_param_extern")
            passed += 1
        else:
            print(f"  [FAIL] prepared_param_extern\n    REF: {ref_p}\n    JIT: {jit_p}")
            failed += 1

        # 3. Exact error / ereport / siglongjmp unwinding tests
        for name, sql, expected_substr in ERROR_TESTS:
            rc_ref, _, err_ref = pg.psql(f"SET jit = off; SET pg_cpjit.batch_scan = off; {sql};", expect_error=True)
            rc_jit, _, err_jit = pg.psql(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; {sql};", expect_error=True)
            if rc_ref != 0 and rc_jit != 0 and expected_substr in err_jit.lower():
                print(f"  [PASS] err:{name} -> {expected_substr!r}")
                passed += 1
            else:
                print(f"  [FAIL] err:{name}: rc_ref={rc_ref} rc_jit={rc_jit}")
                print(f"    REF ERR: {err_ref.strip()}")
                print(f"    JIT ERR: {err_jit.strip()}")
                failed += 1

        # 3b. Tier 3 exact overflow trap in batch aggregate
        rc_bovf, _, err_bovf = pg.psql(
            "SET pg_cpjit.batch_scan = on; SELECT sum(a * 100000000) FROM t_fixed WHERE a > 50;",
            expect_error=True,
        )
        if rc_bovf != 0 and "integer out of range" in err_bovf.lower():
            print("  [PASS] err:tier3_neon_int4_overflow -> 'integer out of range'")
            passed += 1
        else:
            print(f"  [FAIL] err:tier3_neon_int4_overflow: rc={rc_bovf} err={err_bovf}")
            failed += 1

        # 4. Post-error backend health & EXPLAIN (ANALYZE) JIT telemetry verification (Tier 1+2)
        _, explain_out, _ = pg.psql(
            "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; "
            "EXPLAIN (ANALYZE) SELECT count(*), sum(a), sum(d * e) "
            "FROM t_fixed WHERE dt >= DATE '1994-03-01' AND a > 0 AND d < 30.0;"
        )
        m_fn = re.search(r"Functions:\s*(\d+)", explain_out)
        m_tot = re.search(r"Total\s+([0-9.]+)\s+ms", explain_out)
        if "JIT:" in explain_out and m_fn and int(m_fn.group(1)) >= 1 and m_tot:
            tot_us = float(m_tot.group(1)) * 1000.0
            print(f"  [PASS] explain_jit_telemetry (Functions={m_fn.group(1)}, Total={tot_us:.1f} us)")
            passed += 1
            print("\n--- EXPLAIN (ANALYZE) output ---")
            print(explain_out.strip())
        else:
            print(f"  [FAIL] explain_jit_telemetry:\n{explain_out}")
            failed += 1

        # Verify backend log has zero crashes / panics / segfaults
        if os.path.exists(pg.logfile):
            log_txt = open(pg.logfile).read()
            if "SIGSEGV" in log_txt or "SIGBUS" in log_txt or "PANIC" in log_txt or "terminated by signal" in log_txt:
                print(f"\n[FAIL] PostgreSQL log contains crash:\n{log_txt}")
                failed += 1

    print(f"\n=== Summary: {passed} passed, {failed} failed ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
