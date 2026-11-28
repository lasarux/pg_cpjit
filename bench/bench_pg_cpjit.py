#!/usr/bin/env python3
"""
pg_cpjit — PostgreSQL 18.7 Honest Interleaved Benchmark Suite.

Compares PostgreSQL 18.7 stock interpreter (`jit = off`) vs. `pg_cpjit`
(`jit = on`, `jit_above_cost = 0`, `jit_expressions = on`, `jit_tuple_deforming = on`)
on an isolated local cluster across:
  1. TPC-H Q6 (1M-row filter + float8 multiply + SUM)
  2. TPC-H Q1 (1M-row filter + 7 aggregates + arithmetic + GROUP BY)
  3. Heavy Expression Filter + Int4/Float8 Arithmetic (1M rows)
  4. Wide-Table Deform + Multi-Column Aggregate (1M rows, 13 fixed-width cols)
  5. Dynamic One-Shot OLTP (500 uncached queries in one session, jit_above_cost = 0)
  6. pgbench -S (read-only OLTP point lookups, 4 clients, 8s)
"""
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_pg_bin():
    for c in ("/opt/homebrew/Cellar/postgresql@18/18.7/bin", "/opt/homebrew/opt/postgresql@18/bin"):
        if os.path.exists(os.path.join(c, "initdb")):
            return c
    p = shutil.which("initdb")
    if p:
        return os.path.dirname(p)
    raise RuntimeError("initdb not found")


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class BenchCluster:
    def __init__(self, pg_bin):
        self.pg_bin = pg_bin
        self.port = find_free_port()
        self.tmpdir = tempfile.mkdtemp(prefix="pg_cpjit_bench_")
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
        with open(os.path.join(self.pgdata, "postgresql.conf"), "a") as f:
            f.write(
                f"\nlisten_addresses = '127.0.0.1'\n"
                f"port = {self.port}\n"
                f"unix_socket_directories = '{self.tmpdir}'\n"
                f"shared_buffers = '512MB'\n"
                f"work_mem = '64MB'\n"
                f"shared_preload_libraries = 'pg_cpjit'\n"
                f"jit = on\n"
                f"jit_provider = 'pg_cpjit'\n"
                f"jit_above_cost = 0\n"
                f"jit_expressions = on\n"
                f"jit_tuple_deforming = on\n"
                f"max_parallel_workers_per_gather = 0\n"
                f"checkpoint_timeout = '30min'\n"
            )
        subprocess.run(
            [os.path.join(self.pg_bin, "pg_ctl"), "-D", self.pgdata,
             "-l", self.logfile, "-w", "start"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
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

    def psql_script(self, sql):
        cmd = [
            os.path.join(self.pg_bin, "psql"),
            "-h", "127.0.0.1", "-p", str(self.port), "-U", "postgres", "-d", "postgres",
            "-X", "-q", "-v", "ON_ERROR_STOP=1",
        ]
        res = subprocess.run(cmd, input=sql, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"psql failed:\n{res.stderr}")
        return res.stdout


SCHEMA_SQL = """
CREATE UNLOGGED TABLE bench_lineitem (
    l_orderkey      int4 NOT NULL,
    l_partkey       int4 NOT NULL,
    l_suppkey       int4 NOT NULL,
    l_linenumber    int4 NOT NULL,
    l_quantity      float8 NOT NULL,
    l_extendedprice float8 NOT NULL,
    l_discount      float8 NOT NULL,
    l_tax           float8 NOT NULL,
    l_returnflag    int4 NOT NULL,
    l_linestatus    int4 NOT NULL,
    l_shipdate      date NOT NULL,
    l_commitdate    date NOT NULL,
    l_receiptdate   date NOT NULL
);

INSERT INTO bench_lineitem
SELECT
    g,
    (g * 17) % 200000 + 1,
    (g * 31) % 10000 + 1,
    (g % 7) + 1,
    ((g % 50) + 1)::float8,
    (((g % 50) + 1) * ((g % 1000) + 100))::float8 * 0.97,
    ((g % 11) * 0.01)::float8,
    ((g % 9) * 0.01)::float8,
    g % 3,
    g % 2,
    DATE '1992-01-01' + (g % 2500),
    DATE '1992-01-01' + (g % 2500) + (g % 30),
    DATE '1992-01-01' + (g % 2500) + (g % 30) + (g % 15)
FROM generate_series(1, 1000000) g;

VACUUM ANALYZE bench_lineitem;
SELECT count(*) FROM bench_lineitem;
"""

ANALYTIC_QUERIES = [
    (
        "TPC-H Q6 (1M rows)",
        """
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM bench_lineitem
        WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01'
          AND l_discount >= 0.05 AND l_discount <= 0.07
          AND l_quantity < 24.0
        """,
    ),
    (
        "TPC-H Q1 (1M rows, 7 aggs)",
        """
        SELECT l_returnflag, l_linestatus,
               sum(l_quantity), sum(l_extendedprice),
               sum(l_extendedprice * (1.0 - l_discount)),
               sum(l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax)),
               avg(l_quantity), avg(l_extendedprice), count(*)
        FROM bench_lineitem
        WHERE l_shipdate <= DATE '1998-09-02'
        GROUP BY l_returnflag, l_linestatus
        ORDER BY l_returnflag, l_linestatus
        """,
    ),
    (
        "Heavy Expr Filter+IntArith (1M)",
        """
        SELECT count(*), sum(l_orderkey + l_partkey * 3 - l_suppkey)
        FROM bench_lineitem
        WHERE (l_orderkey * 3 + l_partkey) > 500000
          AND (l_suppkey - l_linenumber * 100) < 9000
          AND l_quantity * l_extendedprice > 50000.0
          AND l_discount > 0.02
        """,
    ),
    (
        "Wide Deform 13-col Agg (1M)",
        """
        SELECT count(*), sum(l_linenumber), sum(l_returnflag), sum(l_linestatus),
               sum(l_quantity + l_discount + l_tax)
        FROM bench_lineitem
        WHERE l_receiptdate >= l_commitdate AND l_commitdate >= l_shipdate
          AND l_orderkey > 10000
        """,
    ),
]


def parse_explain(out):
    exec_ms = [float(m) for m in re.findall(r"Execution Time:\s*([0-9.]+)\s*ms", out)]
    jit_ms = [float(m) for m in re.findall(r"Emission\s+[0-9.]+\s+ms,\s+Total\s+([0-9.]+)\s+ms", out)]
    fns = [int(m) for m in re.findall(r"Functions:\s*(\d+)", out)]
    return exec_ms, jit_ms, fns


def run_pgbench(pg_bin, port, jit_on, duration_sec=8):
    env = os.environ.copy()
    env["PGOPTIONS"] = "-c jit=on -c jit_above_cost=0" if jit_on else "-c jit=off"
    res = subprocess.run(
        [os.path.join(pg_bin, "pgbench"),
         "-h", "127.0.0.1", "-p", str(port), "-U", "postgres",
         "-S", "-c", "4", "-j", "4", "-T", str(duration_sec), "postgres"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=True,
    )
    m_tps = re.search(r"tps = ([0-9.]+)", res.stdout)
    m_lat = re.search(r"latency average = ([0-9.]+) ms", res.stdout)
    return float(m_tps.group(1)), float(m_lat.group(1))


def main():
    pg_bin = find_pg_bin()
    print("=== pg_cpjit Benchmark Suite (PostgreSQL 18.7, macOS ARM64) ===\n")

    with BenchCluster(pg_bin) as pg:
        print("Loading 1,000,000-row bench_lineitem table & warming shared_buffers...")
        t0 = time.perf_counter()
        pg.psql_script(SCHEMA_SQL)
        print(f"Loaded & warmed in {time.perf_counter() - t0:.2f}s.\n")

        # Interleaved analytical benchmarks in ONE warm backend session (1 warmup + 7 measured each)
        print("Running interleaved analytical benchmarks (median of 7 runs per mode)...")
        print(f"{'Query':<32s} {'Interp':>9s} {'Tier2 JIT':>10s} {'T2 Spd':>7s} {'Tier3 NEON':>11s} {'T3 Spd':>8s} {'T2 JIT':>8s}")
        print("-" * 92)

        for name, sql in ANALYTIC_QUERIES:
            parts = []
            # 1 warmup each
            parts.append(f"SET jit = off; SET pg_cpjit.batch_scan = off; EXPLAIN (ANALYZE) {sql};")
            parts.append(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; EXPLAIN (ANALYZE) {sql};")
            parts.append(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; EXPLAIN (ANALYZE) {sql};")
            for _ in range(7):
                parts.append(f"SET jit = off; SET pg_cpjit.batch_scan = off; EXPLAIN (ANALYZE) {sql};")
                parts.append(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; EXPLAIN (ANALYZE) {sql};")
                parts.append(f"SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; EXPLAIN (ANALYZE) {sql};")
            out = pg.psql_script("\n".join(parts))
            execs, jits, fns = parse_explain(out)
            # First 3 are warmups; remaining 21 cycle: 0=interp, 1=tier2, 2=tier3
            interp_runs = execs[3::3]
            t2_runs = execs[4::3]
            t3_runs = execs[5::3]
            jit_compile_us = [j * 1000.0 for j in jits[1:]]
            med_interp = statistics.median(interp_runs)
            med_t2 = statistics.median(t2_runs)
            med_t3 = statistics.median(t3_runs)
            med_comp_us = statistics.median(jit_compile_us) if jit_compile_us else 0.0
            sp_t2 = med_interp / med_t2 if med_t2 > 0 else 0.0
            sp_t3 = med_interp / med_t3 if med_t3 > 0 else 0.0
            print(f"{name:<32s} {med_interp:7.2f}ms {med_t2:8.2f}ms {sp_t2:6.2f}x {med_t3:9.2f}ms {sp_t3:7.2f}x {med_comp_us:6.1f}us")

        # Dynamic One-Shot OLTP (500 uncached queries in one session, jit_above_cost = 0)
        print("\nInitializing pgbench (scale 5 = 500k accounts)...")
        subprocess.run(
            [os.path.join(pg_bin, "pgbench"),
             "-h", "127.0.0.1", "-p", str(pg.port), "-U", "postgres",
             "-i", "-s", "5", "-q", "postgres"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        # Dynamic one-shot SQL (500 distinct queries with unique literal expressions)
        oltp_queries = [
            f"EXPLAIN (ANALYZE) SELECT aid, abalance + {i} * 2 FROM pgbench_accounts WHERE aid = {(i * 997) % 500000 + 1} AND abalance > -999999;"
            for i in range(1, 501)
        ]
        # Warmup
        pg.psql_script("SET jit = on; SET jit_above_cost = 0; " + oltp_queries[0])

        out_off = pg.psql_script("SET jit = off;\n" + "\n".join(oltp_queries))
        out_on = pg.psql_script("SET jit = on; SET jit_above_cost = 0;\n" + "\n".join(oltp_queries))
        exec_off, _, _ = parse_explain(out_off)
        exec_on, jit_on_ms, fns_on = parse_explain(out_on)
        med_off_us = statistics.median(exec_off) * 1000.0
        med_on_us = statistics.median(exec_on) * 1000.0
        med_jit_us = statistics.median(jit_on_ms) * 1000.0 if jit_on_ms else 0.0
        p99_jit_us = sorted(jit_on_ms)[int(len(jit_on_ms) * 0.99)] * 1000.0 if jit_on_ms else 0.0
        print("\n=== Dynamic One-Shot OLTP (500 uncached queries, jit_above_cost = 0) ===")
        print(f"  Interpreter median exec:    {med_off_us:7.1f} us/query")
        print(f"  pg_cpjit median exec:       {med_on_us:7.1f} us/query")
        print(f"  pg_cpjit compile time:      {med_jit_us:7.1f} us median, {p99_jit_us:7.1f} us p99 ({fns_on[0] if fns_on else 0} funcs/query)")
        print(f"  (Compare: LLVM JIT typically adds 15,000–80,000 us per uncached OLTP query!)")

        # pgbench -S (read-only OLTP, 4 clients, 8s)
        print("\n=== pgbench -S (4 clients, 8s, read-only OLTP) ===")
        tps_off, lat_off = run_pgbench(pg_bin, pg.port, jit_on=False, duration_sec=8)
        tps_on, lat_on = run_pgbench(pg_bin, pg.port, jit_on=True, duration_sec=8)
        ratio = (tps_on / tps_off) * 100.0
        print(f"  jit = off:                  {tps_off:9.1f} TPS  (avg latency {lat_off:.3f} ms)")
        print(f"  pg_cpjit (above_cost = 0):  {tps_on:9.1f} TPS  (avg latency {lat_on:.3f} ms, {ratio:.1f}% of interp)")


if __name__ == "__main__":
    main()
