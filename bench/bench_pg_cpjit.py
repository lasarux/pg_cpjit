#!/usr/bin/env python3
"""
pg_cpjit — Honest Interleaved Benchmark Suite (PostgreSQL 16–18).

Compares across ALL relevant baselines on an isolated local cluster:
  1. PG Interp (1-core):        jit = off, batch_scan = off, parallel = 0
  2. PG Parallel (4 workers):   jit = off, batch_scan = off, parallel = 4
  3. Tier 1+2 JIT (1-core):     jit = on,  jit_above_cost = 0, batch_scan = off
  4. Tier 3 Page-Batch NEON:    jit = on,  jit_above_cost = 0, batch_scan = on
  5. (Auto-detected on Linux):  PG llvmjit head-to-head crossover (100 -> 1M rows)
  6. Dynamic One-Shot OLTP (500 uncached queries, jit_above_cost = 0)
  7. pgbench -S (5 interleaved rounds, mean +/- stddev TPS)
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
    for c in (
        "/opt/homebrew/Cellar/postgresql@18/18.7/bin",
        "/opt/homebrew/opt/postgresql@18/bin",
        "/usr/lib/postgresql/18/bin",
        "/usr/lib/postgresql/17/bin",
    ):
        if os.path.exists(os.path.join(c, "initdb")):
            return c
    p = shutil.which("initdb")
    if p:
        return os.path.dirname(p)
    raise RuntimeError("initdb not found")


def has_llvmjit(pg_bin):
    pg_config = os.path.join(pg_bin, "pg_config")
    pkglibdir = subprocess.check_output([pg_config, "--pkglibdir"], text=True).strip()
    return any(os.path.exists(os.path.join(pkglibdir, f"llvmjit.{ext}")) for ext in ("so", "dylib"))


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class BenchCluster:
    def __init__(self, pg_bin, jit_provider="pg_cpjit", preload=True):
        self.pg_bin = pg_bin
        self.jit_provider = jit_provider
        self.preload = preload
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
        preload_line = "shared_preload_libraries = 'pg_cpjit'\n" if self.preload else ""
        with open(os.path.join(self.pgdata, "postgresql.conf"), "a") as f:
            f.write(
                f"\nlisten_addresses = '127.0.0.1'\n"
                f"port = {self.port}\n"
                f"unix_socket_directories = '{self.tmpdir}'\n"
                f"shared_buffers = '512MB'\n"
                f"work_mem = '64MB'\n"
                f"{preload_line}"
                f"jit = on\n"
                f"jit_provider = '{self.jit_provider}'\n"
                f"jit_above_cost = 0\n"
                f"jit_expressions = on\n"
                f"jit_tuple_deforming = on\n"
                f"max_parallel_workers = 8\n"
                f"max_parallel_workers_per_gather = 0\n"
                f"parallel_setup_cost = 0\n"
                f"parallel_tuple_cost = 0\n"
                f"min_parallel_table_scan_size = '0'\n"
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


def run_pgbench(pg_bin, port, jit_on, duration_sec=5):
    env = os.environ.copy()
    env["PGOPTIONS"] = "-c jit=on -c jit_above_cost=0" if jit_on else "-c jit=off -c pg_cpjit.batch_scan=off"
    res = subprocess.run(
        [os.path.join(pg_bin, "pgbench"),
         "-h", "127.0.0.1", "-p", str(port), "-U", "postgres",
         "-S", "-c", "4", "-j", "4", "-T", str(duration_sec), "postgres"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=True,
    )
    m_tps = re.search(r"tps = ([0-9.]+)", res.stdout)
    m_lat = re.search(r"latency average = ([0-9.]+) ms", res.stdout)
    return float(m_tps.group(1)), float(m_lat.group(1))


def run_llvm_crossover(pg_bin):
    print("\n=== Head-to-Head Crossover: Interp vs PG llvmjit vs pg_cpjit (jit_above_cost = 0) ===")
    sizes = [100, 10000, 100000, 1000000]
    q = (
        "SELECT sum(l_extendedprice * l_discount) FROM bench_lineitem "
        "WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01' "
        "AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24.0"
    )
    results = {s: {} for s in sizes}
    for mode, prov, preload, set_sql in [
        ("interp", "llvmjit", False, "SET jit = off;"),
        ("llvmjit", "llvmjit", False, "SET jit = on; SET jit_above_cost = 0; SET jit_inline_above_cost = 0; SET jit_optimize_above_cost = 0;"),
        ("cpjit_t2", "pg_cpjit", True, "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off;"),
        ("cpjit_t3", "pg_cpjit", True, "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on;"),
    ]:
        with BenchCluster(pg_bin, jit_provider=prov, preload=preload) as pg:
            for s in sizes:
                pg.psql_script("DROP TABLE IF EXISTS bench_lineitem; " + SCHEMA_SQL.replace("1000000", str(s)))
                parts = [f"{set_sql} EXPLAIN (ANALYZE) {q};" for _ in range(6)]
                out = pg.psql_script("\n".join(parts))
                execs, jits, _ = parse_explain(out)
                med_e = statistics.median(execs[1:])
                med_j = statistics.median(jits[1:]) if len(jits) > 1 else 0.0
                results[s][mode] = (med_e, med_j)

    print(f"{'Rows':>10s} {'Interp':>10s} {'llvmjit (JIT)':>18s} {'cpjit T2 (JIT)':>18s} {'cpjit T3':>10s}")
    print("-" * 72)
    for s in sizes:
        ie, _ = results[s]["interp"]
        le, lj = results[s]["llvmjit"]
        t2e, t2j = results[s]["cpjit_t2"]
        t3e, _ = results[s]["cpjit_t3"]
        print(f"{s:10d} {ie:8.2f}ms {le:8.2f}ms ({lj:5.1f}ms) {t2e:8.2f}ms ({t2j*1000:4.0f}us) {t3e:8.2f}ms")


def main():
    pg_bin = find_pg_bin()
    llvm_avail = has_llvmjit(pg_bin)
    print(f"=== pg_cpjit Benchmark Suite (llvmjit available: {llvm_avail}) ===\n")

    with BenchCluster(pg_bin) as pg:
        print("Loading 1,000,000-row bench_lineitem table & warming shared_buffers...")
        t0 = time.perf_counter()
        pg.psql_script(SCHEMA_SQL)
        print(f"Loaded & warmed in {time.perf_counter() - t0:.2f}s.\n")

        print("Running interleaved analytical benchmarks (median of 7 runs per mode)...")
        print(f"{'Query':<31s} {'1c Interp':>9s} {'4w Paral':>9s} {'Tier2 JIT':>10s} {'Tier3 NEON':>10s} {'vs 1c':>7s} {'vs 4w':>7s}")
        print("-" * 90)

        for name, sql in ANALYTIC_QUERIES:
            modes = [
                "SET jit = off; SET pg_cpjit.batch_scan = off; SET max_parallel_workers_per_gather = 0;",
                "SET jit = off; SET pg_cpjit.batch_scan = off; SET max_parallel_workers_per_gather = 4;",
                "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = off; SET max_parallel_workers_per_gather = 0;",
                "SET jit = on; SET jit_above_cost = 0; SET pg_cpjit.batch_scan = on; SET max_parallel_workers_per_gather = 0;",
            ]
            parts = []
            for _ in range(8):  # 1 warmup + 7 measured
                for m in modes:
                    parts.append(f"{m} EXPLAIN (ANALYZE) {sql};")
            out = pg.psql_script("\n".join(parts))
            execs, _, _ = parse_explain(out)
            r_1c = statistics.median(execs[4::4])
            r_4w = statistics.median(execs[5::4])
            r_t2 = statistics.median(execs[6::4])
            r_t3 = statistics.median(execs[7::4])
            print(f"{name:<31s} {r_1c:7.2f}ms {r_4w:7.2f}ms {r_t2:8.2f}ms {r_t3:8.2f}ms {r_1c/r_t3:6.2f}x {r_4w/r_t3:6.2f}x")

        # Dynamic One-Shot OLTP (500 uncached queries)
        print("\nInitializing pgbench (scale 5 = 500k accounts)...")
        subprocess.run(
            [os.path.join(pg_bin, "pgbench"),
             "-h", "127.0.0.1", "-p", str(pg.port), "-U", "postgres",
             "-i", "-s", "5", "-q", "postgres"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        oltp_queries = [
            f"EXPLAIN (ANALYZE) SELECT aid, abalance + {i} * 2 FROM pgbench_accounts WHERE aid = {(i * 997) % 500000 + 1} AND abalance > -999999;"
            for i in range(1, 501)
        ]
        pg.psql_script("SET jit = on; SET jit_above_cost = 0; " + oltp_queries[0])
        out_off = pg.psql_script("SET jit = off; SET pg_cpjit.batch_scan = off;\n" + "\n".join(oltp_queries))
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

        # 5 interleaved rounds of pgbench -S for mean +/- stddev
        print("\n=== pgbench -S (4 clients, 5 interleaved x 5s rounds) ===")
        off_tps, on_tps = [], []
        for _ in range(5):
            t_off, _ = run_pgbench(pg_bin, pg.port, jit_on=False, duration_sec=5)
            t_on, _  = run_pgbench(pg_bin, pg.port, jit_on=True,  duration_sec=5)
            off_tps.append(t_off)
            on_tps.append(t_on)
        m_off, s_off = statistics.mean(off_tps), statistics.stdev(off_tps)
        m_on, s_on   = statistics.mean(on_tps),  statistics.stdev(on_tps)
        delta_pct = ((m_on - m_off) / m_off) * 100.0
        print(f"  jit = off:                  {m_off:8.1f} +/- {s_off:6.1f} TPS")
        print(f"  pg_cpjit (above_cost = 0):  {m_on:8.1f} +/- {s_on:6.1f} TPS  ({delta_pct:+.1f}%)")

    if llvm_avail:
        run_llvm_crossover(pg_bin)
    else:
        print("\n[Note] llvmjit not installed on this PostgreSQL build; run via Dockerfile for head-to-head llvmjit crossover.")


if __name__ == "__main__":
    main()
