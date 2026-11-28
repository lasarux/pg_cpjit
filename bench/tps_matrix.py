#!/usr/bin/env python3
"""pg_cpjit TPS matrix: tier x ISA level x client count.

Requires a running PostgreSQL cluster with pg_cpjit installed and pgbench
tables initialized (e.g. `pgbench -i -s 5 postgres`).  All settings are
applied through PGOPTIONS so each pgbench connection starts with a clean
configuration; shared_preload_libraries='pg_cpjit' is recommended so the
custom GUCs exist at backend startup.

Example:
    python3 bench/tps_matrix.py --host /tmp/pgbench --port 5432 --rounds 3 --duration 2
"""
import argparse
import os
import re
import statistics
import subprocess

CONFIGS = {
    "BASE (jit off)": "-c jit=off",
    "Tier1 (tier2 off)": "-c jit=on -c jit_above_cost=0 -c pg_cpjit.batch_scan=off -c pg_cpjit.tier2=off",
    "Tier1+2": "-c jit=on -c jit_above_cost=0 -c pg_cpjit.batch_scan=off -c pg_cpjit.tier2=on",
    "Tier3 SIMD0": "-c jit=on -c jit_above_cost=0 -c pg_cpjit.batch_scan=on -c pg_cpjit.simd_level=0",
    "Tier3 SIMD4": "-c jit=on -c jit_above_cost=0 -c pg_cpjit.batch_scan=on -c pg_cpjit.simd_level=4",
    "Tier3 SIMD8": "-c jit=on -c jit_above_cost=0 -c pg_cpjit.batch_scan=on -c pg_cpjit.simd_level=8",
}
WORKLOADS = [
    ("pgbench -S (point selects)", None),
    ("aggregate scan", os.path.join(os.path.dirname(__file__), "sql", "agg_scan.sql")),
    ("heavy float expression", os.path.join(os.path.dirname(__file__), "sql", "heavy_expr.sql")),
]


def run_pgbench(pg_bin, host, port, options, clients, duration, script):
    env = os.environ.copy()
    env["PGOPTIONS"] = options
    cmd = [os.path.join(pg_bin, "pgbench"), "-h", host, "-p", str(port),
           "-U", "postgres", "-c", str(clients), "-j", str(min(clients, 4)),
           "-T", str(duration), "postgres"]
    cmd += ["-f", script] if script else ["-S"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env)
    if out.returncode:
        raise RuntimeError(out.stderr[-500:])
    m = re.search(r"tps = ([0-9.]+)", out.stdout)
    if not m:
        raise RuntimeError(out.stdout[-500:])
    return float(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pg-bin", default="/usr/lib/postgresql/18/bin")
    ap.add_argument("--host", default="/tmp")
    ap.add_argument("--port", type=int, default=5432)
    ap.add_argument("--clients", default="1,4,8,16")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--duration", type=int, default=2)
    args = ap.parse_args()
    clients = [int(c) for c in args.clients.split(",")]

    for name, script in WORKLOADS:
        print("\n### %s ###" % name)
        for c in clients:
            vals = {k: [] for k in CONFIGS}
            for _ in range(args.rounds):
                for k, opts in CONFIGS.items():
                    vals[k].append(run_pgbench(args.pg_bin, args.host, args.port,
                                               opts, c, args.duration, script))
            print("\n| Config | %d clients TPS (mean ± sd) |" % c)
            print("|---|---:|")
            for k in CONFIGS:
                a = vals[k]
                sd = statistics.stdev(a) if len(a) > 1 else 0.0
                print("| %s | %.1f ± %.1f |" % (k, statistics.mean(a), sd))


if __name__ == "__main__":
    main()
