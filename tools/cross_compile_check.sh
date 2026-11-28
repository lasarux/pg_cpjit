#!/usr/bin/env bash
# Syntax/compile check of every source for the OTHER architecture.
# Requires: clang (builtins), a gcc-<target> cross package for libc headers,
# and PostgreSQL server headers from the running host install.
# The real portability gate is that dataflow.c's non-host branch compiles,
# which is where per-arch emitters and ABI plumbing live.
set -euo pipefail
TARGET="${1:-aarch64-linux-gnu}"
SYS="/usr/$TARGET"
RES="$(clang -print-resource-dir)"
INC="-I/usr/include/postgresql/18/server -I/usr/include/postgresql/18/server/port/linux -Isrc -Ibuild"
FAIL=0
for f in src/*.c; do
    if clang --target="$TARGET" -nostdinc \
         -isystem "$RES/include" \
         -isystem "$SYS/libc/usr/include" \
         -isystem "$SYS/include" \
         -O2 -Wall -Wextra -Wno-unused-parameter -fPIC $INC -c "$f" \
         -o "$(mktemp -u).o" 2>| /tmp/cross_err.txt; then
        echo "PASS  $f"
    else
        echo "FAIL  $f"; sed -n '1,5p' /tmp/cross_err.txt; FAIL=1
    fi
done
exit $FAIL
