# Reproducible PostgreSQL 18 + llvmjit + pg_cpjit test & benchmark image
# Usage:
#   docker build -t pg_cpjit .
#   docker run --rm pg_cpjit
FROM postgres:18

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        clang \
        binutils \
        python3 \
        postgresql-server-dev-18 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/pg_cpjit
COPY Makefile LICENSE README.md ./
COPY src/ ./src/
COPY tools/ ./tools/
COPY tests/ ./tests/
COPY bench/ ./bench/
COPY docs/ ./docs/

RUN make && make install && ldd pg_cpjit.so

USER postgres
CMD ["sh", "-c", "python3 tests/run_pg_tests.py && python3 tests/fuzz_diff.py && python3 bench/bench_pg_cpjit.py"]
