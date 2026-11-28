# pg_cpjit — Microsecond Copy-and-Patch JIT Provider for PostgreSQL 16–18
# Zero LLVM runtime dependency | Dual-arch (ARM64 + x86-64)

PG_CONFIG ?= $(shell which pg_config 2>/dev/null || echo /opt/homebrew/Cellar/postgresql@18/18.7/bin/pg_config)
INCLUDEDIR_SERVER := $(shell $(PG_CONFIG) --includedir-server)
PG_CPPFLAGS       := $(shell $(PG_CONFIG) --cppflags)
PKGLIBDIR         := $(shell $(PG_CONFIG) --pkglibdir)
UNAME_S           := $(shell uname -s)

CC := clang
ifeq ($(UNAME_S),Darwin)
    SDK := $(shell xcrun --show-sdk-path 2>/dev/null || echo /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk)
    SYSROOT_FLAGS := -isysroot $(SDK)
    SHLIB_EXT     := dylib
    SHLIB_LDFLAGS := -bundle -undefined dynamic_lookup $(SYSROOT_FLAGS)
    STENCIL_FLAGS := -O3 -fno-stack-protector -fno-omit-frame-pointer -falign-functions=4 $(SYSROOT_FLAGS) $(PG_CPPFLAGS)
else
    SYSROOT_FLAGS :=
    SHLIB_EXT     := so
    SHLIB_LDFLAGS := -shared -fPIC
    # NOTE: no -fno-plt here! With -fno-plt, clang emits indirect `jmp *sym@GOTPCREL(%rip)`
    # (ff 25 / R_X86_64_GOTPCRELX) for the __cp_next/__cp_jump branch holes, which the
    # extractor would mispatch as rel32 (relative) -> CPU jumps to a garbage absolute
    # address -> SIGSEGV. Default PLT32 relocs yield direct `E9 rel32` jumps, which is
    # exactly what PATCH_X86_REL32 expects. (The macOS branch can keep its flags.)
    STENCIL_FLAGS := -O3 -fPIC -fno-stack-protector $(PG_CPPFLAGS)
endif

CFLAGS := -O2 -Wall -Wextra -Wno-unused-parameter -fPIC $(SYSROOT_FLAGS) $(PG_CPPFLAGS) -I$(INCLUDEDIR_SERVER) -Isrc -Ibuild

TARGET := pg_cpjit.$(SHLIB_EXT)

.PHONY: all clean test fuzz bench install fuzz-prepared

all: $(TARGET)

build:
	mkdir -p build

build/stencils.o: src/stencils.c | build
	$(CC) $(STENCIL_FLAGS) -I$(INCLUDEDIR_SERVER) -Isrc -c -o $@ $<

build/stencils_gen.h: build/stencils.o tools/extract_stencils.py
	python3 tools/extract_stencils.py build/stencils.o $@

build/jit_mem.o: src/jit_mem.c src/jit_mem.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/deform.o: src/deform.c src/deform.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/dataflow.o: src/dataflow.c src/dataflow.h src/patcher.h src/deform.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/batch_scan.o: src/batch_scan.c src/batch_scan.h | build
	$(CC) $(CFLAGS) -O3 -c -o $@ $<

build/patcher.o: src/patcher.c src/patcher.h src/dataflow.h src/jit_mem.h src/deform.h build/stencils_gen.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/pg_cpjit.o: src/pg_cpjit.c src/patcher.h src/batch_scan.h src/jit_mem.h src/deform.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

$(TARGET): build/pg_cpjit.o build/patcher.o build/dataflow.o build/batch_scan.o build/jit_mem.o build/deform.o
	$(CC) $(SHLIB_LDFLAGS) -o $@ $^

install: $(TARGET)
	cp $(TARGET) $(PKGLIBDIR)/

test: $(TARGET)
	python3 tests/run_pg_tests.py

fuzz: $(TARGET)
	python3 tests/fuzz_diff.py

fuzz-prepared: $(TARGET)
	python3 tests/fuzz_diff_prepared.py

bench: $(TARGET)
	python3 bench/bench_pg_cpjit.py

clean:
	rm -rf build pg_cpjit.dylib pg_cpjit.so
