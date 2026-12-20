# CUDAPROTO
# Copyright 2026 German Peña (germanpet)
# SPDX-License-Identifier: Apache-2.0

# Linux, or MinGW on Windows:  make        (then ./bench)
CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -ffp-contract=off -Iinclude

ifeq ($(OS),Windows_NT)
  LDLIBS =
  EXE = .exe
else
  LDLIBS = -ldl -lm
  EXE =
endif

all: smoke_test$(EXE) bench$(EXE) router_bench$(EXE) resident_bench$(EXE) gemv_bench$(EXE) q4_bench$(EXE) qtype_test$(EXE) gguf_dump$(EXE) engine$(EXE)

smoke_test$(EXE): src/mycuda.c src/smoke_test.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/smoke_test.c -o $@ $(LDLIBS)

bench$(EXE): src/mycuda.c src/bench.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/bench.c -o $@ $(LDLIBS)

router_bench$(EXE): src/mycuda.c src/router_bench.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/router_bench.c -o $@ $(LDLIBS)

resident_bench$(EXE): src/mycuda.c src/resident_bench.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/resident_bench.c -o $@ $(LDLIBS)

gemv_bench$(EXE): src/mycuda.c src/gemv_bench.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/gemv_bench.c -o $@ $(LDLIBS)

q4_bench$(EXE): src/mycuda.c src/q4_bench.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/q4_bench.c -o $@ $(LDLIBS)

qtype_test$(EXE): src/mycuda.c src/qtype_test.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/qtype_test.c -o $@ $(LDLIBS)

gguf_dump$(EXE): src/gguf_dump.c
	$(CC) -O2 -Wall src/gguf_dump.c -o $@

engine$(EXE): src/mycuda.c src/engine.c include/mycuda.h
	$(CC) $(CFLAGS) src/mycuda.c src/engine.c -o $@ $(LDLIBS)

clean:
	rm -f router_bench router_bench.exe smoke_test smoke_test.exe bench bench.exe resident_bench resident_bench.exe qtype_test qtype_test.exe engine engine.exe cudaproto.log mandelbrot.bmp *.ptx
