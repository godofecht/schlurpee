#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
cc -w -O0 "${FLOW_ROOT:?point FLOW_ROOT at Flow checkout}/compiler/bootstrap/flowc_stage_a.c" -lm -o build/flowc
rm -f build/dsp.c
cat dsp.flow commands.flow workers.flow kernels/*.flow > build/engine.flow
FLOWC_TYPECHECK=1 FLOWC_IN=build/engine.flow FLOWC_OUT=build/dsp.c build/flowc
test -s build/dsp.c
cc -std=c11 -D_GNU_SOURCE -O3 -fPIC -shared bridge.c build/dsp.c -lm -o src/slurpee/libdsp.so
