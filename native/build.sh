#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
if [ -z "${FLOWC:-}" ]; then
    FLOWC=build/native-flowc
    cc -w -O0 "${FLOW_ROOT:?}/compiler/bootstrap/flowc_stage_a.c" -lm -o "$FLOWC"
fi
rm -f build/native.c
FLOWC_TYPECHECK=1 FLOWC_IN=native/main.flow FLOWC_OUT=build/native.c "$FLOWC"
test -s build/native.c
cc -D_GNU_SOURCE -std=c11 -O3 -I"${ORT_INCLUDE:?}" native/host.c build/native.c "${ORT_LIB:?}" -Wl,-rpath,"$(dirname "$ORT_LIB")" -lm -o build/schlurpee
