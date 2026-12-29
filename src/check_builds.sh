#!/bin/bash
# Decode the same files with many builds and compare the pixels. Usage: check_builds.sh (needs ./krymp)
cd "$(dirname "$0")"; T=$(mktemp -d); D=../dev; S=../dev_screen
i=0; for f in $D/kodim01 $D/kodim13 $D/hdr1 $D/hdr3 $S/uigraphic; do for a in "-q 20" "-q 45 -g 0.8" "-q 75 -e 1"; do ./krymp enc $f.ppm $T/$i.k $a -r $T/$i.ppm; i=$((i+1)); done; done
KRYMP_SCREEN=1 ./krymp enc $D/kodim07.ppm $T/$i.k -q 40 -r $T/$i.ppm; N=$i
try() { # name, runner, compiler and flags
  local n=$1 r=$2; shift 2; "$@" -std=c++17 -o $T/x krymp.cpp 2>$T/err || { echo "$n: BUILD FAILED"; grep error $T/err | head -3; return; }
  local bad=0; for i in $(seq 0 $N); do $r $T/x dec $T/$i.k $T/o.ppm && cmp -s $T/o.ppm $T/$i.ppm || bad=$((bad+1)); done; echo "$n: $((N+1)) files, $bad differ"
}
for cc in g++ clang++; do which $cc >/dev/null || continue
  for fl in "-O0" "-O1" "-O2" "-O3" "-O3 -march=native" "-O3 -march=native -ffast-math -funroll-loops"; do try "$cc $fl" "" $cc $fl; done; done
try "g++ decoder only, no floating point registers" "" g++ -O2 -DKRYMP_DECODER_ONLY -mgeneral-regs-only
which aarch64-linux-gnu-g++ >/dev/null && for fl in "-O0" "-O3" "-O3 -ffast-math"; do try "aarch64 (qemu) $fl" "qemu-aarch64" aarch64-linux-gnu-g++ -static $fl; done
try "aarch64 decoder only, no floating point registers" "qemu-aarch64" aarch64-linux-gnu-g++ -static -O2 -DKRYMP_DECODER_ONLY -mgeneral-regs-only
rm -r $T
