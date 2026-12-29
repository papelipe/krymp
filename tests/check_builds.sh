#!/bin/bash
# Decode the same files with many builds and compare the pixels. Needs Python with Pillow (set PYTHON).
# Exits with 1 if a build fails or any pixels differ.
# Without the ARM cross compiler and qemu the ARM builds are skipped.
cd "$(dirname "$0")"; T=$(mktemp -d); K=$T/krymp; sh ../src/build.sh -o $K ../src/krymp.cpp || exit 1
"${PYTHON:-python3}" -c "
import sys
from PIL import Image
for n in ('coffee', 'interface'): Image.open(f'images/{n}.png').convert('RGB').save(f'{sys.argv[1]}/{n}.ppm')" $T || exit 1
i=0; for f in $T/coffee $T/interface; do for a in "-q 20" "-q 45 -g 0.8" "-q 75 -e 1"; do $K enc $f.ppm $T/$i.k $a -r $T/$i.ppm; i=$((i+1)); done; done
KRYMP_SCREEN=1 $K enc $T/coffee.ppm $T/$i.k -q 40 -r $T/$i.ppm; N=$i
fail=0
try() { # name, runner, compiler and flags
  local n=$1 r=$2; shift 2; "$@" -std=c++17 -o $T/x ../src/krymp.cpp 2>$T/err || { echo "$n: BUILD FAILED"; grep error $T/err | head -3; fail=1; return; }
  local bad=0; for i in $(seq 0 $N); do $r $T/x dec $T/$i.k $T/o.ppm && cmp -s $T/o.ppm $T/$i.ppm || bad=$((bad+1)); done; echo "$n: $((N+1)) files, $bad differ"; [ $bad = 0 ] || fail=1
}
for cc in g++ clang++; do which $cc >/dev/null || continue
  for fl in "-O0" "-O1" "-O2" "-O3" "-O3 -march=native" "-O3 -march=native -ffast-math -funroll-loops"; do try "$cc $fl" "" $cc $fl; done; done
[ "$(uname -m)" = x86_64 ] && which g++ >/dev/null && try "g++ decoder only, no floating point registers" "" g++ -O2 -DKRYMP_DECODER_ONLY -mgeneral-regs-only
which aarch64-linux-gnu-g++ >/dev/null && for fl in "-O0" "-O3" "-O3 -ffast-math"; do try "aarch64 (qemu) $fl" "qemu-aarch64" aarch64-linux-gnu-g++ -static $fl; done
which aarch64-linux-gnu-g++ >/dev/null && try "aarch64 decoder only, no floating point registers" "qemu-aarch64" aarch64-linux-gnu-g++ -static -O2 -DKRYMP_DECODER_ONLY -mgeneral-regs-only
rm -r $T
exit $fail
