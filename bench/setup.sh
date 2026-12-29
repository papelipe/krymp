#!/bin/sh
# Prepares everything in bench/work: Python packages, the Krymp program and the metric tools.
# Needs git, cmake, ninja, a C++ compiler and Python 3.12 or newer. Choose the Python with PYTHON=...
set -e
cd "$(dirname "$0")"; mkdir -p work; W=$PWD/work
[ -x work/venv/bin/python ] || "${PYTHON:-python3}" -m venv work/venv
work/venv/bin/python -m pip install -q -r requirements.txt
sh ../src/build.sh -o work/krymp ../src/krymp.cpp
if [ ! -x work/jpegli/build/tools/butteraugli_main ]; then
  COMMIT=c7d342c25d3587ac0110c915989ad94f414b6c8d
  [ -d work/jpegli/.git ] || git init -q work/jpegli
  cd work/jpegli
  git fetch -q --depth 1 https://github.com/google/jpegli $COMMIT; git checkout -qf FETCH_HEAD
  git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/google/jpegli
  git submodule update -q --init --depth 1 third_party/highway third_party/lcms third_party/libjpeg-turbo third_party/libpng third_party/sjpeg third_party/skcms third_party/zlib third_party/googletest
  git apply ../../metrics/tools.patch; cp ../../metrics/butteraugli_main.cc tools/
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DJPEGLI_ENABLE_DEVTOOLS=ON -DCMAKE_CXX_FLAGS=-march=native >"$W/cmake.log" 2>&1 || { tail -30 "$W/cmake.log"; exit 1; }
  ninja -C build ssimulacra2 butteraugli_main cjpegli >"$W/ninja.log" 2>&1 || { tail -30 "$W/ninja.log"; exit 1; }
fi
echo ready
