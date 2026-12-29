#!/bin/sh
# Builds the WebAssembly decoder of the demo page (needs Emscripten). demo.patch adds the block list and prediction view.
set -e; cd "$(dirname "$0")"; rm -rf build; mkdir build; cp ../src/*.h api.cpp build/; cd build; patch -s -p2 < ../demo.patch
em++ -O3 -std=c++17 -fno-exceptions -sALLOW_MEMORY_GROWTH=1 -sMODULARIZE=1 -sEXPORT_NAME=KrympModule -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP16 -sENVIRONMENT=web,node api.cpp -o krymp_demo.js
