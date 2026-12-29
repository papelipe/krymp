// WebAssembly entry points for the page demo: decoded picture, prediction only picture, block list.
#include "decoder.h"
#include <emscripten.h>
static vector<u8> px[2]; static int W, Hh; static bool init = false;
static vector<u8> rgba(const vector<u8>& r) { vector<u8> o(r.size() / 3 * 4, 255); for (size_t i = 0; i < r.size() / 3; i++) for (int k = 0; k < 3; k++) o[i * 4 + k] = r[i * 3 + k]; return o; }
extern "C" {
EMSCRIPTEN_KEEPALIVE int krymp_decode(const u8* p, int n) { if (!init) { initTables(); init = true; } LL.clear(); for (auto& v : PP) v.clear(); vector<u8> d(p, p + n); px[0] = rgba(decode(d, W, Hh)); px[1] = rgba(predRGB); return W; }
EMSCRIPTEN_KEEPALIVE int krymp_height() { return Hh; }
EMSCRIPTEN_KEEPALIVE const u8* krymp_pixels(int k) { return px[k].data(); }
EMSCRIPTEN_KEEPALIVE const i16* krymp_blocks() { return LL.data(); }
EMSCRIPTEN_KEEPALIVE int krymp_block_count() { return LL.size() / 7; }
}
