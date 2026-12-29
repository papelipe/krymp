// Krymp decoder. Uses integer arithmetic only.
#pragma once
#include "krymp.h"
static vector<u8> decode(const vector<u8>& d, int& w, int& h) {
  Header hd; if (const char* e = getHeader(d, hd)) { fprintf(stderr, "%s\n", e); exit(1); }
  w = hd.w; h = hd.h; int q = hd.q; initQM(q); Frame f(w, h); Model m; if (hd.screen) { f.screen = true; m.enableScreen(); }
  Coder<DEC> c(&m); c.start(d.data() + hd.data, d.data() + d.size()); int pdq = 0;
  for (int y = 0; y < f.H; y += 64) for (int x = 0; x < f.W; x += 64) { Node n; n.x = x; n.y = y; n.S = 64; codeNode(c, f, n, q, pdq, 0); if (c.over > 4) { fprintf(stderr, "damaged file\n"); exit(1); } }
  int db = 0; codeFilters(c, db); deblock(f, q, db);
  if (hd.grain) { GrainParams g; g.init(f); codeGrain(c, g); applyGrain(f, g); }
  if (c.over > 4) { fprintf(stderr, "damaged file\n"); exit(1); }
  return toRGB(f);
}
