// Screen content tools shared by encoder and decoder. Integer arithmetic only.
// Palette: a block lists its colours (reused from recent blocks, or new) and codes one index per pixel.
// Block copy: prediction is an already decoded area of the same picture.
enum { S_TOOL = C_SCR, S_BVI = S_TOOL + 16, S_BV = S_BVI + 16, S_REUSE = S_BV + 5 * 40, S_NEW = S_REUSE + 32, S_COL = S_NEW + 40 };
template <int M> static int codeEG(Coder<M>& c, int base, int v) { // exp-golomb, adaptive prefix and top bits (40 contexts)
  int k = M == DEC ? 0 : log2i(v + 1), i = 0, r = 1;
  while (i < 14 && c.bin(base + i, M == DEC ? 0 : i < k)) i++;
  if (M == DEC) k = i;
  for (int j = k - 1; j >= 0; j--) { int b = M == DEC ? 0 : ((v + 1) >> j) & 1; b = j == k - 1 ? c.bin(base + 15 + min(k, 11), b) : c.half(b); r = r * 2 + b; }
  return r - 1;
}
template <int M> static int codeSG(Coder<M>& c, int base, int v) { int a = codeEG(c, base, abs(v)); return a && c.bin(base + 39, v < 0) ? -a : a; }
template <int M> static void codeTool(Coder<M>& c, const Frame& f, Leaf& L) {
  int a = L.x > 0 ? f.tool[(L.y >> 2) * f.w4 + ((L.x - 1) >> 2)] : 0, b = L.y > 0 ? f.tool[((L.y - 1) >> 2) * f.w4 + (L.x >> 2)] : 0;
  int k = (a > 0) + (b > 0) + (L.w * L.h > 256 ? 3 : 0);
  if (!c.bin(S_TOOL + k, L.tool != T_INTRA)) { L.tool = T_INTRA; return; }
  L.tool = c.bin(S_TOOL + 6 + (a == T_PAL) + (b == T_PAL) + (L.w * L.h > 256 ? 3 : 0), L.tool == T_PAL) ? T_PAL : T_IBC;
}
// the source must lie inside the padded picture and be completely decoded
static bool copyOK(const Frame& f, int x, int y, int w, int h, int bx, int by) {
  int sx = x - bx, sy = y - by; if (sx < 0 || sy < 0 || sx + w > f.W || sy + h > f.H) return false;
  for (int j = sy >> 2; j <= (sy + h - 1) >> 2; j++) for (int i = sx >> 2; i <= (sx + w - 1) >> 2; i++) if (!f.dec[j * f.w4 + i]) return false;
  return true;
}
static void copyPred(const Frame& f, int pl, const Leaf& L, i16* pred) {
  if (!copyOK(f, L.x, L.y, L.w, L.h, L.bx, L.by)) { for (int i = 0; i < L.w * L.h; i++) pred[i] = 512; return; } // corrupt input only
  for (int j = 0; j < L.h; j++) memcpy(pred + j * L.w, &f.pl[pl][(L.y - L.by + j) * f.W + L.x - L.bx], L.w * 2);
}
template <int M> static void codeBV(Coder<M>& c, const Frame& f, Leaf& L) {
  int k = 0; if (M != DEC) while (k < NBV && (f.ss.bv[k][0] != L.bx || f.ss.bv[k][1] != L.by)) k++;
  int i = 0; while (i < NBV && c.bin(S_BVI + i, M == DEC ? 0 : i < k)) i++;
  if (i < NBV) { L.bx = f.ss.bv[i][0]; L.by = f.ss.bv[i][1]; }
  else { int by = codeEG(c, S_BV, L.by), bx = codeSG(c, S_BV + (by ? 40 : 80), L.bx); L.bx = (i16)bx; L.by = (i16)by; }
  L.mode = M_DC; L.cmode = CM_DC;
}
static void updScr(ScrState& s, const Leaf& L) {
  if (L.tool == T_IBC) { int k = 0; while (k < NBV - 1 && (s.bv[k][0] != L.bx || s.bv[k][1] != L.by)) k++; for (; k > 0; k--) { s.bv[k][0] = s.bv[k - 1][0]; s.bv[k][1] = s.bv[k - 1][1]; } s.bv[0][0] = L.bx; s.bv[0][1] = L.by; }
  if (L.tool == T_PAL) {
    Col o[PPMAX]; int n = 0; for (auto& c : L.pal) o[n++] = c;
    for (int i = 0; i < s.np && n < PPMAX; i++) { bool dup = false; for (auto& c : L.pal) dup |= c == s.pp[i]; if (!dup) o[n++] = s.pp[i]; }
    memcpy(s.pp, o, n * sizeof(Col)); s.np = n;
  }
}
// new colours have 8-bit precision
static int colY(int v) { return (v * 1023 + 127) / 255; }
static int colC(int v) { return min(1023, max(0, 512 + (v - 128) * 4)); }
static int invY(int y) { return min(255, max(0, (y * 255 + 511) / 1023)); }
static int invC(int c) { return min(255, max(0, (c + 2) >> 2)); }
// chroma guess: blends of two colours lie on the line between them
static int guessC(const vector<Col>& k, int y, int pl) {
  if (k.empty()) return 128;
  const Col *a = &k[0], *b = a; for (auto& c : k) { if (c.v[0] < a->v[0]) a = &c; if (c.v[0] > b->v[0]) b = &c; }
  int d = b->v[0] - a->v[0], t = min(d, max(0, y - a->v[0]));
  return invC(d ? a->v[pl] + (b->v[pl] - a->v[pl]) * t / d : a->v[pl]);
}
template <int M> static void codeColours(Coder<M>& c, const Frame& f, vector<Col>& pal) { // pal is sorted on both sides
  vector<Col> known, nw; const ScrState& s = f.ss; vector<u8> used(pal.size(), 0); int run = 0;
  for (int i = 0; i < s.np && (int)known.size() < PALMAX; i++) {
    bool u = false; if (M != DEC) for (size_t j = 0; j < pal.size(); j++) if (!used[j] && pal[j] == s.pp[i]) { u = true; used[j] = 1; break; }
    if (c.bin(S_REUSE + min(i, 23) / 2 + (run > 2 ? 12 : 0), u)) { known.push_back(s.pp[i]); run = 0; } else run++;
  }
  if (M != DEC) for (size_t j = 0; j < pal.size(); j++) if (!used[j]) nw.push_back(pal[j]);
  int n = codeEG(c, S_NEW, (int)nw.size()); if (M == DEC) { n = min(n, PALMAX - (int)known.size()); if (n + known.size() == 0) n = 1; nw.resize(n); }
  // order: darkest, brightest, then the rest upwards
  if (M != DEC && n > 2) std::rotate(nw.begin() + 1, nw.end() - 1, nw.end());
  int y0 = 0, y1 = 255, prev = 0;
  for (int i = 0; i < n; i++) {
    int y = M == DEC ? 0 : invY(nw[i].v[0]);
    if (i == 0) { int r = 1; for (int j = 7; j >= 0; j--) r = r * 2 + c.half((y >> j) & 1); y = y0 = prev = r - 256; }
    else if (i == 1) { y = min(255, y0 + codeEG(c, S_COL, y - y0)); y1 = y; }
    else { y = min(y1, prev + codeEG(c, S_COL + 40, y - prev)); prev = y; }
    nw[i].v[0] = colY(y);
    for (int p = 1; p < 3; p++) { int g = guessC(known, nw[i].v[0], p), k = S_COL + 80 + 40 * (p - 1) + 80 * (known.size() > 1); int v = codeSG(c, k, M == DEC ? 0 : invC(nw[i].v[p]) - g); nw[i].v[p] = colC(min(255, max(0, g + v))); }
    known.push_back(nw[i]);
  }
  if (M == DEC) { pal = known; std::sort(pal.begin(), pal.end()); }
}
struct PixCtx { int stride; vector<u8> m; u8 lv[PALMAX + 1]; }; // index map with a border of 2 left/right and 2 above
static void pixInit(const Frame& f, const Leaf& L, PixCtx& P) {
  int K = L.pal.size(), lo = L.pal[0].v[0], hi = L.pal[K - 1].v[0];
  for (int i = 0; i < K; i++) P.lv[i] = hi > lo ? 1 + (L.pal[i].v[0] - lo) * 14 / (hi - lo) : 1;
  P.stride = L.w + 4; P.m.assign(P.stride * (L.h + 2), 0);
  auto near = [&](int x, int y, int def) { // colour index closest to a decoded pixel outside the block
    if (x < 0 || y < 0 || x >= f.W || y >= f.H || !f.dec[(y >> 2) * f.w4 + (x >> 2)]) return def;
    int o = y * f.W + x, b = 0, bd = 1 << 30; for (int i = 0; i < K; i++) { int d = abs(f.pl[0][o] - L.pal[i].v[0]) + abs(f.pl[1][o] - L.pal[i].v[1]) + abs(f.pl[2][o] - L.pal[i].v[2]); if (d < bd) { bd = d; b = i; } } return b; };
  for (int y = 1; y >= 0; y--) for (int x = -2; x < L.w + 2; x++) P.m[y * P.stride + x + 2] = near(L.x + x, L.y + y - 2, x > -2 ? P.m[y * P.stride + x + 1] : 0);
  for (int y = 0; y < L.h; y++) for (int x = -2; x < 0; x++) P.m[(y + 2) * P.stride + x + 2] = near(L.x + x, L.y + y, P.m[(y + 1) * P.stride + x + 2]);
}
// one index, as a series of "is it this candidate" decisions: neighbours first, then the rest by brightness
template <int M> static int codePix(Coder<M>& c, const PixCtx& P, const u8* p, int K, int v) {
  int s = P.stride, l = p[-1], t = p[-s], tl = p[-s - 1], tr = p[-s + 1], ll = p[-2], tt = p[-2 * s], ttl = p[-2 * s - 1], ttr = p[-2 * s + 1];
  int ord[8], n = 0; auto add = [&](int a) { for (int i = 0; i < n; i++) if (ord[i] == a) return; ord[n++] = a; };
  if (tl == l && t != tl) { add(t); add(l); } else { add(l); add(t); }
  add(tr); add(tl); add(ll); add(tt);
  u32 pat = (l == t) | (l == tl) << 1 | (t == tl) << 2 | (t == tr) << 3 | (l == tr) << 4 | (tl == tr) << 5 | (l == ll) << 6 | (t == tt) << 7;
  const u8* q = P.lv; u32 k5 = min(K, 5);
  u32 h[6] = {pat | k5 << 8, pat | (u32)q[l] << 8, (u32)q[l] | q[t] << 4, (u32)q[l] | q[t] << 4 | q[tl] << 8 | q[tr] << 12, (u32)q[l] | q[ll] << 4 | q[t] << 8 | q[tt] << 12, (u32)q[l] | q[t] << 4 | q[tl] << 8 | q[tr] << 12 | q[ll] << 16 | q[tt] << 20 | q[ttl] << 24 | (u32)q[ttr] << 28};
  int left = K, set2 = MIXSETS + 8 + (pat & 7) + (K > 3 ? 8 : 0);
  bool seen[PALMAX] = {}; int nn = n;
  for (int r = 0, nx = 0;; r++) {
    int a; if (r < nn) a = ord[r]; else { while (seen[nx]) nx++; a = nx; }
    seen[a] = true; if (--left == 0) return a;
    int rr = min(r, 6), ix[NIN];
    for (int i = 0; i < NIN; i++) ix[i] = C_PIX + (i << PIXBITS) + (((h[i] * 0x9E3779B1u ^ (u32)(rr * 16 + (i ? q[a] : 0) + 1) * 0x85EBCA6Bu) * 0xC2B2AE35u) >> (32 - PIXBITS));
    if (c.mix(ix, MIXSETS + rr, set2, v == a)) return a;
  }
}
template <int M> static void codePalette(Coder<M>& c, const Frame& f, Leaf& L) {
  codeColours(c, f, L.pal); int K = L.pal.size(); if (M == DEC) L.idx.assign(L.w * L.h, 0);
  L.mode = M_DC; if (K < 2) return;
  static thread_local PixCtx P; pixInit(f, L, P);
  for (int y = 0; y < L.h; y++) { u8* p = &P.m[(y + 2) * P.stride + 2]; p[L.w] = p[L.w - P.stride]; p[L.w + 1] = p[L.w]; for (int x = 0; x < L.w; x++) { int v = codePix(c, P, p + x, K, L.idx[y * L.w + x]); L.idx[y * L.w + x] = p[x] = v; } }
}
static void paintPalette(Frame& f, const Leaf& L) { for (int pl = 0; pl < 3; pl++) for (int y = 0; y < L.h; y++) { i16* r = &f.pl[pl][(L.y + y) * f.W + L.x]; for (int x = 0; x < L.w; x++) r[x] = L.pal[L.idx[y * L.w + x]].v[pl]; } }
