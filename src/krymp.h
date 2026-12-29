// Krymp: what encoder and decoder share. Entropy model, prediction, inverse transform, syntax and filters.
// Integer arithmetic only; tables are literals in tables.h. Code inside "M == EST" (cost estimates) belongs to the encoder.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>
typedef uint8_t u8; typedef uint16_t u16; typedef int16_t i16; typedef uint32_t u32; typedef int32_t i32; typedef int64_t i64; typedef uint64_t u64;
using std::max; using std::min; using std::vector;
#include "tables.h"   // stretchT, squashT, dctT, dstT, radLumaT, radChromaT, sizeT, stepT, cubicT

// Switches for experiments (they change the format): KRYMP_NO_SUB, KRYMP_NO_PRIOR in the environment of a TUNE build
#ifdef TUNE
static const bool NO_SUB = getenv("KRYMP_NO_SUB"), NO_PRIOR = getenv("KRYMP_NO_PRIOR");
#else
enum { NO_SUB = 0, NO_PRIOR = 0 };
#endif
enum { QG = 32,                                  // quantiser group size
  LR6 = 3, LR3 = 10, LIM = 250, FLIM = 25,       // learning rates of the six- and three-input mixers; adaptation limits, slow and fast estimate
  SGZ = 4 };                                     // luma signs are modelled only where x + y < SGZ
enum { SCR_LR = 6 };  // learning rate of the index model
// ------------------------------------------------------------ entropy model
struct Ctx { u16 p, f; u8 n; }; // slow and fast probability estimate, count
enum { NIN = 6, NBAND = 11, SETS_A = 3 * 3 * 9, MIXSETS = SETS_A + 3 * 3 * 9 };
static float costT[4097]; // bits by probability / 16, used by the encoder only
static u16 rateT[LIM + 1], rateF[LIM + 1];
static void initEntropy() {
#ifndef KRYMP_DECODER_ONLY
  for (int i = 0; i <= 4096; i++) costT[i] = (float)-log2(max(0.25, (double)i) / 4096);
#endif
  for (int i = 0; i <= LIM; i++) rateT[i] = 327680 / (10 * i + 16), rateF[i] = rateT[min<int>(i, FLIM)];
}
static inline int squash(int x) {  // x in 1/256 nats -> 16-bit prob
  int i = ((x * 2) / 3) + 2048;    // 256/170.67 = 1.5
  return squashT[i < 0 ? 0 : i > 4095 ? 4095 : i];
}

// context layout
enum {
  C_A = 0, N_A = 3 * 3 * 6 * 9,
  C_B = C_A + N_A, N_B = 2 * 3 * 25 * 64,
  C_C = C_B + N_B, N_C = 3 * 3 * 9 * 12 * 4,
  C_D = C_C + N_C, N_D = 2 * 3 * 4 * 4 * 16 * 5,
  C_E = C_D + N_D, N_E = 2 * 3 * 4 * 4 * 3 * 3 * 5,
  C_H = C_E + N_E, N_H = 3 * 3 * 12 * 16 * 3,
  C_REM = C_H + N_H, N_REM = 2 * 16 * 40, C_R1 = C_REM + N_REM, N_R1 = 2 * 12 * 4 * 40, C_R2 = C_R1 + N_R1, N_R2 = 3 * 16 * 40,           // remainders
  C_CBF = C_R2 + N_R2, N_CBF = 3 * 9 * 3 * 3, C_CBF1 = C_CBF + N_CBF, N_CBF1 = 3 * 9 * 9, C_CBF2 = C_CBF1 + N_CBF1, N_CBF2 = 3 * 12 * 3 * 25,
  C_EOB = C_CBF2 + N_CBF2, N_EOB = 3 * 25 * 12 * 2, C_EOB1 = C_EOB + N_EOB, N_EOB1 = 3 * 9 * 30 * 12, C_EOB2 = C_EOB1 + N_EOB1, N_EOB2 = 25 * 16 * 12 * 3,
  C_EOBX = C_EOB2 + N_EOB2, N_EOBX = 2 * 12 * 3,
  C_PART = C_EOBX + N_EOBX, N_PART = 5 * 5 * 3, C_PART1 = C_PART + N_PART, N_PART1 = 5 * 36 * 3, C_PART2 = C_PART1 + N_PART1, N_PART2 = 5 * 25 * 3,
  C_MPM = C_PART2 + N_PART2, N_MPM = 8 * 3, C_MPM1 = C_MPM + N_MPM, N_MPM1 = 5 * 25 * 8, C_MPM2 = C_MPM1 + N_MPM1, N_MPM2 = 67 * 8,
  C_MODE = C_MPM2 + N_MPM2, N_MODE = 64,
  C_CM = C_MODE + N_MODE, N_CM = 5 * 5, C_CM1 = C_CM + N_CM, N_CM1 = 67 * 5, C_CM2 = C_CM1 + N_CM1, N_CM2 = 3 * 5 * 5 * 5,
  C_CFL = C_CM2 + N_CM2, N_CFL = 2 * 24,
  C_TX = C_CFL + N_CFL, N_TX = 5 * 5 * 4 * 3, C_TX1 = C_TX + N_TX, N_TX1 = 67 * 9, C_TX2 = C_TX1 + N_TX1, N_TX2 = 9 * 9 * 3,
  C_S = C_TX2 + N_TX2, N_S0 = 6 * 49 * 9, N_S1 = 6 * 243, N_S2 = 73 * 9 * 3, N_S = N_S0 + N_S1 + N_S2,  // signs
  C_DQ = C_S + N_S, N_DQ = 3 * 24,
  C_SUB = C_DQ + N_DQ, N_SUB = 4 * 2 * 3 * 2, // half of a 2:1 split: whole / two 4:1 strips / two square nodes
  C_DB = C_SUB + N_SUB, N_DB = 1,
  C_GR = C_DB + N_DB, N_GR = 32,
  NCTX = C_GR + N_GR,          // contexts with trained priors end here
  C_SCR = NCTX, N_SCR = 1024,  // screen tools: plain contexts, then hashed palette index contexts
  NCTXS = C_SCR + N_SCR, C_PIX = NCTXS, PIXBITS = 14, NCTX_SCR = C_PIX + (6 << PIXBITS)
};
enum { SCRSETS = 8 + 16 };
// three-input mixers: one weight set per syntax bin
enum { W_SIGN = 0, W_REM = 6, W_CBF = W_REM + 2 * 40, W_EOB = W_CBF + 3, W_MPM = W_EOB + 24, W_PART = W_MPM + 8, W_TX = W_PART + 3, W_CM = W_TX + 3, NW3 = W_CM + 5 };
#include "priors.h"   // trained start state: prior_c[] and prior_w[] for photos, sprior_c[] and sprior_w[] for screen pictures
// Start value of a context, packed in one byte: 0 = untrained, else 1 + 63 * confidence + log odds

typedef i32 V8 __attribute__((vector_size(32), aligned(4)));
struct Model {
  vector<Ctx> c; i32 w[MIXSETS + SCRSETS][8] = {}, w3[NW3][3]; vector<u32> cnt; // cnt: statistics for training only
  Model() : c(NCTX), cnt(2 * NCTX, 0) {
    bool have = sizeof(prior_c) == NCTX && sizeof(prior_w) / sizeof(prior_w[0]) == MIXSETS * NIN + NW3 * 3 && !NO_PRIOR;
    for (int i = 0; i < NCTX; i++) c[i] = start(have ? prior_c[i] : 0);
    for (int s = 0; s < MIXSETS + SCRSETS; s++) for (int i = 0; i < NIN; i++) w[s][i] = have && s < MIXSETS ? prior_w[s * NIN + i] * 4 : 8847;
    for (int s = 0; s < NW3; s++) for (int i = 0; i < 3; i++) w3[s][i] = have ? prior_w[MIXSETS * NIN + s * 3 + i] * 4 : 24000;
  }
  static Ctx start(int v) {
    static const u8 conf[4] = {3, 8, 17, 30}; if (!v) return Ctx{32768, 32768, 0};
    v--; u16 p = squashT[2048 + (v % 63 - 31) * 42]; return Ctx{p, p, conf[v / 63]};
  }
  void enableScreen() { // photo statistics do not help here: coefficient contexts start untrained
    bool have = sizeof(sprior_c) == NCTXS - C_PART && !NO_PRIOR; c.assign(NCTX_SCR, start(0)); cnt.resize(2 * NCTX_SCR, 0);
    if (!have) return;
    for (int i = C_PART; i < NCTXS; i++) c[i] = start(sprior_c[i - C_PART]);
    const i16* p = sprior_w; for (auto& s : w) for (int i = 0; i < NIN; i++) s[i] = *p++ * 4; for (auto& s : w3) for (i32& v : s) v = *p++ * 4;
  }
};

enum { ENC, DEC, EST };
template <int M> struct Coder {
  Model* m; typename std::conditional<M == EST, double, int>::type bits = 0;
  u32 x1 = 0, x2 = 0xffffffff, x = 0;
  vector<u8> out; const u8* in = 0; const u8* end = 0;
  Coder(Model* mm) : m(mm) {}
  int over = 0; int rd() { if (in < end) return *in++; over++; return 0; } // the encoder drops at most 4 bytes, all zero: over > 4 means a damaged file
  void start(const u8* p, const u8* e) { in = p; end = e; for (int i = 0; i < 4; i++) x = x << 8 | rd(); }
  inline int raw(int bit, u32 p16) {  // p16 = P(1)
    u32 r = x2 - x1, mid = x1 + (u32)(((u64)r * p16) >> 16);
    if constexpr (M == DEC) bit = x <= mid;
    if (bit) x2 = mid; else x1 = mid + 1;
    while (((x1 ^ x2) & 0xff000000) == 0) {
      if constexpr (M == ENC) out.push_back(x2 >> 24);
      x1 <<= 8; x2 = x2 << 8 | 255;
      if constexpr (M == DEC) x = x << 8 | rd();
    }
    return bit;
  }

  void flush() { // shortest tail that stays within [x1,x2] when padded with zeros
    if (x1 == 0) return;
    for (int nb = 1; nb <= 4; nb++) {
      u32 mask = nb == 4 ? 0 : 0xffffffffu >> (8 * nb);
      u64 v = ((u64)x1 + mask) & ~(u64)mask;
      if (v <= x2) { for (int i = 0; i < nb; i++) out.push_back((u8)(v >> (24 - 8 * i))); return; }
    }
  }
  static inline int pr(const Ctx& c) { return (c.p + c.f) >> 1; }
  static inline int prc(const Ctx& c) { return min(65535 - 32, max(32, pr(c))); }
  static inline void upd(Ctx& c, int bit) {
    int t = bit ? 65535 : 0;
    c.p += ((t - c.p) * rateT[c.n]) >> 15; c.f += ((t - c.f) * rateF[c.n]) >> 15; // stays within 0..65535
    if (c.n < LIM) c.n++;
  }
  inline int bin(int ctx, int bit) {
    Ctx& c = m->c[ctx];
    if constexpr (M == EST) { int p = prc(c); bits += costT[bit ? p >> 4 : 4096 - (p >> 4)]; return bit; }
    bit = raw(bit, prc(c)); upd(c, bit); if constexpr (M == ENC) m->cnt[ctx * 2 + bit]++; return bit;
  }
  inline int half(int bit) { if constexpr (M == EST) { bits += 1; return bit; } return raw(bit, 32768); }
  // binary decision from three contexts
  inline int bin3(int c0, int c1, int c2, int set, int bit) {
    Ctx* c[3] = {&m->c[c0], &m->c[c1], &m->c[c2]}; i32* w = m->w3[set]; int st[3]; i64 s = 0;
    for (int i = 0; i < 3; i++) { st[i] = stretchT[pr(*c[i]) >> 4]; s += (i64)w[i] * st[i]; }
    int p = squash((int)(s >> 16));
    if constexpr (M == EST) { bits += costT[bit ? p >> 4 : 4096 - (p >> 4)]; return bit; }
    bit = raw(bit, p); int err = (bit ? 65535 : 0) - p;
    for (int i = 0; i < 3; i++) { w[i] += (st[i] * err * LR3) >> 19; upd(*c[i], bit); }
    if constexpr (M == ENC) { m->cnt[c0 * 2 + bit]++; m->cnt[c1 * 2 + bit]++; m->cnt[c2 * 2 + bit]++; }
    return bit;
  }
#ifndef KRYMP_DECODER_ONLY
  // cost of a 0 and of a 1, encoder only
  inline void cost3(int c0, int c1, int c2, int set, float* o) const {
    const i32* w = m->w3[set]; i64 s = (i64)w[0] * stretchT[pr(m->c[c0]) >> 4] + (i64)w[1] * stretchT[pr(m->c[c1]) >> 4] + (i64)w[2] * stretchT[pr(m->c[c2]) >> 4];
    int p = squash((int)(s >> 16)) >> 4; o[0] = costT[4096 - p]; o[1] = costT[p];
  }
#endif
  // mixed binary decision
  static inline int predict(const Model* m, const int* ix, int set, int set2, int* st) {
    const i32 *w = m->w[set], *w2 = m->w[set2]; i64 s = 0;
    for (int i = 0; i < NIN; i++) { st[i] = stretchT[pr(m->c[ix[i]]) >> 4]; s += (i64)(w[i] + w2[i]) * st[i]; }
    return squash((int)(s >> 16));
  }
  inline int mix(const int* ix, int set, int set2, int bit) {
    Ctx* const base = m->c.data(); i32 *w = m->w[set], *w2 = m->w[set2]; V8 st = {}, a = *(V8*)w, b = *(V8*)w2, wt = a + b; i64 s = 0;
    for (int i = 0; i < NIN; i++) { const Ctx& c = base[ix[i]]; int v = stretchT[(c.p + c.f) >> 5]; st[i] = v; s += (i64)wt[i] * v; }
    const int p = squash((int)(s >> 16));
    if constexpr (M == EST) { bits += costT[bit ? p >> 4 : 4096 - (p >> 4)]; return bit; }
    bit = raw(bit, p);
    const int lr = set < MIXSETS ? (int)LR6 : (int)SCR_LR;      // |st| <= 2305, so st * err * lr fits 32 bits up to lr = 14
    const V8 g = (st * (((bit ? 65535 : 0) - p) * lr)) >> 19; *(V8*)w = a + g; *(V8*)w2 = b + g;
    for (int i = 0; i < NIN; i++) { upd(base[ix[i]], bit); if constexpr (M == ENC) m->cnt[ix[i] * 2 + bit]++; }
    return bit;
  }
};

// ------------------------------------------------------------ transforms
// Normative inverse transform: orthonormal basis times 4096, 16-bit inputs, 32-bit sums that cannot overflow.
enum { TXB = 12 };
static inline const i16* dctBasis(int l) { static const int o[7] = {0, 0, 0, 16, 80, 336, 1360}; return dctT + o[l]; }
static inline const i16* dstBasis(int l) { static const int o[7] = {0, 0, 0, 16, 80, 336, 0}; return dstT + o[l]; }
static inline int clip16(int v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
// coefficients carry coefShift extra bits (negative: fewer), so that 10-bit residuals of any size fit 16 bits
static inline int coefShift(int lw, int lh) { return 5 - ((lw + lh + 1) >> 1); }
// Rows first, then columns; 32-bit sums cannot overflow and are rounded once per pass, so any order of evaluation gives
// the same result. DCT basis functions are symmetric (even k) or antisymmetric (odd k), which saves half the products.
template <int W> static void invT(const i16* c, int lw, int lh, int kw, int nzw, int nzh, bool symH, bool symW, const i16* Th, const i16* Tw, i16* out) {
  const int H = 1 << lh, HW = W / 2, q = 5 - ((lh + 1) >> 1), s1 = TXB + coefShift(lw, lh) - q, s2 = TXB + q, r1 = 1 << (s1 - 1), r2 = 1 << (s2 - 1);
  i16 tmp[32][W];
  for (int v = 0; v < nzh; v++) {
    i16* t = tmp[v]; const i16* cc = c + v * kw;
    if (symW) {
      i32 e[HW] = {0}, o[HW] = {0};
      for (int u = 0; u < nzw; u++) { int a = cc[u]; if (!a) continue; const i16* b = Tw + u * W; i32* d = u & 1 ? o : e; for (int n = 0; n < HW; n++) d[n] += a * b[n]; }
      for (int n = 0; n < HW; n++) { t[n] = clip16((e[n] + o[n] + r1) >> s1); t[W - 1 - n] = clip16((e[n] - o[n] + r1) >> s1); }
    } else {
      i32 e[W] = {0};
      for (int u = 0; u < nzw; u++) { int a = cc[u]; if (!a) continue; const i16* b = Tw + u * W; for (int n = 0; n < W; n++) e[n] += a * b[n]; }
      for (int n = 0; n < W; n++) t[n] = clip16((e[n] + r1) >> s1);
    }
  }
  for (int m = 0; m < (symH ? H / 2 : H); m++) {
    i32 e[W] = {0}, o[W] = {0}; i16* p = out + m * W;
    if (symH) {
      for (int v = 0; v < nzh; v++) { int a = Th[v * H + m]; const i16* t = tmp[v]; i32* d = v & 1 ? o : e; for (int n = 0; n < W; n++) d[n] += a * t[n]; }
      i16* p2 = out + (H - 1 - m) * W;
      for (int n = 0; n < W; n++) { p[n] = clip16((e[n] + o[n] + r2) >> s2); p2[n] = clip16((e[n] - o[n] + r2) >> s2); }
    } else {
      for (int v = 0; v < nzh; v++) { int a = Th[v * H + m]; const i16* t = tmp[v]; for (int n = 0; n < W; n++) e[n] += a * t[n]; }
      for (int n = 0; n < W; n++) p[n] = clip16((e[n] + r2) >> s2);
    }
  }
}
// tx bit0: horizontal DST, bit1: vertical DST
static void inv(const i16* c, int lw, int lh, int tx, int nzw, int nzh, i16* out) {
  int kw = min(32, 1 << lw); bool sh = !(tx & 2), sw = !(tx & 1);
  const i16* Th = sh ? dctBasis(lh) : dstBasis(lh); const i16* Tw = sw ? dctBasis(lw) : dstBasis(lw);
  switch (lw) { case 2: invT<4>(c, lw, lh, kw, nzw, nzh, sh, sw, Th, Tw, out); break; case 3: invT<8>(c, lw, lh, kw, nzw, nzh, sh, sw, Th, Tw, out); break;
    case 4: invT<16>(c, lw, lh, kw, nzw, nzh, sh, sw, Th, Tw, out); break; case 5: invT<32>(c, lw, lh, kw, nzw, nzh, sh, sw, Th, Tw, out); break; default: invT<64>(c, lw, lh, kw, nzw, nzh, sh, sw, Th, Tw, out); }
}

// ------------------------------------------------------------ scans, quant matrices
static vector<u16> scanT[7][7];           // coefficient index (y*kw+x), low to high frequency
static vector<i32> qmT[2][7][7];          // relative step per coefficient, times 64
struct ScanPos { u16 pos, pad, z, b1, b3; u8 x, y, z3, zr, bn, bc; };   // pad: index in TB::a, others: position part of the contexts
static vector<ScanPos> scanP[7][7];
static void initScanPos();
static void initScans() {
  for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) {
    int kw = min(32, 1 << lw), kh = min(32, 1 << lh);
    vector<std::pair<int, int>> v;
    for (int y = 0; y < kh; y++) for (int x = 0; x < kw; x++) {
      int k = x * (64 >> lw) + y * (64 >> lh);
      v.push_back({k * 128 + ((k / max(64 >> lw, 64 >> lh)) & 1 ? x : y), y * kw + x});
    }
    std::sort(v.begin(), v.end());
    for (auto& a : v) scanT[lw][lh].push_back((u16)a.second);
  }
  initScanPos();
}

// relative step in 1/64: size factor * (1 + slope * radius^e). The luma slope grows with the step: coarse files drop fine detail first.
static void initQM(int q) {
  for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) for (int c = 0; c < 2; c++) {
    int kw = min(32, 1 << lw), kh = min(32, 1 << lh), slope = c ? 60 : max(6, q + 5); // in 1/20
    auto& t = qmT[c][lw][lh]; t.resize(kw * kh); const u16* rad = c ? radChromaT : radLumaT;
    for (int y = 0; y < kh; y++) for (int x = 0; x < kw; x++) {
      int fx = x << (6 - lw), fy = y << (6 - lh), a = max(fx, fy), b = min(fx, fy);
      t[y * kw + x] = (i32)((sizeT[lw + lh - 4] * (i64)(20 * 16384 + slope * rad[a * (a + 1) / 2 + b]) + 10485760) / 20971520); // 20 * 2^20
    }
  }
}

// ------------------------------------------------------------ frame state
enum { T_INTRA = 0, T_IBC = 1, T_PAL = 2, PALMAX = 24, PPMAX = 48, NBV = 8 };
struct Col { i16 v[3]; bool operator==(const Col& o) const { return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2]; } bool operator<(const Col& o) const { return v[0] != o.v[0] ? v[0] < o.v[0] : v[1] != o.v[1] ? v[1] < o.v[1] : v[2] < o.v[2]; } };
struct ScrState { int np = 0; Col pp[PPMAX]; i16 bv[NBV][2] = {}; }; // recently used colours and copy offsets
struct Frame {
  bool screen = false; ScrState ss; vector<u8> tool;
  int w, h, W, H, w4, h4;                 // real size, padded size (multiple of 8), 4x4 units
  vector<i16> pl[3];
  vector<u8> dec, mode, lw, lh, en[3]; vector<i16> qi; // per 4x4
  struct Band { u8 b[16]; }; vector<Band> bd[3]; // per 4x4: mean level magnitude per frequency band, 1/16 units (NBAND used)
  Frame(int ww, int hh) : w(ww), h(hh) {
    W = (w + 7) & ~7; H = (h + 7) & ~7; w4 = W / 4; h4 = H / 4;
    for (auto& p : pl) p.assign(W * H, 512);
    dec.assign(w4 * h4, 0); mode = lw = lh = tool = dec; for (auto& e : en) e = dec; for (auto& e : bd) e.assign(w4 * h4, Band()); qi.assign(w4 * h4, 0);
  }
};
// quantiser step for q and twice the area offset, in 1/4096 of a 10-bit sample unit: 2 * 2^(q/12 + dq2/16)
static i64 stepQ12(int q, int dq2) {
  int e = max(-480, min(1152, 4 * q + 3 * dq2)) + 480, s = e / 48 - 10 - 7; // stepT has 20 fractional bits, wanted: 13
  return s >= 0 ? (i64)stepT[e % 48] << s : ((i64)stepT[e % 48] + (1LL << (-s - 1))) >> -s;
}
static i64 planeStepQ(i64 s, int pl) { return pl == 0 ? s : (s * (pl == 1 ? 333 : 282) + 128) >> 8; } // chroma steps: 1.3 and 1.1 times luma

// ------------------------------------------------------------ intra prediction
enum { M_PLANAR = 0, M_DC = 1, M_H = 18, M_V = 50, NMODES = 67 };
static const int angT[33] = {32,29,26,23,20,18,16,14,12,10,8,6,4,3,2,1,0,-1,-2,-3,-4,-6,-8,-10,-12,-14,-16,-18,-20,-23,-26,-29,-32};
struct Refs { i16 a_[160], l_[160]; i16* a() { return a_ + 16; } i16* l() { return l_ + 16; } }; // index -1 = corner
static void getRefs(const Frame& f, int pl, int x, int y, int w, int h, Refs& R) {
  const i16* p = f.pl[pl].data(); int W = f.W, n = w + h;
  i16 *a = R.a(), *l = R.l();
  // line: bottom-left ... corner ... above-right
  i16 buf[260]; bool ok[260]; bool any = false; int k = 0;
  auto av = [&](int xx, int yy) { return xx >= 0 && yy >= 0 && xx < f.W && yy < f.H && f.dec[(yy >> 2) * f.w4 + (xx >> 2)]; };
  for (int i = n - 4; i >= 0; i -= 4) { bool o = av(x - 1, y + i); for (int j = 3; j >= 0; j--) { ok[k] = o; if (o) buf[k] = p[(y + i + j) * W + x - 1]; k++; } any |= o; }
  { bool o = av(x - 1, y - 1); ok[k] = o; if (o) buf[k] = p[(y - 1) * W + x - 1]; k++; any |= o; }
  for (int i = 0; i < n; i += 4) { bool o = av(x + i, y - 1); for (int j = 0; j < 4; j++) { ok[k] = o; if (o) buf[k] = p[(y - 1) * W + x + i + j]; k++; } any |= o; }
  if (!any) for (int i = 0; i < k; i++) buf[i] = 512;
  else { int j = 0; while (!ok[j]) j++; for (int i = 0; i < j; i++) buf[i] = buf[j]; for (int i = j + 1; i < k; i++) if (!ok[i]) buf[i] = buf[i - 1]; }
  for (int i = 0; i < n; i++) { l[i] = buf[n - 1 - i]; a[i] = buf[n + 1 + i]; }
  a[-1] = l[-1] = buf[n];
}
static int log2i(int v) { return 31 - __builtin_clz(v); }
static int dcVal(Refs& R, int w, int h) {
  i16 *a = R.a(), *l = R.l(); int s = 0;
  if (w >= h) for (int i = 0; i < w; i++) s += a[i];
  if (h >= w) for (int i = 0; i < h; i++) s += l[i];
  int n = w == h ? 2 * w : max(w, h); return (s + n / 2) / n;
}
static void predict(Refs& R, int w, int h, int mode, i16* out) {
  i16 *a = R.a(), *l = R.l(); int lw = log2i(w), lh = log2i(h);
  if (mode <= M_DC) {
    if (mode == M_DC) { int d = dcVal(R, w, h); for (int i = 0; i < w * h; i++) out[i] = d; }
    else {
      i16 fa[130], fl[130];
      bool flt = w * h > 32;
      for (int i = 0; i <= w; i++) fa[i] = flt ? (a[i - 1] + 2 * a[i] + a[min(i + 1, w + h - 1)] + 2) >> 2 : a[i];
      for (int i = 0; i <= h; i++) fl[i] = flt ? (l[i - 1] + 2 * l[i] + l[min(i + 1, w + h - 1)] + 2) >> 2 : l[i];
      for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int H = ((w - 1 - x) * fl[y] + (x + 1) * fa[w]) << lh, V = ((h - 1 - y) * fa[x] + (y + 1) * fl[h]) << lw;
        out[y * w + x] = (H + V + w * h) >> (lw + lh + 1);
      }
    }
    int sc = (lw + lh - 2) >> 2;
    i16 wx[64]; int nx = 0; for (int x = 0; x < w; x++) { wx[x] = 32 >> min(31, (x << 1) >> sc); nx += wx[x] > 0; }
    for (int y = 0; y < h; y++) { int wt = 32 >> min(31, (y << 1) >> sc), n = wt ? w : (nx + 3) & ~3; i16* o = out + y * w;
      for (int x = 0; x < n; x++) o[x] = (l[y] * wx[x] + a[x] * wt + (64 - wx[x] - wt) * o[x] + 32) >> 6; }
    return;
  }
  bool vert = mode >= 34;
  int ang = vert ? angT[66 - mode] : angT[mode - 2];
  // For vertical modes main = above. mode 66: +32 (above-right), 50: 0, 34: -32.
  i16* mn = vert ? a : l; i16* sd = vert ? l : a;
  int mw = vert ? w : h, mh = vert ? h : w; // along main, away from main
  i16 rb[300]; i16* r = rb + 80;            // r[0] = corner
  int n = w + h;
  for (int i = -1; i < n; i++) r[i + 1] = mn[i];
  for (int i = n + 1; i < n + 8; i++) r[i] = r[n];
  if (ang < 0) {
    int ext = ((mh * -ang) >> 5) + 3, ia = 8192 * 2 / -ang; // side sample per main step, 1/512
    for (int k = 1; k <= ext; k++) r[-k] = sd[min(n - 1, -1 + ((k * ia + 256) >> 9))];
  } else { r[-1] = sd[0]; r[-2] = sd[1]; }
  int dist = min(abs(mode - M_H), abs(mode - M_V));
  static const int thr[7] = {24, 24, 24, 14, 2, 0, 0};
  bool gauss = dist > thr[(lw + lh) >> 1] ;
  alignas(32) i16 tb[4096];
  for (int y = 0; y < mh; y++) { i16* tmp = vert ? out + y * w : tb + y * mw;
    int pos = (y + 1) * ang, ip = pos >> 5, fr = pos & 31;
    const i16* s = r + ip; // s[x+1] base
    if (!gauss && fr == 0) for (int x = 0; x < mw; x++) tmp[x] = s[x + 1];
    else {
      int c0, c1, c2, c3;
      if (gauss) { c0 = 32 - fr; c1 = 64 - fr; c2 = 32 + fr; c3 = fr; } else { const i16* k = cubicT + fr * 4; c0 = k[0]; c1 = k[1]; c2 = k[2]; c3 = k[3]; }
#define FIR(n) for (int x = 0; x < n; x++) { int v = (c0 * s[x] + c1 * s[x + 1] + c2 * s[x + 2] + c3 * s[x + 3] + 64) >> 7; tmp[x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
      if (mw == 4) FIR(4) else if (mw == 8) FIR(8) else FIR((mw & ~15))
#undef FIR
    }
  }
  if (!vert) { // transpose tb (mh rows of mw) into out (mw rows of mh)
    if (mw >= 8 && mh >= 8) {
      typedef i16 V __attribute__((vector_size(16)));
      for (int y = 0; y < mh; y += 8) for (int x = 0; x < mw; x += 8) {
        V d[8], e[8]; for (int j = 0; j < 8; j++) memcpy(&d[j], tb + (y + j) * mw + x, 16);
        for (int k = 0; k < 3; k++) { for (int j = 0; j < 4; j++) { e[2 * j] = __builtin_shufflevector(d[j], d[j + 4], 0, 8, 1, 9, 2, 10, 3, 11); e[2 * j + 1] = __builtin_shufflevector(d[j], d[j + 4], 4, 12, 5, 13, 6, 14, 7, 15); } memcpy(d, e, sizeof d); }
        for (int j = 0; j < 8; j++) memcpy(out + (x + j) * w + y, &d[j], 16);
      }
    } else for (int y = 0; y < mh; y++) for (int x = 0; x < mw; x++) out[x * w + y] = tb[y * mw + x];
  }
  if (ang == 0) { // boundary smoothing for pure H/V
    int sc = (lw + lh - 2) >> 2, c = a[-1];
    if (vert) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int wl = 32 >> min(31, (x << 1) >> sc); if (!wl) break; int v = out[y * w + x] + (((l[y] - c) * wl + 32) >> 6); out[y * w + x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
    else for (int y = 0; y < h; y++) { int wt = 32 >> min(31, (y << 1) >> sc); if (!wt) break; for (int x = 0; x < w; x++) { int v = out[y * w + x] + (((a[x] - c) * wt + 32) >> 6); out[y * w + x] = v < 0 ? 0 : v > 1023 ? 1023 : v; } }
  }
}
static void cflPred(const i16* recY, int stride, int w, int h, int dc, int alpha, i16* out) {
  int s = 0; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) s += recY[y * stride + x];
  int mean = (s + w * h / 2) / (w * h);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int v = dc + ((alpha * (recY[y * stride + x] - mean) + 8) >> 4); out[y * w + x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
}
static int modeClass(int m) { return m <= M_DC ? 0 : m < 28 ? (m > 8 ? 1 : 3) : m > 40 ? (m < 60 ? 2 : 3) : 3; }

// ------------------------------------------------------------ syntax shared by enc / dec / estimate
struct Leaf {
  int x, y, w, h; u8 mode = 0, cmode = 0, tx = 0; i16 alpha[2] = {0, 0};
  vector<i16> lev[3];                      // levels in scan order, size = eob
  u8 tool = T_INTRA; i16 bx = 0, by = 0; vector<Col> pal; vector<u8> idx; // screen tools
};
static u8 bandT[7][7][1024]; static u16 bandN[7][7][NBAND]; static u8 bandQ[256];
static void initBands() { // frequency bands: DC corner, three rings times (horizontal, vertical, diagonal), outer corner
  for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) {
    int kw = min(32, 1 << lw), kh = min(32, 1 << lh); memset(bandN[lw][lh], 0, sizeof bandN[lw][lh]);
    for (int y = 0; y < kh; y++) for (int x = 0; x < kw; x++) {
      int fx = (x * 16) >> lw, fy = (y * 16) >> lh, r = fx + fy, b = r < 2 ? 0 : r >= 15 ? 10 : (r < 5 ? 1 : r < 9 ? 4 : 7) + (fx > 2 * fy ? 0 : fy > 2 * fx ? 1 : 2);
      bandT[lw][lh][y * kw + x] = b; bandN[lw][lh][b]++;
    }
  }
  static const u8 th[11] = {1, 2, 3, 5, 8, 12, 18, 28, 44, 76, 140};
  for (int i = 0; i < 256; i++) { int k = 0; while (k < 11 && i >= th[k]) k++; bandQ[i] = k; }
}
struct TB { // coefficient block context
  int pl, lw, lh, kw, kh, tx, mc, nb;      // nb: neighbour energy
  i16 a[34 * 34];                          // |level| with padding
  const i16* yA; const i16* cbA;           // co-located magnitudes (chroma)
  int mode; i16 sg[34 * 34]; const i16 *yS, *cS; i64 colS[32], rowS[32]; // signed levels; edge sums for sign contexts
  u8 bq[16];                               // neighbour magnitude class per band
  int b0, b1, b2, b3, b4, b5, set, set2;   // block part of the contexts
};
static const u8 mqT[32] = {0,1,2,3,4,5,5,6,6,6,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8};
static const u8 zoneT[64] = {0,1,2,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5};
static const u8 bT[32] = {0,1,2,3,4,4,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7};
struct LevCtx { int ix[NIN]; int set, set2, rq, pc, r1, r2; };
static const int btStride[NIN] = {6 * 9, 25 * 64, 9 * 12 * 4, 4 * 4 * 16 * 5, 4 * 4 * 3 * 3 * 5, 12 * 16 * 3};
static const u8 fT[48] = {0,1,2,3,4,5,6,7,8,8,9,9,10,10,10,11,11,11,11,12,12,12,12,12,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,15};
static u8 rqT[701];
static void initScanPos() {
  for (int g = 0; g <= 700; g++) rqT[g] = g < 4 ? g / 2 : g < 10 ? 2 + (g - 4) / 3 : g < 16 ? 4 : g < 24 ? 5 : g < 32 ? 6 : g < 44 ? 7 : g < 60 ? 8 : g < 84 ? 9 : g < 120 ? 10 : g < 170 ? 11 : g < 250 ? 12 : g < 400 ? 13 : g < 700 ? 14 : 15;
  for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) for (int p : scanT[lw][lh]) {
    int kw = min(32, 1 << lw), x = p % kw, y = p / kw, z = zoneT[x + y]; ScanPos s;
    s.pos = p; s.zr = z < 2 ? 0 : z < 4 ? 1 : 2; s.bn = bandT[lw][lh][p]; s.bc = s.bn < 1 ? 0 : s.bn < 7 ? 1 : 2; s.pad = y * 34 + x; s.x = x; s.y = y; s.z = z * 9; s.z3 = min(z, 3); s.b1 = bT[y] * 8 + bT[x]; s.b3 = (min(3, bT[y] >> 1) * 4 + min(3, bT[x] >> 1)) * 5;
    scanP[lw][lh].push_back(s);
  }
}
static void initTables() { initEntropy(); initBands(); initScans(); }
static void ctxBases(TB& t) {
  int pc = t.pl > 0, sz = max(t.lw, t.lh) - 2;
  t.b0 = C_A + (t.pl * 3) * 54; t.b1 = C_B + (pc * 3) * 1600 + ((t.lw - 2) * 5 + t.lh - 2) * 64; t.b2 = C_C + (t.pl * 3) * 432;
  t.b3 = C_D + (pc * 3) * 1280 + (t.tx * 4 + t.mc) * 80; t.b4 = C_E + (pc * 3) * 720 + sz; t.b5 = C_H + (t.pl * 3) * 576;
  t.set = (t.pl * 3) * 9 + min(8, t.lw + t.lh - 4); t.set2 = SETS_A + (t.pl * 3) * 9;
}
static inline void levCtx(const TB& t, const ScanPos& e, LevCtx& L) {
  const i16* p = t.a + e.pad;
  int r = p[1], b = p[34], d = p[35], r2 = p[2], b2 = p[68], s = r + b + d + r2 + b2, g = s + r + b + p[36] + p[69];
  int mq = mqT[min(31, s)], bq = t.bq[e.bn]; L.rq = g; L.r1 = s; // turned into contexts by remCtx when needed
  L.ix[0] = t.b0 + e.z + mq;
  L.ix[1] = t.b1 + e.b1;
  int c2;
  if (!t.pl) c2 = bq; else { const i16* yp = t.yA + e.pad; int ym = min(2, (int)yp[0]), cm = t.pl == 2 ? min(2, (int)t.cbA[e.pad]) : min(2, (yp[1] + yp[34] + 1) >> 1); c2 = ym * 3 + cm; }
  L.ix[2] = t.b2 + (mq * 12 + c2) * 4 + e.z3;
  L.ix[3] = t.b3 + e.b3 + min(mq, 4);
  L.ix[4] = t.b4 + (((min(r, 3) * 4 + min(b, 3)) * 3 + min(d, 2)) * 3 + min(r2 + b2, 2)) * 5;
  L.ix[5] = t.b5 + (bq * 16 + fT[min(47, g)]) * 3 + e.bc;
  L.set = t.set; L.set2 = t.set2 + mq;
}
static inline void remCtx(const TB& t, const ScanPos& e, LevCtx& L) { // contexts used only for levels above 2
  int m = L.r1; L.pc = t.pl > 0; L.rq = rqT[min(700, L.rq)];
  L.r1 = (L.pc * 12 + t.bq[e.bn]) * 4 + (m < 6 ? 0 : m < 12 ? 1 : m < 24 ? 2 : 3); L.r2 = t.pl * 16 + min(15, (t.lw + t.lh - 4) / 2 * 3 + e.zr);
}
static inline void bump(LevCtx& L) { for (int i = 0; i < NIN; i++) L.ix[i] += btStride[i]; L.set += 9; L.set2 += 9; }
template <int M> static int codeRem(Coder<M>& c, const LevCtx& L, int v) { // exp-golomb with adaptive prefix
  int base = C_REM + (L.pc * 16 + L.rq) * 40, b1 = C_R1 + L.r1 * 40, b2 = C_R2 + L.r2 * 40, ws = W_REM + L.pc * 40, k = 0;
  auto B = [&](int o, int b) { return c.bin3(base + o, b1 + o, b2 + o, ws + o, b); };
  if (M != DEC) k = log2i(v + 1);
  int i = 0;
  while (i < 20 && B(min(i, 15), M == DEC ? 0 : i < k)) i++; // cap bounds corrupt input
  if constexpr (M == DEC) k = i;
  int r = 1;
  for (int j = k - 1; j >= 0; j--) {
    int b = M == DEC ? 0 : ((v + 1) >> j) & 1;
    b = j == k - 1 ? B(16 + min(k, 7), b) : j == k - 2 ? B(24 + min(k, 7) * 2 + (r & 1), b) : c.half(b);
    r = r * 2 + b;
  }
  return r - 1;
}
struct EobCtx { int b0, b1, b2, ws; };
static EobCtx eobCtx(const TB& t) {
  int ar = min(8, t.lw + t.lh - 4), top = 0; for (int b = 1; b < NBAND; b++) if (t.bq[b]) top = b == 10 ? 4 : (b + 2) / 3; // highest active ring next door
  return {C_EOB + (t.pl * 25 + (t.lw - 2) * 5 + t.lh - 2) * 24 + (t.pl ? 0 : (t.nb > 2) * 12), C_EOB1 + ((t.pl * 9 + ar) * 30 + top * 6 + min(5, (t.bq[1] + t.bq[2] + t.bq[3]) / 3 + (t.bq[4] > 0))) * 12,
    C_EOB2 + (((t.lw - 2) * 5 + t.lh - 2) * 16 + t.tx * 4 + t.mc) * 36 + t.pl * 12, W_EOB + (t.pl > 0) * 12};
}
template <int M> static int codeEob(Coder<M>& c, const TB& t, int eob) { // 1..1024
  EobCtx E = eobCtx(t);
  int mx = log2i(t.kw * t.kh), k = M == DEC ? 0 : log2i(eob), i = 0; // eob==kw*kh gives k==mx
  while (i < mx && c.bin3(E.b0 + i, E.b1 + i, E.b2 + i, E.ws + i, M == DEC ? 0 : i < k)) i++;
  if constexpr (M == DEC) k = i;
  if (k == mx) return 1 << mx;
  int r = 1;
  for (int j = k - 1; j >= 0; j--) {
    int b = M == DEC ? 0 : (eob >> j) & 1, d = k - 1 - j;
    b = d < 2 ? c.bin(C_EOBX + ((t.pl > 0) * 12 + k) * 3 + (d ? 1 + (r & 1) : 0), b) : c.half(b);
    r = r * 2 + b;
  }
  return r;
}
static const int edgeN[7] = {0, 0, 2048, 2896, 4096, 5793, 8192};
static inline int edgeW(int l, int k) { return max(1, (dctBasis(l)[k << l] * edgeN[l] + 32768) >> 16); } // first sample of basis function k, times 64 sqrt(N)
// Prediction is accurate next to the reference samples, so the residual there is near zero. That ties the sign of a
// coefficient to the sum of the higher ones in its row and column. Chroma signs also follow luma and the other chroma plane.
static inline int sgn3(int v) { return v > 0 ? 1 : v < 0 ? 2 : 0; }
static inline int edgeClass(i64 s, i64 me) { i64 a = s < 0 ? -s : s; int k = a * 8 < me ? 0 : a * 2 < me ? 1 : a * 2 < me * 3 ? 2 : 3; return s < 0 ? 3 - k : 3 + k; }
template <int M> static inline int codeSign(Coder<M>& c, TB& t, const ScanPos& e, int a, int bit) {
  if constexpr (M == EST) { c.bits += 1; return bit; }
  const int x = e.x, y = e.y, o = e.pad; if (!t.pl && x + y >= SGZ) return c.half(bit);
  const i16* p = t.sg + o; int qa = min(a, 2000) * ((qmT[t.pl > 0][t.lw][t.lh][e.pos] + 2) >> 2), ex = edgeW(t.lw, x), ey = edgeW(t.lh, y);
  int cc = edgeClass(t.colS[x], (i64)qa * ey), cr = edgeClass(t.rowS[y], (i64)qa * ex);
  int k = t.pl ? 3 + t.pl : t.tx, zx = x > 1 ? 2 : x, zy = y > 1 ? 2 : y, n;
  if (t.pl) { int l = sgn3(t.yS[o]), b = t.pl == 2 ? sgn3(t.cS[o]) * (abs(t.cS[o]) > 1 ? 2 : 1) : 0; n = ((l * 5 + b) * 3 + sgn3(p[1])) * 3 + sgn3(p[34]); }
  else n = (((sgn3(p[1]) * 3 + sgn3(p[34])) * 3 + sgn3(p[35])) * 3 + sgn3(p[2])) * 3 + sgn3(p[68]);
  int md = t.pl ? 67 + t.mode : t.mode;
  bit = c.bin3(C_S + ((k * 7 + cc) * 7 + cr) * 9 + zy * 3 + zx, C_S + N_S0 + k * 243 + n, C_S + N_S0 + N_S1 + ((md * 3 + zy) * 3 + zx) * 3 + min(a, 3) - 1, W_SIGN + k, bit);
  i64 v = bit ? -qa : qa; t.colS[x] += v * ey; t.rowS[y] += v * ex; t.sg[o] = (i16)(bit ? -min(a, 30000) : min(a, 30000));
  return bit;
}
// lev: scan order. In DEC fills lev and t.a ; in others t.a is filled too.
template <int M> static void codeCoefs(Coder<M>& c, TB& t, vector<i16>& lev) {
  const ScanPos* sc = scanP[t.lw][t.lh].data();
  int eob = codeEob(c, t, (int)lev.size());
  if constexpr (M == DEC) lev.assign(eob, 0);
  for (int y = 0; y < t.kh + 2; y++) memset(t.a + y * 34, 0, (t.kw + 2) * 2), memset(t.sg + y * 34, 0, (t.kw + 2) * 2);
  memset(t.colS, 0, sizeof t.colS); memset(t.rowS, 0, sizeof t.rowS);
  for (int i = eob - 1; i >= 0; i--) {
    int v = M == DEC ? 0 : abs(lev[i]);
    LevCtx L; levCtx(t, sc[i], L);
    int s = 1;
    if (i != eob - 1) s = c.mix(L.ix, L.set, L.set2, v > 0);
    if (!s) continue;
    bump(L); int a = 1;
    if (c.mix(L.ix, L.set, L.set2, v > 1)) { a = 2; bump(L); if (c.mix(L.ix, L.set, L.set2, v > 2)) { remCtx(t, sc[i], L); a = min(32767, 3 + codeRem(c, L, v - 3)); } }
    int sg = codeSign(c, t, sc[i], a, M == DEC ? 0 : lev[i] < 0);
    if constexpr (M == DEC) lev[i] = sg ? -a : a;
    t.a[sc[i].pad] = (i16)min(a, 30000);
  }
}
static int energy(const vector<i16>& lev, int w, int h) {
  if (lev.empty()) return 0;
  int s = 0; for (int v : lev) s += abs(v);
  int r = s * 32 / (w * h); return r < 1 ? 1 : r < 4 ? 2 : r < 16 ? 3 : 4;
}
static void mpmList(const Frame& f, int x, int y, int w, int h, int* mp) {
  auto md = [&](int xx, int yy) { return xx >= 0 && yy >= 0 && f.dec[(yy >> 2) * f.w4 + (xx >> 2)] ? (int)f.mode[(yy >> 2) * f.w4 + (xx >> 2)] : 0; };
  int L = md(x - 1, y + h - 1), A = md(x + w - 1, y - 1), n = 0;
  auto add = [&](int m) { for (int i = 0; i < n; i++) if (mp[i] == m) return; if (n < 6) mp[n++] = m; };
  auto nb = [&](int m, int d) { return 2 + (m - 2 + d + 65) % 65; };
  add(L); add(A); add(M_PLANAR); add(M_DC);
  if (L > 1) { add(nb(L, 1)); add(nb(L, -1)); }
  if (A > 1) { add(nb(A, 1)); add(nb(A, -1)); }
  add(M_V); add(M_H); add(nb(M_V, 4)); add(nb(M_V, -4));
}
static void mpmCtx(const int* mp, int sz, int* b) {
  int nk = mp[0] < 2 ? (mp[1] < 2 ? 0 : 1) : mp[1] < 2 ? 2 : abs(mp[0] - mp[1]) < 4 ? 3 : 4; b[0] = C_MPM1 + (nk * 25 + sz) * 8; b[1] = C_MPM2 + mp[0] * 8;
}
template <int M> static int codeMode(Coder<M>& c, const int* mp, int mode, int szc, int sz) {
  int b[2]; mpmCtx(mp, sz, b); const int b1 = b[0], b2 = b[1];
  int idx = -1; if (M != DEC) for (int i = 0; i < 6; i++) if (mp[i] == mode) idx = i;
  if (c.bin3(C_MPM + szc * 8, b1, b2, W_MPM, idx >= 0)) {
    int i = 0; while (i < 5 && c.bin3(C_MPM + szc * 8 + 1 + i, b1 + 1 + i, b2 + 1 + i, W_MPM + 1 + i, M == DEC ? 0 : idx > i)) i++;
    return mp[i];
  }
  int s[6]; memcpy(s, mp, 24); std::sort(s, s + 6);
  int v = 0; if (M != DEC) { v = mode; for (int i = 5; i >= 0; i--) if (mode > s[i]) v--; }
  int r = 1; for (int j = 5; j >= 0; j--) r = r * 2 + c.bin(C_MODE + r, (v >> j) & 1);
  v = r - 64; for (int i = 0; i < 6; i++) if (v >= s[i]) v++;
  return min(v, NMODES - 1);
}
static int nbEnergy(const Frame& f, int pl, int x, int y, int w, int h) {
  int e = 0, xm = x + w / 2, ym = y + h / 2;
  if (x > 0) e += f.en[pl][(ym >> 2) * f.w4 + ((x - 1) >> 2)];
  if (y > 0) e += f.en[pl][((y - 1) >> 2) * f.w4 + (xm >> 2)];
  return e; // 0..8
}
enum { CM_DM, CM_CFL, CM_PLANAR, CM_DC, CM_V, CM_H, NCM };
static int cmodeToMode(int cm, int lm) { switch (cm) { case CM_DM: return lm; case CM_PLANAR: return M_PLANAR; case CM_DC: return M_DC; case CM_V: return M_V; default: return M_H; } }
template <int M> static int codeCMode(Coder<M>& c, int cm, int szc, const Leaf& L, const Frame& f) {
  int b = C_CM + szc * 5, b1 = C_CM1 + L.mode * 5, b2 = C_CM2 + ((L.lev[0].empty() ? 0 : L.lev[0].size() < 8 ? 1 : 2) * 25 + min(4, nbEnergy(f, 1, L.x, L.y, L.w, L.h)) * 5 + min(4, nbEnergy(f, 2, L.x, L.y, L.w, L.h))) * 5;
  auto B = [&](int o, int v) { return c.bin3(b + o, b1 + o, b2 + o, W_CM + o, v); };
  if (B(0, cm == CM_CFL)) return CM_CFL;
  if (B(1, cm == CM_DM)) return CM_DM;
  if (B(2, cm >= CM_V)) return CM_V + B(3, cm == CM_H);
  return CM_PLANAR + B(4, cm == CM_DC);
}
template <int M> static void codeAlpha(Coder<M>& c, i16* al) {
  for (int p = 0; p < 2; p++) {
    int b = C_CFL + p * 24, v = al[p], a = abs(v);
    if (!c.bin(b, a > 0)) { al[p] = 0; continue; }
    int s = c.bin(b + 1 + (p && al[0] ? (al[0] > 0 ? 1 : 2) : 0), v < 0), i = 1;
    while (i < 32 && c.bin(b + 4 + min(i, 19), a > i)) i++;
    al[p] = s ? -i : i;
  }
}
static int nbCbf(const Frame& f, int pl, int x, int y, int w, int h) {
  int e = 0, xm = x + w / 2, ym = y + h / 2;
  if (x > 0) e += f.en[pl][(ym >> 2) * f.w4 + ((x - 1) >> 2)] > 0;
  if (y > 0) e += f.en[pl][((y - 1) >> 2) * f.w4 + (xm >> 2)] > 0;
  return e;
}
struct Ctx3 { int c0, c1, c2, w; };
template <int M> static inline int bin3(Coder<M>& c, const Ctx3& k, int b) { return c.bin3(k.c0, k.c1, k.c2, k.w, b); }
static Ctx3 cbfCtx(const Frame& f, int pl, const Leaf& L) {
  int s = min(8, log2i(L.w) + log2i(L.h) - 4), o = pl == 0 ? 0 : pl == 1 ? !L.lev[0].empty() : !L.lev[1].empty() ? 2 : !L.lev[0].empty();
  int c0 = C_CBF + ((pl * 9 + s) * 3 + nbCbf(f, pl, L.x, L.y, L.w, L.h)) * 3 + o;
  int k = pl ? 6 + L.cmode : 0, sz = (log2i(L.w) - 2) * 5 + log2i(L.h) - 2; if (!pl) k = L.mode == M_PLANAR ? 0 : L.mode == M_DC ? 1 : 1 + modeClass(L.mode);
  return {c0, C_CBF1 + (pl * 9 + s) * 9 + nbEnergy(f, pl, L.x, L.y, L.w, L.h), C_CBF2 + ((pl * 12 + k) * 3 + o) * 25 + sz, W_CBF + pl};
}
static int szClass(int w, int h) { int s = log2i(w) + log2i(h); return s <= 5 ? 0 : s <= 8 ? 1 : 2; }
static bool txAllowed(int w, int h) { return max(w, h) <= 32; }
template <int M> static int codeTx(Coder<M>& c, const Frame& f, const Leaf& L, int tx) {
  int b = C_TX + (((log2i(L.w) - 2) * 5 + log2i(L.h) - 2) * 4 + modeClass(L.mode)) * 3;
  int b1 = C_TX1 + (L.mode * 3 + szClass(L.w, L.h)) * 3, b2 = C_TX2 + (min(8, log2i(L.w) + log2i(L.h) - 4) * 9 + nbEnergy(f, 0, L.x, L.y, L.w, L.h)) * 3;
  int h = c.bin3(b, b1, b2, W_TX, tx & 1), v = c.bin3(b + 1 + h, b1 + 1 + h, b2 + 1 + h, W_TX + 1 + h, tx >> 1);
  return h | v << 1;
}
static void nbBands(const Frame& f, int pl, const Leaf& L, u8* bq) { // mean band magnitudes of the left and above blocks
  int s[16] = {0}, n = 0; const auto* B = f.bd[pl].data();
  auto add = [&](int i) { for (int b = 0; b < 16; b++) s[b] += B[i].b[b]; n++; };
  if (L.x > 0) for (int k = 0; k < 4; k++) add(((L.y + (L.h * (2 * k + 1) >> 3)) >> 2) * f.w4 + ((L.x - 1) >> 2));
  if (L.y > 0) for (int k = 0; k < 4; k++) add(((L.y - 1) >> 2) * f.w4 + ((L.x + (L.w * (2 * k + 1) >> 3)) >> 2));
  int sh = n > 4 ? 3 : 2; for (int b = 0; b < NBAND; b++) bq[b] = bandQ[n ? (s[b] + (1 << sh >> 1)) >> sh : 0];
}
static Frame::Band bands(const vector<i16>& lev, int lw, int lh) {
  Frame::Band r = Frame::Band(); if (lev.empty()) return r;
  int s[NBAND] = {0}; const u16 *sc = scanT[lw][lh].data(), *n = bandN[lw][lh]; const u8* bt = bandT[lw][lh];
  for (size_t i = 0; i < lev.size(); i++) s[bt[sc[i]]] += abs(lev[i]);
  for (int b = 0; b < NBAND; b++) if (n[b]) r.b[b] = (u8)min(255, (s[b] * 16 + n[b] / 2) / n[b]);
  if (!n[3]) r.b[3] = (r.b[1] + r.b[2] + 1) >> 1;
  return r;
}
static void setupTB(const Frame& f, TB& t, int pl, const Leaf& L, bool neighbours = true) { // neighbours = false: same block as in the previous call
  t.pl = pl; t.lw = log2i(L.w); t.lh = log2i(L.h); t.kw = min(32, L.w); t.kh = min(32, L.h);
  t.tx = pl ? 0 : L.tx; t.mc = pl ? (L.cmode == CM_DM ? modeClass(L.mode) : 0) : modeClass(L.mode); t.mode = pl ? L.cmode : L.mode;
  if (neighbours) { t.nb = nbEnergy(f, pl, L.x, L.y, L.w, L.h); nbBands(f, pl, L, t.bq); }
  ctxBases(t);
}
static void setMaps(Frame& f, const Leaf& L, int qi) {
  int e[3]; Frame::Band bb[3]; for (int p = 0; p < 3; p++) e[p] = energy(L.lev[p], L.w, L.h), bb[p] = bands(L.lev[p], log2i(L.w), log2i(L.h));
  for (int y = L.y >> 2; y < (L.y + L.h) >> 2; y++) for (int x = L.x >> 2; x < (L.x + L.w) >> 2; x++) {
    int i = y * f.w4 + x; f.dec[i] = 1; f.mode[i] = L.mode; f.lw[i] = log2i(L.w); f.lh[i] = log2i(L.h); for (int p = 0; p < 3; p++) f.en[p][i] = e[p], f.bd[p][i] = bb[p]; f.qi[i] = qi; f.tool[i] = L.tool;
  }
}
// dequantise + inverse transform + add
static void reconstruct(const vector<i16>& lev, int pl, int lw, int lh, int tx, i64 stepq, const i16* pred, i16* rec, int stride) {
  int w = 1 << lw, h = 1 << lh;
  if (lev.empty()) { for (int y = 0; y < h; y++) memcpy(rec + y * stride, pred + y * w, w * 2); return; }
  int kw = min(32, w), kh = min(32, h), nzw = 0, nzh = 0; i16 c[1024];
  memset(c, 0, kw * kh * 2); const int sh = 18 - coefShift(lw, lh); const i64 rnd = 1LL << (sh - 1);
  const auto& sc = scanT[lw][lh]; const i32* qm = qmT[pl > 0][lw][lh].data(); int lk = log2i(kw);
  for (size_t i = 0; i < lev.size(); i++) if (lev[i]) { int p = sc[i]; c[p] = (i16)max<i64>(-32768, min<i64>(32767, (lev[i] * (qm[p] * stepq) + rnd) >> sh)); nzw = max(nzw, (p & (kw - 1)) + 1); nzh = max(nzh, (p >> lk) + 1); }
  i16 o[4096]; inv(c, lw, lh, tx, nzw, nzh, o);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int v = pred[y * w + x] + o[y * w + x]; rec[y * stride + x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
}
template <int M> static int codeDq(Coder<M>& c, int prev, int v) {
  int d = v - prev;
  if (!c.bin(C_DQ, d != 0)) return prev;
  int s = c.bin(C_DQ + 1, d < 0), i = 1; while (i < 40 && c.bin(C_DQ + 2 + min(i, 20), abs(d) > i)) i++;
  return max(-100, min(100, prev + (s ? -i : i)));
}
enum { P_NONE, P_SPLIT, P_H, P_V };
static Ctx3 partCtx(const Frame& f, int x, int y, int S) {
  int l = log2i(S), a = 0, b = 0;
  if (y > 0) a = f.lw[((y - 1) >> 2) * f.w4 + (x >> 2)] < l; if (x > 0) b = f.lh[(y >> 2) * f.w4 + ((x - 1) >> 2)] < l;
  int o = 0; if (y > 0) o = f.lw[((y - 1) >> 2) * f.w4 + (x >> 2)] < l - 1; if (x > 0) o &= f.lh[(y >> 2) * f.w4 + ((x - 1) >> 2)] < l - 1;
  int e = nbEnergy(f, 0, x, y, S, S), u = y > 0 ? f.lw[((y - 1) >> 2) * f.w4 + (x >> 2)] : 6, v = x > 0 ? f.lh[(y >> 2) * f.w4 + ((x - 1) >> 2)] : 6;
  int u2 = y > 0 ? f.lw[((y - 1) >> 2) * f.w4 + ((x + S - 1) >> 2)] : 6, v2 = x > 0 ? f.lh[((y + S - 1) >> 2) * f.w4 + ((x - 1) >> 2)] : 6;
  return {C_PART + ((l - 2) * 5 + (o ? 4 : a * 2 + b)) * 3, C_PART1 + ((l - 2) * 36 + e * 4 + (u2 < l) * 2 + (v2 < l)) * 3, C_PART2 + ((l - 2) * 25 + (u - 2) * 5 + v - 2) * 3, W_PART};
}
template <int M> static int codePart(Coder<M>& c, const Ctx3& k, int p) {
  auto B = [&](int o, int v) { return c.bin3(k.c0 + o, k.c1 + o, k.c2 + o, k.w + o, v); };
  if (B(0, p == P_SPLIT)) return P_SPLIT;
  if (!B(1, p != P_NONE)) return P_NONE;
  return B(2, p == P_V) ? P_V : P_H;
}
#include "screen.h"
// leaf syntax. For DEC also reconstructs (chroma parsing needs luma magnitudes only).
template <int M> static void codeLeaf(Coder<M>& c, Frame& f, Leaf& L, int q, int dq) {
  int szc = szClass(L.w, L.h);
  if (f.screen) { codeTool(c, f, L); if (L.tool == T_PAL) { codePalette(c, f, L); if constexpr (M == DEC) paintPalette(f, L); updScr(f.ss, L); setMaps(f, L, dq); return; } }
  if (L.tool == T_IBC) { codeBV(c, f, L); updScr(f.ss, L); }
  else { int mp[6]; mpmList(f, L.x, L.y, L.w, L.h, mp); L.mode = codeMode(c, mp, L.mode, szc, (log2i(L.w) - 2) * 5 + log2i(L.h) - 2); }
  static thread_local TB t[3];
  for (int pl = 0; pl < 3; pl++) {
    if (pl == 1 && L.tool != T_IBC) { L.cmode = codeCMode(c, L.cmode, szc, L, f); if (L.cmode == CM_CFL) codeAlpha(c, L.alpha); }
    int cbf = bin3(c, cbfCtx(f, pl, L), !L.lev[pl].empty());
    if (cbf) {
      if (pl == 0 && txAllowed(L.w, L.h)) L.tx = codeTx(c, f, L, L.tx);
      setupTB(f, t[pl], pl, L); t[pl].yA = t[0].a; t[pl].cbA = t[1].a; t[pl].yS = t[0].sg; t[pl].cS = t[1].sg;
      codeCoefs(c, t[pl], L.lev[pl]);
    } else if (pl < 2) memset(t[pl].a, 0, sizeof t[pl].a), memset(t[pl].sg, 0, sizeof t[pl].sg);
  }
  if constexpr (M == DEC) {
    int lw = log2i(L.w), lh = log2i(L.h); i64 s = stepQ12(q, 2 * dq); i16 pred[4096]; Refs R;
    for (int pl = 0; pl < 3; pl++) {
      i16* rec = &f.pl[pl][L.y * f.W + L.x];
      if (L.tool != T_IBC) getRefs(f, pl, L.x, L.y, L.w, L.h, R);
      if (L.tool == T_IBC) copyPred(f, pl, L, pred);
      else if (pl && L.cmode == CM_CFL) cflPred(&f.pl[0][L.y * f.W + L.x], f.W, L.w, L.h, dcVal(R, L.w, L.h), L.alpha[pl - 1], pred);
      else predict(R, L.w, L.h, pl ? cmodeToMode(L.cmode, L.mode) : L.mode, pred);
      reconstruct(L.lev[pl], pl, lw, lh, pl ? 0 : L.tx, planeStepQ(s, pl), pred, rec, f.W);
    }
  }
  setMaps(f, L, dq);
}
#include "filters.h"
#include "grain.h"

enum { SUB_NONE, SUB_STRIP, SUB_SQ };
template <int M> static int codeSub(Coder<M>& c, int S, int i, int s0, int s) { // s0: choice of the first half
  int b = C_SUB + ((log2i(S) - 3) * 2 + i) * 6 + (i ? s0 * 2 : 0);
  bool strip = S > 8, sq = !(i && s0 == SUB_SQ);       // no 8x2 strips; four squares are the ordinary split
  if (!strip && !sq) return SUB_NONE;
  if (!c.bin(b, s != SUB_NONE)) return SUB_NONE;
  if (!strip) return SUB_SQ;
  if (!sq) return SUB_STRIP;
  return c.bin(b + 1, s == SUB_SQ) ? SUB_SQ : SUB_STRIP;
}
static void subLeaves(vector<Leaf>& v, int x, int y, int S, int part, int i, int s) { // append the leaves of half i: whole or two strips
  bool H = part == P_H; int k = s ? 2 : 1, w = H ? S : S / 2 / k, h = H ? S / 2 / k : S;
  for (int j = 0; j < k; j++) { Leaf L; L.w = w; L.h = h; L.x = x + (H ? 0 : i * S / 2 + j * w); L.y = y + (H ? i * S / 2 + j * h : 0); v.push_back(std::move(L)); }
}
static int quadOf(int part, int i, int j) { return part == P_H ? i * 2 + j : i + j * 2; } // square j of half i
struct Node { int x = 0, y = 0, S = 0, part = P_NONE, sub[2] = {0, 0}, dq = 0; vector<Leaf> leaf; std::unique_ptr<Node> ch[4];
  void addChild(int i) { ch[i].reset(new Node); ch[i]->x = x + (i & 1) * S / 2; ch[i]->y = y + (i >> 1) * S / 2; ch[i]->S = S / 2; }
};
template <int M> static void codeNode(Coder<M>& c, Frame& f, Node& n, int q, int& pdq, int curDq) {
  if (n.x >= f.W || n.y >= f.H) return;
  bool inside = n.x + n.S <= f.W && n.y + n.S <= f.H;
  if (!inside) n.part = P_SPLIT; else if (n.S > 4) n.part = codePart(c, partCtx(f, n.x, n.y, n.S), n.part);
  if ((n.S > QG && n.part != P_SPLIT) || n.S == QG) { n.dq = codeDq(c, pdq, n.dq); pdq = curDq = n.dq; }
  if (n.part == P_SPLIT) {
    for (int i = 0; i < 4; i++) {
      if constexpr (M == DEC) { n.ch[i].reset(new Node); n.ch[i]->x = n.x + (i & 1) * n.S / 2; n.ch[i]->y = n.y + (i >> 1) * n.S / 2; n.ch[i]->S = n.S / 2; }
      if (n.ch[i]) codeNode(c, f, *n.ch[i], q, pdq, curDq);
    }
    return;
  }
  if (n.part == P_NONE) { if constexpr (M == DEC) { n.leaf.resize(1); Leaf& L = n.leaf[0]; L.x = n.x; L.y = n.y; L.w = L.h = n.S; } codeLeaf(c, f, n.leaf[0], q, curDq); return; }
  for (int i = 0, k = 0; i < 2; i++) {
    if (!NO_SUB) n.sub[i] = codeSub(c, n.S, i, n.sub[0], n.sub[i]);
    if (n.sub[i] == SUB_SQ) { for (int j = 0; j < 2; j++) { int o = quadOf(n.part, i, j); if constexpr (M == DEC) n.addChild(o); codeNode(c, f, *n.ch[o], q, pdq, curDq); } continue; }
    if constexpr (M == DEC) subLeaves(n.leaf, n.x, n.y, n.S, n.part, i, n.sub[i]);
    for (int e = k + (n.sub[i] ? 2 : 1); k < e; k++) codeLeaf(c, f, n.leaf[k], q, curDq);
  }
}


// ------------------------------------------------------------ file level
static vector<u8> toRGB(const Frame& f) { // integer arithmetic
  vector<u8> o((size_t)f.w * f.h * 3);
  // round((65536 Y + a cb + b cr) * 255 / (1023 * 65536)) in 32 bits: 255 a = hi * 65536 + lo, and x / 1023 = (x + 1 + (x >> 10)) >> 10
  auto hi = [](int k) { return (k * 255) >> 16; }; auto lo = [](int k) { return (k * 255) & 65535; };
  auto px = [](int v) { v = v < 0 ? 0 : v > 262143 ? 262143 : v; v = (v + 1 + (v >> 10)) >> 10; return (u8)(v > 255 ? 255 : v); };
  const int rnd = 1023 * 32768, rh = hi(91881), rl = lo(91881), gh = hi(-22554), gl = lo(-22554), kh = hi(-46802), kl = lo(-46802), bh = hi(116130), bl = lo(116130);
  for (int y = 0; y < f.h; y++) {
    const i16 *p0 = &f.pl[0][y * f.W], *p1 = &f.pl[1][y * f.W], *p2 = &f.pl[2][y * f.W]; u8* q = &o[(size_t)y * f.w * 3];
    for (int x = 0; x < f.w; x++) {
      int Y = p0[x] * 255, cb = p1[x] - 512, cr = p2[x] - 512;
      q[x * 3] = px(Y + cr * rh + ((cr * rl + rnd) >> 16)); q[x * 3 + 1] = px(Y + cb * gh + cr * kh + ((cb * gl + cr * kl + rnd) >> 16)); q[x * 3 + 2] = px(Y + cb * bh + ((cb * bl + rnd) >> 16));
    }
  }
  return o;
}
// File header. Byte 0..2: signature. Byte 3: version (upper 3 bits, now 0) and feature flags. Then width and height
// (varint), quality (0..127), and, if FL_EXT is set, a varint length and that many bytes of optional chunks.
// Each chunk is: id, varint length, payload. A decoder skips chunks it does not know, unless bit 7 of the id is set.
static const u8 signature[3] = {0xF5, 'K', 'y'}; enum { VERSION = 0, FL_SCREEN = 1, FL_GRAIN = 2, FL_EXT = 4, FL_KNOWN = 7 };
struct Header { int w = 0, h = 0, q = 0; bool screen = false, grain = false; size_t data = 0; }; // data: offset of the coded picture
static const char* getHeader(const vector<u8>& d, Header& h) { // returns an error text or 0
  size_t p = 4, n = d.size(); bool ok = true;
  auto var = [&]() { u32 v = 0; for (int s = 0; s < 28; s += 7) { if (p >= n) break; int b = d[p++]; v |= (u32)(b & 127) << s; if (!(b & 128)) return v; } ok = false; return v; };
  if (n < 7 || memcmp(d.data(), signature, 3)) return "not a Krymp file";
  int fl = d[3] & 31; if (d[3] >> 5 != VERSION || fl & ~FL_KNOWN) return "file needs a newer decoder";
  u32 w = var(), hh = var(); if (!ok || !w || !hh || w > 65535 || hh > 65535 || (u64)w * hh > 400000000u || p >= n || d[p] > 127) return "bad header";
  h.w = w; h.h = hh; h.q = d[p++]; h.screen = fl & FL_SCREEN; h.grain = fl & FL_GRAIN;
  if (fl & FL_EXT) {
    u32 len = var(); if (!ok || len > n - p) return "bad header"; size_t end = p + len;
    while (p < end) { int id = d[p++]; u32 l = var(); if (!ok || p > end || l > end - p) return "bad header"; if (id & 128) return "file needs a newer decoder"; p += l; }
  }
  h.data = p; return 0;
}

