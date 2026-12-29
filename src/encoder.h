// Krymp encoder. Floating point is used for decisions only: whatever it decides, the file decodes to the same pixels.
#pragma once
#include <cmath>
#include <string>
#include "krymp.h"
// ------------------------------------------------------------ parameters
// Tunables. In TUNE builds each can be overridden with an env var KRYMP_<name>.
static double param(const char* name, double def) {
#ifdef TUNE
  std::string s = std::string("KRYMP_") + name;
  const char* e = getenv(s.c_str());
  if (e) return atof(e);
#endif
  (void)name; return def;
}
#define PARAM(n, d) static const double n = param(#n, d)
PARAM(LAMBDA, 0.09);
PARAM(LAMBDA_C, 0.09);
PARAM(AQ, 0.3); PARAM(AQ_C, 150); PARAM(AQ_MIN, 0.2);        // activity masking strength
PARAM(AQ_MAX, 10);
PARAM(SATD_K, 0.9);
// perceptual rate-distortion decisions
PARAM(PW, 0.3); PARAM(PW_MAX, 2.5);    // fine activity masking: distortion weight per leaf from 8x8 activity
PARAM(RD_FW, 0.3);                     // distortion weight (frequency weight)^RD_FW: gives back some fine detail in RDOQ
PARAM(PSY_M, 0.1);                     // partition penalty for lost or added AC energy per 8x8
PARAM(EFFORT, 3);
// Encoder effort: how much of the search is skipped. Level 4 is exhaustive. All levels write the same format.
struct Effort {
  int topK; double candR, candA; int txModes; // modes kept after SATD: at most topK, cost <= best * candR + candA; how many of them try DST
  bool tight; double reject;              // stop DST trials at the best cost; drop a leaf after the DCT pass if above bound * reject
  int step, refine, dMin, chroma;         // coarse angle step, refinement centres, last refinement distance, chroma modes tried
  double act64, act32;                    // no 64 / 32 leaf if mean activity / step^2 is above this
  double rectSplit; int rectAbort;        // no 2:1 leaves if split < whole * rectSplit (0: try them before the split), or if the split was given up before child rectAbort
  double split8, split16;                 // no split if the whole block costs less than this many bits
  bool strips; double mix, slack;         // halves of a 2:1 split: try 4:1 strips; try squares if the split costs more than this part of the best other choice (0: never); finish the split if below best * slack, as input for that
  float fracUp, minLast, minBits;         // RDOQ: try level-1 only if rounded up by at least -fracUp; smallest last coefficient; presumed
                                          // least bits per unit of level (up to 4) in the give-up test, 0 = strict bound
};
static const Effort efforts[5] = {
  {3, 1.02, 0.5, 1, true, 1.1, 8, 1, 2, 1, 0.1, 0.5, 1, 4, 300, 300, false, 0, 1, -0.2f, 0.62f, 1.6f},
  {3, 1.06, 1.5, 1, true, 1.1, 8, 1, 1, 2, 0.1, 2, 0.96, 3, 250, 0, false, 0, 1, -0.2f, 0.62f, 1.5f},
  {3, 1.1, 2, 2, true, 1.1, 8, 2, 1, 2, 0.1, 2, 0.94, 3, 200, 0, false, 0, 1, -0.2f, 0.62f, 1.35f},
  {3, 1.1, 2, 12, true, 1.1, 8, 2, 1, 2, 0.1, 2, 0, 3, 100, 0, true, 0.9, 1, -0.2f, 0.62f, 1.2f},
  {6, 1.25, 4, 12, false, 1e9, 4, 3, 1, 2, 1e9, 1e9, 0, 0, 0, 0, true, 1e-9, 1.08, 1, 0.55f, 0},
};
static const Effort effortFlat = {3, 1.25, 4, 12, true, 1e9, 4, 3, 1, 2, 1e9, 1e9, 0, 0, 0, 0, true, 1e-9, 1.08, -0.2f, 0.55f, 1}; // text and graphics
static double GRAIN = param("GRAIN", 0);                       // grain (option -g): share of the lost texture amplitude to restore, 0 = off
PARAM(GR_HYS, 1.2); PARAM(GR_SHB, 0.2); PARAM(GR_PCT, 0.3); PARAM(GR_MIN, 1.5); // grain: strength and shape hysteresis, percentile of 4x4 cells, minimum deviation in 8-bit levels
static Effort effortAt(int l) { // TUNE builds can override the fields of the chosen level
  Effort e = efforts[l];
#ifdef TUNE
#define F(n) e.n = (decltype(e.n))param("E_" #n, e.n);
  F(topK) F(candR) F(candA) F(txModes) F(tight) F(reject) F(step) F(refine) F(dMin) F(chroma) F(act64) F(act32) F(rectSplit) F(rectAbort) F(split8) F(split16) F(strips) F(mix) F(slack) F(fracUp) F(minLast) F(minBits)
#undef F
#endif
  return e;
}
// ablation switches (encoder choices, always decodable)
PARAM(NO_ANG, 0); PARAM(NO_PRED, 0); PARAM(NO_ADST, 0); PARAM(NO_CFL, 0); PARAM(NO_RECT, 0);
PARAM(MAXBS, 64); PARAM(MINBS, 4); PARAM(NO_DB, 0);

// screen content tools (palette, block copy). Off for photos: detected per image, signalled in the header.
PARAM(SCREEN, 2);      // 0 never, 1 always, 2 detect
PARAM(SCR_PAL, 1); PARAM(SCR_IBC, 1);
PARAM(SCR_FRAC, 0.02); // share of 8x8 blocks that must look drawn
PARAM(SCR_TOL, 1.0);   // palette clustering tolerance in steps
PARAM(SCR_W, 1.0);     // distortion weight of palette/copy blocks
PARAM(SCR_AQ, 0.5);     // scale of the activity-based step change in screen pictures
PARAM(SCR_IRDO, 1);    // rate-distortion choice of palette indices

// ------------------------------------------------------------ forward transform
static float DCT[7][64 * 64], DST[7][64 * 64], DCTt[7][64 * 64], DSTt[7][64 * 64];
static void initTransforms() {
  for (int l = 2; l <= 6; l++) {
    int N = 1 << l;
    for (int k = 0; k < N; k++) for (int n = 0; n < N; n++) {
      DCT[l][k * N + n] = (float)(sqrt((k ? 2.0 : 1.0) / N) * cos(M_PI * (2 * n + 1) * k / (2.0 * N)));
      DST[l][k * N + n] = (float)(sqrt(4.0 / (2 * N + 1)) * sin(M_PI * (2 * k + 1) * (n + 1) / (2 * N + 1)));
    }
    for (int k = 0; k < N; k++) for (int n = 0; n < N; n++) { DCTt[l][n * N + k] = DCT[l][k * N + n]; DSTt[l][n * N + k] = DST[l][k * N + n]; }
  }
}
// Row combination kernel: out[0..K) = sum over n < cnt of coef(n) * rows[n][0..K), summed in order of n, so results do
// not depend on the vector width. GCC/Clang vector extensions; lowered to SSE2/NEON or scalar code where needed.
template <int L> struct VecF { typedef float T __attribute__((vector_size(L * 4), aligned(4), may_alias)); };
template <int K, class F> static inline void combine(int cnt, const float* rows, int stride, F coef, float* out) {
  enum { L = K < 8 ? 4 : 8, B = K < 32 ? K : 32 };       // at most 4 accumulators at a time
  typedef typename VecF<L>::T V;
  for (int k = 0; k < K; k += B) {
    V o[B / L]; for (auto& v : o) v = V{};
    for (int n = 0; n < cnt; n++) { V c = coef(n) - V{}; const V* t = (const V*)(rows + n * stride + k); for (int u = 0; u < B / L; u++) o[u] += c * t[u]; }
    for (int u = 0; u < B / L; u++) ((V*)(out + k))[u] = o[u];
  }
}
// Forward transform in two passes so that the encoder can reuse the vertical one. tmp: kh rows of W.
template <int W> static void fwdV(const i16* r, int lh, int kh, const float* Th, float* tmp) {
  int H = 1 << lh; float rf[64 * 64]; for (int i = 0; i < H * W; i++) rf[i] = r[i];
  for (int v = 0; v < kh; v++) combine<W>(H, rf, W, [&](int m) { return Th[v * H + m]; }, tmp + v * W);
}
template <int W> static void fwdH(const float* tmp, int kh, const float* TwT, float* out) {
  enum { K = W < 32 ? W : 32 };
  for (int v = 0; v < kh; v++) combine<K>(W, TwT, W, [&](int n) { return tmp[v * W + n]; }, out + v * K);
}
// tx bit0: horizontal DST, bit1: vertical DST
struct FwdCache { float v[2][32 * 64]; bool have[2] = {false, false}; };  // vertical passes of one residual
static void fwd(const i16* r, int lw, int lh, int tx, float* out, FwdCache& C) {
  int kh = min(32, 1 << lh), d = tx >> 1; float* tmp = C.v[d];
  const float* Th = (d ? DST : DCT)[lh]; const float* Tw = (tx & 1 ? DSTt : DCTt)[lw];
  bool need = !C.have[d]; C.have[d] = true;
#define FW(W) { if (need) fwdV<W>(r, lh, kh, Th, tmp); fwdH<W>(tmp, kh, Tw, out); } break;
  switch (lw) { case 2: FW(4) case 3: FW(8) case 4: FW(16) case 5: FW(32) default: FW(64) }
#undef FW
}
static double baseStep(int q, int dq) { return stepQ12(q, 2 * dq) / 4096.0; }
static float planeStep(double s, int pl) { return (float)(planeStepQ((i64)(s * 4096 + 0.5), pl) / 4096.0); } // encoder decisions only

// ------------------------------------------------------------ encoder search
static vector<float> dwT[2][7][7], dwS[2][7][7]; // distortion weights in raster and scan order
static void initWeights() { // from the quantiser weights without their block size factor
  for (int c = 0; c < 2; c++) for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) {
    const auto& t = qmT[c][lw][lh]; const auto& sc = scanT[lw][lh]; size_t n = t.size(); dwT[c][lw][lh].resize(n); dwS[c][lw][lh].resize(n);
    for (size_t i = 0; i < n; i++) dwT[c][lw][lh][i] = (float)pow((double)t[i] / t[0], +RD_FW);
    for (size_t i = 0; i < n; i++) dwS[c][lw][lh][i] = dwT[c][lw][lh][sc[i]];
  }
}
struct Encoder {
  Frame &f; const Frame& org; Model m; Coder<EST> est; int q; double step; int curDq = 0; vector<i16> aqm[3]; vector<float> pw, actm[2]; // pw: ideal distortion weight per 8x8. actm: mean log activity per 32 and 64 block
 
  Effort ef; int effort;
  Encoder(Frame& ff, const Frame& o, int qq, int eff) : f(ff), org(o), est(&m), q(qq), effort(eff) {}

  // The model is frozen while one 64x64 area is searched, so derived values are tabulated per area.
  enum { NREM = 64 };
  vector<i16> stC; i32 wC[9][9][9][8]; struct RemC { u32 tag; float bits; } remC[16384]; float eobxC[2][11][4];
  float modeC[64];                          // bits of the 6-bit mode index
  float sq0[4096], sq1[4096];               // cost of a 0 / 1 bin by mixer output index
  void freeze() {
    stC.resize(NCTX); for (int i = 0; i < NCTX; i++) stC[i] = stretchT[Coder<EST>::pr(m.c[i]) >> 4];
    for (int a = 0; a < 9; a++) for (int b = 0; b < 9; b++) for (int c = 0; c < 9; c++) for (int i = 0; i < NIN; i++) wC[a][b][c][i] = m.w[a * 9 + b][i] + m.w[SETS_A + a * 9 + c][i];
    memset(remC, 0, sizeof remC);
    for (int p = 0; p < 2; p++) for (int k = 0; k <= 10; k++) for (int b = 0; b < 4; b++) { // bits of the end-of-block position below its leading one; b: its top two
      est.bits = max(0, k - 2); if (k > 0) est.bin(C_EOBX + (p * 12 + k) * 3, b >> 1); if (k > 1) est.bin(C_EOBX + (p * 12 + k) * 3 + 1 + (b >> 1), b & 1); eobxC[p][k][b] = est.bits; }
    for (int v = 0; v < 64; v++) { est.bits = 0; for (int r = 1, j = 5; j >= 0; j--) r = r * 2 + est.bin(C_MODE + r, (v >> j) & 1); modeC[v] = est.bits; }
    for (int i = 0; i < 4096; i++) { int p = squashT[i] >> 4; sq0[i] = costT[4096 - p]; sq1[i] = costT[p]; }
  }
  inline int mixIdx(const LevCtx& L, const i32* w, int k) const { // k: 0 significance, 1 above one, 2 above two
    i64 s = 0; for (int i = 0; i < NIN; i++) s += (i64)w[i] * stC[L.ix[i] + k * btStride[i]];
    int i = (((int)(s >> 16) * 2) / 3) + 2048; return i < 0 ? 0 : i > 4095 ? 4095 : i;
  }
  double remBits(const LevCtx& L, int v) {
    if (v >= NREM) { est.bits = 0; codeRem(est, L, v); return est.bits; }
    u32 tag = (((u32)L.r2 << 7 | L.r1) << 4 | L.rq) << 6 | v; tag++; RemC& r = remC[tag * 0x9E3779B1u >> 18];
    if (r.tag != tag) { est.bits = 0; codeRem(est, L, v); r.tag = tag; r.bits = est.bits; }
    return r.bits;
  }
  void eobTab(const TB& t, int last, float* e) { // e[k]: bits of the length prefix, for end-of-block positions 2^k .. 2^(k+1)-1
    EobCtx E = eobCtx(t); int mx = log2i(t.kw * t.kh), top = log2i(last + 1); float s = 0;
    for (int k = 0; k <= top; k++) { if (k == mx) { e[k] = s; break; } float o[2]; est.cost3(E.b0 + k, E.b1 + k, E.b2 + k, E.ws + k, o); e[k] = s + o[0]; s += o[1]; }
  }

  void computeAQ() {
    int bw = f.W / 8, bh = f.H / 8; vector<double> lv(bw * bh); double tot = 0;
    const i16* p = org.pl[0].data();
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
      double mn = 1e18, avg = 0;
      for (int k = 0; k < 4; k++) { double s = 0, ss = 0; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { double v = p[(by * 8 + (k >> 1) * 4 + y) * f.W + bx * 8 + (k & 1) * 4 + x]; s += v; ss += v * v; } double va = ss / 16 - s * s / 256; mn = min(mn, va); avg += va / 4; }
      lv[by * bw + bx] = log2(AQ_MIN * mn + (1 - AQ_MIN) * avg + AQ_C); tot += lv[by * bw + bx];
    }
    tot /= bw * bh;
    pw.resize(bw * bh); for (int i = 0; i < bw * bh; i++) pw[i] = (float)pow(2.0, -PW * (f.screen ? SCR_AQ : 1) * (lv[i] - tot));
    auto calc = [&](int x0, int y0, int n) {
      double s = 0; int c = 0; for (int y = y0; y < min(bh, y0 + n); y++) for (int x = x0; x < min(bw, x0 + n); x++) { s += lv[y * bw + x]; c++; }
      double d = AQ * 8 * 0.5 * (s / max(c, 1) - tot); return (i16)lrint((f.screen ? SCR_AQ : 1) * max(-AQ_MAX, min(AQ_MAX, d)));
    };
    for (int l = 0; l < 2; l++) { int n = 4 << l; for (int y = 0; y < bh; y += n) for (int x = 0; x < bw; x += n) { double s = 0; int c = 0; for (int j = y; j < min(bh, y + n); j++) for (int i = x; i < min(bw, x + n); i++) s += lv[j * bw + i], c++; actm[l].push_back((float)(s / c)); } }
    for (int l = 0; l < 3; l++) { int S = 16 << l, W = (f.W + S - 1) / S, H = (f.H + S - 1) / S; aqm[l].resize(W * H); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) aqm[l][y * W + x] = calc(x * S / 8, y * S / 8, S / 8); }
  }
  int aqAt(int x, int y, int S) { return aqm[log2i(S) - 4][(y / S) * ((f.W + S - 1) / S) + x / S]; }
  // Per 64x64 area: the shortcuts are fitted to photographs. Where most pixels equal both neighbours (text, graphics) use a careful setting.
  void pickEffort(int x0, int y0) {
    int n = 0, c = 0; for (int y = y0 + 1; y < min(y0 + 64, f.H); y++) { const i16* p = &org.pl[0][y * f.W]; for (int x = x0 + 1; x < min(x0 + 64, f.W); x++) { n += (p[x] == p[x - 1]) & (p[x] == p[x - f.W]); c++; } }
    ef = effort < 4 && n * 2 > c ? (effort >= 2 ? effortFlat : effortAt(3)) : effortAt(effort);
  }
  // Weight of this leaf's distortion relative to what the area's step size already implies.
  double leafWeight(const Leaf& L) {
    if (PW == 0 || AQ == 0) return 1;
    int bw = f.W / 8, x1 = (L.x + L.w + 7) / 8, y1 = (L.y + L.h + 7) / 8, c = 0; double s = 0;
    for (int y = L.y / 8; y < y1; y++) for (int x = L.x / 8; x < x1; x++) { s += pw[y * bw + x]; c++; }
    return max(1 / PW_MAX, min(+PW_MAX, s / c * exp2(curDq / 4.0 * PW / AQ)));
  }
  // Sum over 8x8 (or smaller) cells of |AC energy of the original - AC energy of the reconstruction|, in steps
  double energyLoss(const Leaf& L) {
    int cw = min(8, L.w), ch = min(8, L.h); double tot = 0;
    for (int y = L.y; y < L.y + L.h; y += ch) for (int x = L.x; x < L.x + L.w; x += cw) {
      double e[2]; for (int k = 0; k < 2; k++) { const i16* p = &(k ? f : org).pl[0][y * f.W + x]; int s = 0, ss = 0; for (int j = 0; j < ch; j++) for (int i = 0; i < cw; i++) { int v = p[j * f.W + i]; s += v; ss += v * v; } e[k] = sqrt(max(0.0, ss - (double)s * s / (cw * ch))); }
      tot += fabs(e[0] - e[1]) * sqrt(cw * ch / 64.0);
    }
    return tot / step;
  }
  void setDq(int d) { curDq = d; step = baseStep(q, d); }

  // RDO quantisation. v: coef/step (signed), energy: its weighted squared sum. Returns J (dist + lambda*bits), fills lev.
  // Gives up (1e30) as soon as a lower bound of J exceeds the limit derived from bound.
  double rdoq(TB& t, const float* v, vector<i16>& lev, double lam, double energy, double bound) {
    const u16* sc = scanT[t.lw][t.lh].data(); const ScanPos* sp = scanP[t.lw][t.lh].data(); int n = t.kw * t.kh; lev.clear();
    float av[1024]; for (int i = 0; i < n; i++) av[i] = fabsf(v[sc[i]]);
    int last = n - 1; const float th = ef.minLast;
    { typedef i32 I __attribute__((vector_size(32))); typedef VecF<8>::T V; // skip runs of 8 small values
      for (; last >= 7; last -= 8) { I m = *(const V*)(av + last - 7) >= th; i64 o[4]; memcpy(o, &m, 32); if (o[0] | o[1] | o[2] | o[3]) break; } }
    while (last >= 0 && av[last] < th) last--;
    if (last < 0) return 1e30;
    i16 L[1024]; const float fr = ef.fracUp; const float* wt = dwS[t.pl > 0][t.lw][t.lh].data();
    // lb: least possible cost of the coefficients not visited yet; eTail: energy from the current one onwards
    const float lamf = (float)lam, lamg = (float)(lam * ef.minBits); float lbf[1024]; const double limit = (bound * 1.05 + 2) * (1 + 1e-4);
    double lb, eHead; {
      typedef VecF<8>::T V; typedef double D __attribute__((vector_size(32))); V sl = {}; D se = {}; for (int i = last + 1; i & 7; i++) lbf[i] = 0;
      float hv[8] = {}; int m = (last + 1) & ~7; if (m <= last) memcpy(hv, av + m, (last + 1 - m) * 4);
      for (int i = 0; i <= last; i += 8) {
        V a = *(const V*)(i < m ? av + i : hv), h = __builtin_convertvector(__builtin_convertvector(a + 0.5f, decltype(a >= a)), V), e = a - h, W = *(const V*)(wt + i), p = W * a * a, q = W * e * e + lamf + lamg * (h < 4 ? h : V{} + 4);
        V l = p < q ? p : q; *(V*)(lbf + i) = l; sl += l; se += __builtin_convertvector(__builtin_shufflevector(p, p, 0, 1, 2, 3), D) + __builtin_convertvector(__builtin_shufflevector(p, p, 4, 5, 6, 7), D);
      }
      lb = eHead = 0; for (int k = 0; k < 8; k++) lb += sl[k], eHead += k < 4 ? se[k] : 0;
    }
    double eTail = max(0.0, energy - eHead), run = 1e30; int be = -1; // run: best cost from here on if the block has not ended before; be: its last coefficient
    if (lb + eTail > limit) return 1e30;
    for (int y = 0; y < t.kh + 2; y++) memset(t.a + y * 34, 0, (t.kw + 2) * 2);
    float eb[12]; eobTab(t, last, eb); const auto* ex = eobxC[t.pl > 0]; const int a0 = t.set / 9, b0i = t.set % 9;
    for (int i = last; i >= 0; i--) {
      LevCtx c; levCtx(t, sp[i], c); const i32* w = wC[a0][b0i][c.set2 - t.set2];
      int ps = mixIdx(c, w, 0); float a = av[i]; int hi = (int)(a + 0.5f);
      const float W = wt[i]; double a2 = W * a * a, J0 = a2 + lam * sq0[ps];
      if (hi == 0) { L[i] = 0; run += J0; }
      else {
        const i32* wa = wC[a0 + 1][b0i][c.set2 - t.set2]; int p1 = mixIdx(c, wa, 1), p2 = -1, bl = 0; double best = 1e30; bool rc = false;
        for (int l = hi, lo = a - hi > fr ? hi : max(1, hi - 1); l >= lo; l--) {
          double b = 1; // sign
          if (l == 1) b += sq0[p1];
          else {
            b += sq1[p1]; if (p2 < 0) p2 = mixIdx(c, wC[a0 + 2][b0i][c.set2 - t.set2], 2);
            if (l == 2) b += sq0[p2]; else { b += sq1[p2]; if (!rc) { remCtx(t, sp[i], c); rc = true; } b += remBits(c, l - 3); }
          }
          double J = W * (a - l) * (a - l) + lam * b; if (J < best) { best = J; bl = l; }
        }
        double asLast = best; best += lam * sq1[ps];
        if (J0 <= best) { L[i] = 0; run += J0; }
        else { L[i] = bl; t.a[sp[i].pad] = bl; int k = log2i(i + 1); double e = asLast + eTail + lam * (eb[k] + ex[k][(((i + 1) << 2) >> k) & 3]); run += best; if (e <= run) { run = e; be = i; } }
      }
      eTail += a2; lb -= lbf[i];
      if (lb + min(run, eTail) > limit) return 1e30;
    }
    if (be < 0 || run > bound * 1.05 + 2) return 1e30;
    lev.resize(be + 1); for (int i = 0; i <= be; i++) lev[i] = v[sc[i]] < 0 ? -L[i] : L[i];
    return run;
  }
  // transform-quantise-cost one block; residual in res. Returns J including cbf and tx bits.
  double tryTx(const i16* res, FwdCache& fc, Leaf& L, int pl, TB& t, vector<i16>& lev, double lam, double bound, bool* aborted = 0, bool neighbours = true) {
    int lw = log2i(L.w), lh = log2i(L.h), n; setupTB(f, t, pl, L, neighbours); n = t.kw * t.kh;
    float co[1024]; fwd(res, lw, lh, pl ? 0 : L.tx, co, fc);
    const i32* qm = qmT[pl > 0][lw][lh].data(); const float* dw = dwT[pl > 0][lw][lh].data(); float st = planeStep(step, pl), is = 64 / st; double s2 = 0;
    // energy outside the kept 32x32 region counts as distortion
    double extra = 0; if (L.w > 32 || L.h > 32) { double r2 = 0, c2 = 0; for (int i = 0; i < L.w * L.h; i++) r2 += res[i] * res[i]; for (int i = 0; i < n; i++) c2 += co[i] * co[i]; extra = max(0.0, r2 - c2) / (st * st) / 2; }
    {
      typedef VecF<8>::T V; typedef i32 I __attribute__((vector_size(32), aligned(4), may_alias)); typedef double D __attribute__((vector_size(32))); D sum = {};
      for (int i = 0; i < n; i += 8) { V c = *(V*)(co + i) * (is / __builtin_convertvector(*(const I*)(qm + i), V)), e = c * c * *(const V*)(dw + i); *(V*)(co + i) = c;
        sum += __builtin_convertvector(__builtin_shufflevector(e, e, 0, 1, 2, 3), D) + __builtin_convertvector(__builtin_shufflevector(e, e, 4, 5, 6, 7), D); }
      s2 = sum[0] + sum[1] + sum[2] + sum[3];
    }
    double en = s2; s2 += extra;
    Ctx3 cb = cbfCtx(f, pl, L); float cc[2]; est.cost3(cb.c0, cb.c1, cb.c2, cb.w, cc); double J0 = s2 + lam * cc[0], hb = cc[1];
    if (pl == 0 && txAllowed(L.w, L.h)) { est.bits = 0; codeTx(est, f, L, L.tx); hb += est.bits; }
    double J = rdoq(t, co, lev, lam, en, min(bound, J0)) + extra + lam * hb; if (aborted) *aborted = J >= 1e29 && bound < J0;
    if (J0 <= J) { lev.clear(); J = J0; }
    return J;
  }
  static void residual(const i16* o, int os, const i16* p, int w, int h, i16* res) {
#define RES(n) for (int j = 0; j < h; j++) for (int i = 0; i < n; i++) res[j * n + i] = o[j * os + i] - p[j * n + i];
    if (w == 4) { RES(4) } else if (w == 8) { RES(8) } else if (w == 16) { RES(16) } else RES(w)
#undef RES
  }
  static int satdBlock(const i16* o, int os, const i16* p, int w, int h) {
    int tot = 0;
    if (w >= 8 && h >= 8) {
      for (int y = 0; y < h; y += 8) for (int x = 0; x < w; x += 8) {
        typedef u16 V __attribute__((vector_size(16))); V d[8];   // unsigned: sums may wrap
        for (int j = 0; j < 8; j++) { V a, b; memcpy(&a, o + (y + j) * os + x, 16); memcpy(&b, p + (y + j) * w + x, 16); d[j] = a - b; }
        for (int pass = 0; pass < 2; pass++) {
          for (int s = 1; s < 8; s <<= 1) for (int j = 0; j < 8; j++) if (!(j & s)) { V a = d[j], b = d[j + s]; d[j] = a + b; d[j + s] = a - b; }
          if (!pass) for (int k = 0; k < 3; k++) { V e[8]; for (int j = 0; j < 4; j++) { // three interleave rounds transpose
            e[2 * j] = __builtin_shufflevector(d[j], d[j + 4], 0, 8, 1, 9, 2, 10, 3, 11); e[2 * j + 1] = __builtin_shufflevector(d[j], d[j + 4], 4, 12, 5, 13, 6, 14, 7, 15); }
            memcpy(d, e, sizeof d); }
        }
        int s = 0; const i16* dd = (const i16*)d; for (int i = 0; i < 64; i++) s += abs((int)dd[i]);
        tot += s; }
      return tot / 8;
    }
    for (int y = 0; y < h; y += 4) for (int x = 0; x < w; x += 4) {
      typedef i16 H __attribute__((vector_size(8))); typedef i32 V __attribute__((vector_size(16))); V d[4], sum = {};
      for (int j = 0; j < 4; j++) { H a, b; memcpy(&a, o + (y + j) * os + x, 8); memcpy(&b, p + (y + j) * w + x, 8); d[j] = __builtin_convertvector(a, V) - __builtin_convertvector(b, V); }
      for (int pass = 0; pass < 2; pass++) {
        V a = d[0] + d[1], b = d[0] - d[1], c = d[2] + d[3], e = d[2] - d[3]; d[0] = a + c; d[1] = b + e; d[2] = a - c; d[3] = b - e;
        if (!pass) { V t0 = __builtin_shufflevector(d[0], d[2], 0, 4, 1, 5), t1 = __builtin_shufflevector(d[0], d[2], 2, 6, 3, 7), t2 = __builtin_shufflevector(d[1], d[3], 0, 4, 1, 5), t3 = __builtin_shufflevector(d[1], d[3], 2, 6, 3, 7);
          d[0] = __builtin_shufflevector(t0, t2, 0, 4, 1, 5); d[1] = __builtin_shufflevector(t0, t2, 2, 6, 3, 7); d[2] = __builtin_shufflevector(t1, t3, 0, 4, 1, 5); d[3] = __builtin_shufflevector(t1, t3, 2, 6, 3, 7); }
      }
      for (int j = 0; j < 4; j++) sum += d[j] < 0 ? -d[j] : d[j];
      tot += sum[0] + sum[1] + sum[2] + sum[3];
    }
    return tot / 4;
  }
#include "screen_enc.h"
  double evalLeaf(Leaf& L, double bound, int hint = -1) { return f.screen ? evalScreen(L, bound, hint) : evalIntra(L, bound, hint); }
  double evalIntra(Leaf& L, double bound, int hint) { // hint: luma mode found earlier for this block
    int w = L.w, h = L.h, x = L.x, y = L.y, lw = log2i(w), lh = log2i(h), N = w * h, szc = szClass(w, h);
    const double pwt = leafWeight(L), lam = LAMBDA / pwt, lamc = LAMBDA_C / pwt; bound /= pwt;
    const i16* o = &org.pl[0][y * f.W + x]; Refs R; getRefs(f, 0, x, y, w, h, R);
    int mp[6]; mpmList(f, x, y, w, h, mp);
    static thread_local i16 pbuf[NMODES * 4096]; auto preds = [&](int m) { return pbuf + m * N; }; double sc[NMODES]; float mb[NMODES];
    for (int i = 0; i < NMODES; i++) sc[i] = 1e30;
    double sk = SATD_K / step;
    double mpmD[6], notMpm; for (int i = 0; i < 6; i++) { est.bits = 0; codeMode(est, mp, mp[i], szc, (lw - 2) * 5 + lh - 2); mpmD[i] = est.bits; }
    est.bits = 0; { int k[2]; mpmCtx(mp, (lw - 2) * 5 + lh - 2, k); est.bin3(C_MPM + szc * 8, k[0], k[1], W_MPM, 0); } notMpm = est.bits;
    auto ev = [&](int md) { if (sc[md] < 1e29) return; predict(R, w, h, md, preds(md)); int v = md, idx = -1; for (int i = 0; i < 6; i++) { if (mp[i] == md) idx = i; v -= mp[i] < md; } double b = idx >= 0 ? mpmD[idx] : notMpm + modeC[v]; mb[md] = b; sc[md] = satdBlock(o, f.W, preds(md), w, h) * sk + b; };
    int nk = 0, cand[12];
    if (NO_PRED) { ev(M_DC); cand[nk++] = M_DC; }
    else {
      ev(M_PLANAR); ev(M_DC);
      if (!NO_ANG) {
        if (hint >= 0) for (int i = max(2, hint - 1); i <= min(NMODES - 1, hint + 1) && hint > 1; i++) ev(i);
        else for (int i = 2; i < NMODES; i += ef.step) ev(i);
        for (int i = 0; i < 6; i++) ev(mp[i]);
        if (hint < 0) for (int d = ef.step / 2; d >= ef.dMin; d >>= 1) { // refine around best three
          int b[3] = {0, 0, 0}; double bs[3] = {1e29, 1e29, 1e29};
          for (int i = 2; i < NMODES; i++) { if (sc[i] < bs[0]) { bs[2] = bs[1]; b[2] = b[1]; bs[1] = bs[0]; b[1] = b[0]; bs[0] = sc[i]; b[0] = i; } else if (sc[i] < bs[1]) { bs[2] = bs[1]; b[2] = b[1]; bs[1] = sc[i]; b[1] = i; } else if (sc[i] < bs[2]) { bs[2] = sc[i]; b[2] = i; } }
          for (int k = 0; k < ef.refine; k++) if (b[k]) { if (b[k] - d >= 2) ev(b[k] - d); if (b[k] + d < NMODES) ev(b[k] + d); }
        }
      }
      int K = ef.topK; bool used[NMODES] = {};
      for (int k = 0; k < K; k++) { int b = -1; for (int i = 0; i < NMODES; i++) if (!used[i] && sc[i] < 1e29 && (b < 0 || sc[i] < sc[b])) b = i; if (b < 0) break; if (k && sc[b] > sc[cand[0]] * ef.candR + ef.candA) break; used[b] = true; cand[nk++] = b; }
    }
    static thread_local TB t[3], tt; i16 res[4096]; vector<i16> lev; double bestJ = 1e30; int bm = -1, btx = 0;
    double jm[12]; static thread_local FwdCache fcs[12], fcc;
    for (int pass = 0; pass < 2; pass++) {
     int ord[12]; for (int k = 0; k < nk; k++) ord[k] = k;
     if (pass) { if (bestJ > bound * ef.reject) return 1e30; if (nk > ef.txModes) { std::sort(ord, ord + nk, [&](int a, int b) { return jm[a] < jm[b]; }); nk = ef.txModes; } }
     for (int kk = 0; kk < nk; kk++) {
      int k = ord[kk], md = cand[k];
      if (pass && (!txAllowed(w, h) || NO_ADST || jm[k] > bestJ * 1.04 + 1)) continue;
      residual(o, f.W, preds(md), w, h, res);
      if (!pass) fcs[k].have[0] = fcs[k].have[1] = false;
      L.mode = md; double J1 = 1e30;
      for (int ti = pass; ti < (pass ? 4 : 1); ti++) { int tx = ti && ef.tight ? (ti == 1 ? 3 : ti - 1) : ti; // DST both ways first
        L.tx = tx; bool ab = false; double J = tryTx(res, fcs[k], L, 0, tt, lev, lam, pass && ef.tight ? (bestJ - lam * mb[md] - 2) / 1.05 : bestJ, &ab, !pass && !kk) + lam * mb[md];
        J1 = min(J1, J); if (J < bestJ) { bestJ = J; bm = md; btx = tx; L.lev[0] = lev; if (lev.empty()) btx = 0; }
        if (pass && lev.empty() && !(ef.tight && ab)) break;
      }
      if (!pass) jm[k] = J1;
    }}
    L.mode = bm; L.tx = btx;
    if (L.lev[0].empty() && bestJ >= 1e29) L.lev[0].clear();
    if (bestJ > bound) return 1e30;
    reconstruct(L.lev[0], 0, lw, lh, btx, stepQ12(q, 2 * curDq), preds(bm), &f.pl[0][y * f.W + x], f.W);
    // magnitudes for chroma contexts
    auto mags = [&](TB& T, int pl, bool nbr) { setupTB(f, T, pl, L, nbr); memset(T.a, 0, sizeof T.a); auto& s = scanT[lw][lh]; int lk = log2i(T.kw); for (size_t i = 0; i < L.lev[pl].size(); i++) T.a[(s[i] >> lk) * 34 + (s[i] & (T.kw - 1))] = abs(L.lev[pl][i]); };
    mags(t[0], 0, true);
    // chroma
    Refs RC[2]; for (int c = 0; c < 2; c++) getRefs(f, c + 1, x, y, w, h, RC[c]);
    const i16* oc[2] = {&org.pl[1][y * f.W + x], &org.pl[2][y * f.W + x]}; const i16* ry = &f.pl[0][y * f.W + x];
    static thread_local i16 cp[NCM][2][4096]; double cs[NCM]; float cb[NCM]; i16 al[2]; int ord[NCM], no = 0;
    for (int cm = 0; cm < NCM; cm++) {
      cs[cm] = 1e30;
      if (NO_PRED && cm != CM_DM && !(cm == CM_CFL && !NO_CFL)) continue;
      if (cm > CM_CFL && cmodeToMode(cm, L.mode) == L.mode) continue;
      est.bits = 0; codeCMode(est, cm, szc, L, f);
      if (cm == CM_CFL) {
        if (NO_CFL) continue;
        double my = 0, syy = 0; for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) my += ry[j * f.W + i]; my /= N;
        double sx[2] = {0, 0}; for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) { double d = ry[j * f.W + i] - my; syy += d * d; for (int c = 0; c < 2; c++) sx[c] += d * oc[c][j * f.W + i]; }
        if (syy < N * 0.5) continue;
        for (int c = 0; c < 2; c++) al[c] = (i16)max(-32.0, min(32.0, (double)lrint(16 * sx[c] / syy)));
        if (!al[0] && !al[1]) continue;
        for (int c = 0; c < 2; c++) cflPred(ry, f.W, w, h, dcVal(RC[c], w, h), al[c], cp[cm][c]);
        codeAlpha(est, al);
      } else for (int c = 0; c < 2; c++) predict(RC[c], w, h, cmodeToMode(cm, L.mode), cp[cm][c]);
      cb[cm] = est.bits; cs[cm] = est.bits; for (int c = 0; c < 2; c++) cs[cm] += satdBlock(oc[c], f.W, cp[cm][c], w, h) * SATD_K / planeStep(step, c + 1);
      ord[no++] = cm;
    }
    std::sort(ord, ord + no, [&](int a, int b) { return cs[a] < cs[b]; });
    double bc = 1e30, lim = L.lev[0].empty() ? 1e30 : bound - bestJ; int bcm = 0;   // empty blocks: the caller needs to know that all planes are zero
    vector<i16> bl[2]; bool seen[2] = {false, false};
    for (int k = 0; k < min(no, ef.chroma); k++) {
      int cm = ord[k]; L.cmode = cm; double J = lamc * cb[cm]; L.lev[1].clear(); L.lev[2].clear();
      for (int c = 0; c < 2 && J < bc; c++) {
        residual(oc[c], f.W, cp[cm][c], w, h, res);
        t[c + 1].yA = t[0].a; t[c + 1].cbA = t[1].a;
        fcc.have[0] = false; J += tryTx(res, fcc, L, c + 1, t[c + 1], lev, lamc, max(0.0, min(bc, lim) - J), 0, !seen[c]); seen[c] = true; L.lev[c + 1] = lev;
        if (c == 0) mags(t[1], 1, false);
      }
      if (J < bc) { bc = J; bcm = cm; bl[0] = L.lev[1]; bl[1] = L.lev[2]; }
    }
    if (bc > lim * 1.0000001) return 1e30;
    L.cmode = bcm; L.alpha[0] = bcm == CM_CFL ? al[0] : 0; L.alpha[1] = bcm == CM_CFL ? al[1] : 0;
    for (int c = 0; c < 2; c++) { L.lev[c + 1] = bl[c]; reconstruct(bl[c], c + 1, lw, lh, 0, planeStepQ(stepQ12(q, 2 * curDq), c + 1), cp[bcm][c], &f.pl[c + 1][y * f.W + x], f.W); }
    setMaps(f, L, curDq);
    if (PSY_M > 0) bestJ += PSY_M * energyLoss(L);
    return (bestJ + bc) * pwt;
  }
  struct Snap { ScrState ss; vector<Frame::Band> bd[3]; vector<i16> p[3]; vector<u8> tool, mode, lw, lh, en[3]; vector<i16> qi; } snaps[8], half[8], fst[2][8], sq01[8]; // by log2 of the node size
  template <class T> static void cpy(vector<T>& a, vector<T>& b, int x, int y, int S, int H, int stride, bool save) {
    if (save) b.resize(S * H);
    for (int j = 0; j < H; j++) if (save) memcpy(&b[j * S], &a[(y + j) * stride + x], S * sizeof(T)); else memcpy(&a[(y + j) * stride + x], &b[j * S], S * sizeof(T));
  }
  void snap(Snap& s, int x, int y, int S, int H, bool save) { // save or restore the coded state of an area
    for (int p = 0; p < 3; p++) { cpy(f.pl[p], s.p[p], x, y, S, H, f.W, save); cpy(f.en[p], s.en[p], x / 4, y / 4, S / 4, H / 4, f.w4, save); cpy(f.bd[p], s.bd[p], x / 4, y / 4, S / 4, H / 4, f.w4, save); }
    vector<u8>* m[4][2] = {{&f.mode, &s.mode}, {&f.lw, &s.lw}, {&f.lh, &s.lh}, {&f.tool, &s.tool}}; for (int k = 0; k < (f.screen ? 4 : 3); k++) cpy(*m[k][0], *m[k][1], x / 4, y / 4, S / 4, H / 4, f.w4, save);
    cpy(f.qi, s.qi, x / 4, y / 4, S / 4, H / 4, f.w4, save); if (f.screen) { if (save) s.ss = f.ss; else f.ss = s.ss; }
  }
  void setDec(int x, int y, int S, int H, int v) { for (int j = y / 4; j < min(f.h4, (y + H) / 4); j++) for (int i = x / 4; i < min(f.w4, (x + S) / 4); i++) f.dec[j * f.w4 + i] = v; }
  static bool noRes(const Leaf& L) { return L.tool == T_INTRA && L.lev[0].empty() && L.lev[1].empty() && L.lev[2].empty(); }
  double subBits(int S, int i, int s0, int s) { if (NO_SUB) return 0; est.bits = 0; codeSub(est, S, i, s0, s); return est.bits * LAMBDA; }
  // best of whole / two strips for half i. Leaves the frame in the chosen state (also saved in hs).
  double evalHalf(int x, int y, int S, int p, int i, int s0, double bound, int& sub, vector<Leaf>& leaf, Snap& hs) {
    int hw = p == P_V ? S / 2 : S, hh = p == P_H ? S / 2 : S, hx = x + (p == P_V ? i * hw : 0), hy = y + (p == P_H ? i * hh : 0);
    double hb = 1e30; bool z = false; ScrState e0; if (f.screen) e0 = f.ss;
    for (int s = SUB_NONE; s <= SUB_STRIP; s++) {
      if (s && (NO_SUB || !ef.strips || z || S == 8 || S == 64 || hb >= 1e29)) continue;
      double J = subBits(S, i, s0, s); vector<Leaf> v; subLeaves(v, x, y, S, p, i, s); setDec(hx, hy, hw, hh, 0); if (f.screen) f.ss = e0;
      for (Leaf& L : v) { double b = min(hb, bound) - J; if (b <= 0) { J = 1e30; break; } J += evalLeaf(L, b); if (J >= 1e29) break; }
      if (J < hb) { hb = J; if (!s) z = noRes(v[0]); leaf = std::move(v); sub = s; snap(hs, hx, hy, hw, hh, true); }
    }
    if (hb < 1e29) { snap(hs, hx, hy, hw, hh, false); setDec(hx, hy, hw, hh, 1); }
    return hb;
  }
  // re-encode a node with the partitioning found earlier (its surroundings have changed)
  double evalFixed(const Node& s, Node& n, double bound) {
    n.x = s.x; n.y = s.y; n.S = s.S; n.part = s.part; n.dq = s.dq; if (n.x >= f.W || n.y >= f.H) return 0;
    if (n.S >= QG) setDq(n.dq);
    double J = 0; if (n.S > 4 && n.x + n.S <= f.W && n.y + n.S <= f.H) { est.bits = 0; codePart(est, partCtx(f, n.x, n.y, n.S), n.part); J = est.bits * LAMBDA; }
    auto kid = [&](int i) { n.ch[i].reset(new Node); if (J < bound) J += evalFixed(*s.ch[i], *n.ch[i], bound - J); else J = 1e30; if (n.S >= QG) setDq(n.dq); };
    size_t k = 0; auto leaf = [&](Leaf& L) { if (J < bound) J += evalLeaf(L, bound - J, s.leaf[k].mode); else J = 1e30; k++; };
    if (n.part == P_SPLIT) { for (int i = 0; i < 4 && J < 1e29; i++) kid(i); return J; }
    if (n.part == P_NONE) { n.leaf.resize(1); Leaf& L = n.leaf[0]; L.x = n.x; L.y = n.y; L.w = L.h = n.S; leaf(L); return J; }
    for (int i = 0; i < 2 && J < 1e29; i++) {
      int u = n.sub[i] = s.sub[i]; J += subBits(n.S, i, n.sub[0], u);
      if (u == SUB_SQ) { for (int j = 0; j < 2 && J < 1e29; j++) kid(quadOf(n.part, i, j)); continue; }
      subLeaves(n.leaf, n.x, n.y, n.S, n.part, i, u); while (k < n.leaf.size() && J < 1e29) leaf(n.leaf[k]);
    }
    return J;
  }
  static std::unique_ptr<Node> clone(const Node& s) {
    std::unique_ptr<Node> n(new Node); n->x = s.x; n->y = s.y; n->S = s.S; n->part = s.part; n->sub[0] = s.sub[0]; n->sub[1] = s.sub[1]; n->dq = s.dq; n->leaf = s.leaf;
    for (int i = 0; i < 4; i++) if (s.ch[i]) n->ch[i] = clone(*s.ch[i]);
    return n;
  }
  double search(Node& n, double bound) {
    int x = n.x, y = n.y, S = n.S, l = log2i(S); if (x >= f.W || y >= f.H) return 0;
    bool inside = x + S <= f.W && y + S <= f.H; double best = 1e30; bool zero = false, have = false;
    if (S >= QG) n.dq = aqAt(x, y, S);
    int d0 = n.dq; if (S >= QG) setDq(d0);
    ScrState ss0; if (f.screen) ss0 = f.ss;
    Ctx3 pctx = S > 4 && inside ? partCtx(f, x, y, S) : Ctx3();
    auto pbits = [&](int p) { if (S == 4) return 0.0; est.bits = 0; codePart(est, pctx, p); return est.bits * LAMBDA; };
    auto restart = [&]() { setDec(x, y, S, S, 0); if (f.screen) f.ss = ss0; };
    auto keep = [&](double J, int p) { best = J; n.part = p; snap(snaps[l], x, y, S, S, true); have = true; };
    double Jn = 1e30, Js = 1e30, Jr = 1e30, J01 = 0; int nab = 4; Node t; t.x = x; t.y = y; t.S = S;       // t: the four squares
    struct { double J = 1e30; int sub = 0; vector<Leaf> leaf; } first[2];             // first half of a horizontal / vertical split
    double act = S >= 32 ? exp2(actm[l - 5][(y / S) * ((f.W + S - 1) / S) + x / S]) / (step * step) : 0;
    bool leafOk = inside && S <= MAXBS && S >= MINBS && !(S == 64 && act > ef.act64) && !(S == 32 && act > ef.act32), rectOk = leafOk && S > 4 && !NO_RECT && !(S == 8 && MINBS > 4);
    auto rects = [&]() {
      if (rectOk && !zero) for (int p : {P_H, P_V}) {
        restart(); double J = pbits(p); auto& a = first[p - P_H];
        a.J = evalHalf(x, y, S, p, 0, 0, min(best, bound) - J, a.sub, a.leaf, fst[p - P_H][l]); if (a.J >= 1e29) continue;
        J += a.J; int u = 0; vector<Leaf> v; J += evalHalf(x, y, S, p, 1, a.sub, min(best, bound) - J, u, v, half[l]);
        Jr = min(Jr, J); if (J < best) { n.sub[0] = a.sub; n.sub[1] = u; n.leaf = a.leaf; for (Leaf& L : v) n.leaf.push_back(std::move(L)); keep(J, p); }
      }
    };
    if (leafOk) {
      restart(); double J = pbits(P_NONE); vector<Leaf> lf(1); Leaf& L = lf[0]; L.x = x; L.y = y; L.w = L.h = S;
      if (J < bound) { J += evalLeaf(L, bound - J); Jn = J; if (J < best) { zero = noRes(L); n.leaf = std::move(lf); keep(J, P_NONE); } }
      if (!ef.rectSplit) rects();
    }
    if (S > 4 && !(zero && S <= 32) && !(have && S / 2 < MINBS) && !(have && Jn < (S == 8 ? ef.split8 : S == 16 ? ef.split16 : 0) * LAMBDA)) {
      restart(); double J = inside ? pbits(P_SPLIT) : 0;
      for (int i = 0; i < 4; i++) {
        double b = min(rectOk ? best * ef.slack : best, bound) - J; if (b <= 0) { J = 1e30; break; }
        t.addChild(i); double c = search(*t.ch[i], b); J += c; if (J >= 1e29) { nab = i; break; }
        if (i < 2) J01 += c; if (i == 1 && rectOk && ef.mix) snap(sq01[l], x, y, S, S / 2, true);
      }
      if (S >= QG) setDq(d0);
      Js = J;
      if (J < best) { n.leaf.clear(); if (inside) keep(J, P_SPLIT); else { best = J; n.part = P_SPLIT; for (int i = 0; i < 4; i++) n.ch[i] = std::move(t.ch[i]); setDec(x, y, S, S, 1); return best; } }
    }
    if (ef.rectSplit && !(n.part == P_SPLIT && have && Js < ef.rectSplit * min(Jn, bound)) && nab >= ef.rectAbort) rects();
    // one half as squares (partitioned as in the split above), the other whole or in strips
    if (rectOk && ef.mix && !NO_SUB && Js < 1e29 && Js < 1.1 * best && Js > ef.mix * min(min(Jn, Jr), bound)) for (int p : {P_H, P_V}) for (int i = 0; i < 2; i++) {
      double lim = min(best, bound), J = pbits(p); auto& a = first[p - P_H]; int hw = p == P_V ? S / 2 : S, hh = p == P_H ? S / 2 : S, u = 0; vector<Leaf> v; std::unique_ptr<Node> k[2];
      if (i && a.J >= 1e29) continue;
      restart();
      if (i) { snap(fst[p - P_H][l], x, y, hw, hh, false); setDec(x, y, hw, hh, 1); u = a.sub; v = a.leaf; J += a.J; }
      J += subBits(S, i, u, SUB_SQ);
      if (!i && p == P_H) { J += J01; if (J >= lim) continue; snap(sq01[l], x, y, S, S / 2, false); setDec(x, y, S, S / 2, 1); for (int j = 0; j < 2; j++) k[j] = clone(*t.ch[j]); }
      else for (int j = 0; j < 2 && J < 1e29; j++) { k[j].reset(new Node); if (J < lim) J += evalFixed(*t.ch[quadOf(p, i, j)], *k[j], lim - J); else J = 1e30; }
      if (S >= QG) setDq(d0);
      if (J >= lim) continue;
      if (!i) J += evalHalf(x, y, S, p, 1, SUB_SQ, lim - J, u, v, half[l]);
      if (J < best) { for (int j = 0; j < 2; j++) n.ch[quadOf(p, i, j)] = std::move(k[j]); n.sub[i] = SUB_SQ; n.sub[!i] = u; n.leaf = std::move(v); keep(J, p); }
    }
    if (have) { snap(snaps[l], x, y, S, S, false); setDec(x, y, S, S, 1); if (n.part == P_SPLIT) for (int i = 0; i < 4; i++) n.ch[i] = std::move(t.ch[i]); }
    return best;
  }
};
#include "encfilt.h"
// ------------------------------------------------------------ picture level
static void toYcc(const vector<u8>& rgb, Frame& f) { // BT.601 full range, 10-bit
  for (int y = 0; y < f.H; y++) for (int x = 0; x < f.W; x++) {
    const u8* p = &rgb[((size_t)min(y, f.h - 1) * f.w + min(x, f.w - 1)) * 3]; double r = p[0] * (1023 / 255.0), g = p[1] * (1023 / 255.0), b = p[2] * (1023 / 255.0);
    double Y = 0.299 * r + 0.587 * g + 0.114 * b; double v[3] = {Y, 512 + (b - Y) * 0.564334, 512 + (r - Y) * 0.713267};
    for (int c = 0; c < 3; c++) f.pl[c][y * f.W + x] = (i16)max(0.0, min(1023.0, floor(v[c] + 0.5)));
  }
}
static void putVar(vector<u8>& o, u32 v) { while (v > 127) { o.push_back((v & 127) | 128); v >>= 7; } o.push_back(v); }

static void putHeader(vector<u8>& o, const Header& h) {
  o.assign(signature, signature + 3); o.push_back(VERSION << 5 | (h.screen ? FL_SCREEN : 0) | (h.grain ? FL_GRAIN : 0)); putVar(o, h.w); putVar(o, h.h); o.push_back(h.q);
}
static vector<u8> encode(const vector<u8>& rgb, int w, int h, int q, vector<u8>* recon, const char* dump, int effort) {
  initQM(q); initWeights(); Frame org(w, h), f(w, h); toYcc(rgb, org);
  Encoder E(f, org, q, effort); f.screen = SCREEN == 1 || (SCREEN == 2 && Encoder::looksDrawn(rgb, w, h)); E.computeAQ();
  if (f.screen) { E.m.enableScreen(); E.buildHash(); }
  Coder<ENC> c(&E.m); int pdq = 0;
  for (int y = 0; y < f.H; y += 64) for (int x = 0; x < f.W; x += 64) {
    Node n; n.x = x; n.y = y; n.S = 64; ScrState ss0 = f.ss; E.freeze(); E.pickEffort(x, y); E.search(n, 1e30);
    f.ss = ss0; E.setDec(x, y, 64, 64, 0); codeNode(c, f, n, q, pdq, 0);
  }
  int db = chooseFilters(f, org, q); codeFilters(c, db); deblock(f, q, db);
  Header hd; hd.w = w; hd.h = h; hd.q = q; hd.screen = f.screen;
  if (GRAIN > 0) { GrainParams g; chooseGrain(f, org, g); for (u8 a : g.s) hd.grain |= a > 0; if (hd.grain) { codeGrain(c, g); applyGrain(f, g); } }
  c.flush();
  vector<u8> o; putHeader(o, hd); o.insert(o.end(), c.out.begin(), c.out.end());
  if (recon) *recon = toRGB(f);
  if (dump) { FILE* d = fopen(dump, "wb"); fwrite(E.m.cnt.data(), 4, 2 * (f.screen ? NCTXS : NCTX), d); for (int s = 0; s < MIXSETS + (f.screen ? SCRSETS : 0); s++) fwrite(E.m.w[s], 4, NIN, d); fwrite(E.m.w3, 4, NW3 * 3, d); fclose(d); }
  return o;
}
