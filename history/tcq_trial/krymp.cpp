// Krymp: an experimental lossy still-image codec, written from scratch.
// Encoder and decoder share prediction, transform, entropy model and filters.
// Decoder arithmetic: integers, plus IEEE single floats in the inverse
// transform (build with -ffp-contract=off so results are reproducible).
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
typedef uint8_t u8; typedef uint16_t u16; typedef int16_t i16; typedef int8_t i8; typedef uint32_t u32; typedef int32_t i32; typedef int64_t i64; typedef uint64_t u64;
using std::max; using std::min; using std::vector;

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
// normative (decoder uses them)
PARAM(QG, 32);         // quantiser group size
PARAM(QM_A, 2.5);      // luma quant matrix slope
PARAM(QM_P, 1.5);      // luma quant matrix exponent
PARAM(QM_CA, 3);     // chroma slope
PARAM(QM_CP, 1.2);
PARAM(QM_AQ, 1.5); PARAM(QM_S, 0.07);        // extra precision for large blocks
PARAM(CB_Q, 1.3);      // chroma step relative to luma
PARAM(CR_Q, 1.1);
PARAM(MIX_LR, 6);
PARAM(LIM, 110);       // adaptation limit
PARAM(PRIOR_N, 14);    // confidence given to trained priors
PARAM(DB_T, 0.10); PARAM(DB_B, 0.35);
// encoder only
PARAM(LAMBDA, 0.09);
PARAM(LAMBDA_C, 0.09);
PARAM(AQ, 0.38); PARAM(AQ_L, 0); PARAM(AQ_C, 150); PARAM(AQ_MIN, 0.2);        // activity masking strength
PARAM(AQ_MAX, 10);
PARAM(SATD_K, 0.9);
PARAM(TOPK, 3); PARAM(TCQ_LAM, 1.0);
PARAM(DZ, 0.5); PARAM(FASTJ, 1);
// ablation switches (encoder choices, always decodable)
PARAM(NO_ANG, 0); PARAM(NO_PRED, 0); PARAM(NO_ADST, 0); PARAM(NO_CFL, 0); PARAM(NO_RECT, 0);
PARAM(MAXBS, 64); PARAM(MINBS, 4); PARAM(NO_RDOQ, 0); PARAM(NO_DB, 0); PARAM(NO_CDEF, 1);
PARAM(NO_MIX, 0); PARAM(NO_TCQ, 0); PARAM(NO_PRIOR, 0);   // these two change the format; ablation builds only
PARAM(CDEF_BIAS, 0.0);

// ------------------------------------------------------------ entropy model
struct Ctx { u16 p; u8 n; };
enum { NIN = 6, NBT = 7, SETS_A = 3 * NBT * 9, MIXSETS = 2 * SETS_A }; // NBT: sig (3 trellis classes), >1 (2), >2 (2)
static i16 stretchT[4096]; static u16 squashT[4096]; static float costT[4097]; static u16 rateT[256];
static void initEntropy() {
  for (int i = 0; i < 4096; i++) {
    double p = (i + 0.5) / 4096;
    stretchT[i] = (i16)lrint(256 * log(p / (1 - p)));                 // +-2305
    double x = (i - 2048) / 170.6666;                                  // +-12
    squashT[i] = (u16)min(65535.0 - 24, max(24.0, 65536 / (1 + exp(-x))));
  }
  for (int i = 0; i <= 4096; i++) costT[i] = (float)-log2(max(0.25, (double)i) / 4096);
  for (int i = 0; i < 256; i++) rateT[i] = (u16)(65536 / (i + 1.6));
}
static inline int squash(int x) {  // x in 1/256 nats -> 16-bit prob
  int i = ((x * 2) / 3) + 2048;    // 256/170.67 = 1.5
  return squashT[i < 0 ? 0 : i > 4095 ? 4095 : i];
}

// context layout
enum {
  C_A = 0, N_A = 3 * NBT * 6 * 9,
  C_B = C_A + N_A, N_B = 2 * NBT * 25 * 64,
  C_C = C_B + N_B, N_C = 3 * NBT * 9 * 9 * 4,
  C_D = C_C + N_C, N_D = 2 * NBT * 4 * 4 * 16 * 5,
  C_E = C_D + N_D, N_E = 2 * NBT * 4 * 4 * 3 * 3 * 5,
  C_F = C_E + N_E, N_F = 3 * NBT * 16 * 5 * 3,
  C_REM = C_F + N_F, N_REM = 2 * 16 * 40,
  C_CBF = C_REM + N_REM, N_CBF = 3 * 9 * 3 * 3,
  C_EOB = C_CBF + N_CBF, N_EOB = 3 * 25 * 12 * 2,
  C_EOBX = C_EOB + N_EOB, N_EOBX = 2 * 12 * 3,
  C_PART = C_EOBX + N_EOBX, N_PART = 5 * 5 * 3,
  C_MPM = C_PART + N_PART, N_MPM = 8 * 3,
  C_MODE = C_MPM + N_MPM, N_MODE = 64,
  C_CM = C_MODE + N_MODE, N_CM = 5 * 5,
  C_CFL = C_CM + N_CM, N_CFL = 2 * 24,
  C_TX = C_CFL + N_CFL, N_TX = 5 * 5 * 4 * 3,
  C_DQ = C_TX + N_TX, N_DQ = 3 * 24,
  C_CDEF = C_DQ + N_DQ, N_CDEF = 64,
  NCTX = C_CDEF + N_CDEF
};
#include "priors.h"   // trained initial state: prior_p[], prior_w[] (from tuning images only)

struct Model {
  vector<Ctx> c; i32 w[MIXSETS][NIN]; vector<u32> cnt; // cnt: statistics for training only
  Model() : c(NCTX), cnt(2 * NCTX, 0) {
    bool have = sizeof(prior_p) / sizeof(prior_p[0]) == NCTX && !NO_PRIOR;
    for (int i = 0; i < NCTX; i++) {
      c[i].p = 32768; c[i].n = 0;
      if (have && prior_n[i]) { c[i].p = prior_p[i]; c[i].n = (u8)min((double)prior_n[i], PRIOR_N); }
    }
    for (int s = 0; s < MIXSETS; s++) for (int i = 0; i < NIN; i++)
      w[s][i] = have ? prior_w[s * NIN + i] : (int)(65536 * 0.135);
  }
};

enum { ENC, DEC, EST };
template <int M> struct Coder {
  Model* m; double bits = 0;
  u32 x1 = 0, x2 = 0xffffffff, x = 0;
  vector<u8> out; const u8* in = 0; const u8* end = 0;
  Coder(Model* mm) : m(mm) {}
  int rd() { return in < end ? *in++ : 0; }
  void start(const u8* p, const u8* e) { in = p; end = e; for (int i = 0; i < 4; i++) x = x << 8 | rd(); }
  inline int raw(int bit, u32 p16) {  // p16 = P(1)
    u32 r = x2 - x1, mid = x1 + (u32)(((u64)r * p16) >> 16);
    if (M == DEC) bit = x <= mid;
    if (bit) x2 = mid; else x1 = mid + 1;
    while (((x1 ^ x2) & 0xff000000) == 0) {
      if (M == ENC) out.push_back(x2 >> 24);
      x1 <<= 8; x2 = x2 << 8 | 255;
      if (M == DEC) x = x << 8 | rd();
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
  static inline void upd(Ctx& c, int bit) {
    int t = bit ? 65535 : 0;
    c.p = (u16)min(65535 - 32, max(32, c.p + (int)(((i64)(t - c.p) * rateT[c.n]) >> 16)));
    if (c.n < (int)LIM) c.n++;
  }
  inline int bin(int ctx, int bit) {
    Ctx& c = m->c[ctx];
    if (M == EST) { bits += costT[bit ? c.p >> 4 : 4096 - (c.p >> 4)]; return bit; }
    bit = raw(bit, c.p); upd(c, bit); if (M == ENC) m->cnt[ctx * 2 + bit]++; return bit;
  }
  inline int half(int bit) { if (M == EST) { bits += 1; return bit; } return raw(bit, 32768); }
  // mixed binary decision
  static inline int predict(const Model* m, const int* ix, int set, int set2, int* st) {
    const i32 *w = m->w[set], *w2 = m->w[set2]; i64 s = 0;
    for (int i = 0; i < NIN; i++) { st[i] = stretchT[m->c[ix[i]].p >> 4]; s += (i64)(w[i] + w2[i]) * st[i]; }
    if (NO_MIX) return m->c[ix[0]].p;
    return squash((int)(s >> 16));
  }
  inline int mix(const int* ix, int set, int set2, int bit) {
    int st[NIN]; int p = predict(m, ix, set, set2, st);
    if (M == EST) { bits += costT[bit ? p >> 4 : 4096 - (p >> 4)]; return bit; }
    bit = raw(bit, p);
    int err = (bit ? 65535 : 0) - p;
    i32 *w = m->w[set], *w2 = m->w[set2];
    static const int lr = (int)MIX_LR;
    for (int i = 0; i < NIN; i++) { int g = (int)((st[i] * err * 1LL * lr) >> 19); w[i] += g; w2[i] += g; upd(m->c[ix[i]], bit); if (M == ENC) m->cnt[ix[i] * 2 + bit]++; }
    return bit;
  }
};

// ------------------------------------------------------------ transforms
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
template <int W> static void fwdT(const i16* r, int lh, int kw, int kh, const float* Th, const float* TwT, float* out) {
  int H = 1 << lh;
  float tmp[W];
  for (int v = 0; v < kh; v++) {
    for (int n = 0; n < W; n++) tmp[n] = 0;
    for (int m = 0; m < H; m++) { float c = Th[v * H + m]; const i16* rr = r + m * W; for (int n = 0; n < W; n++) tmp[n] += c * rr[n]; }
    float o[W]; for (int u = 0; u < W; u++) o[u] = 0;
    for (int n = 0; n < W; n++) { float c = tmp[n]; const float* t = TwT + n * W; for (int u = 0; u < W; u++) o[u] += c * t[u]; }
    for (int u = 0; u < kw; u++) out[v * kw + u] = o[u];
  }
}
template <int W> static void invT(const float* c, int lh, int kw, int nzw, int nzh, const float* Th, const float* Tw, float* out) {
  int H = 1 << lh;
  float tmp[32][W];
  for (int v = 0; v < nzh; v++) {
    float* t = tmp[v]; for (int n = 0; n < W; n++) t[n] = 0;
    for (int u = 0; u < nzw; u++) { float a = c[v * kw + u]; if (a == 0) continue; const float* b = Tw + u * W; for (int n = 0; n < W; n++) t[n] += a * b[n]; }
  }
  for (int m = 0; m < H; m++) {
    float* o = out + m * W; for (int n = 0; n < W; n++) o[n] = 0;
    for (int v = 0; v < nzh; v++) { float a = Th[v * H + m]; const float* t = tmp[v]; for (int n = 0; n < W; n++) o[n] += a * t[n]; }
  }
}
// tx bit0: horizontal DST, bit1: vertical DST
static void fwd(const i16* r, int lw, int lh, int tx, float* out) {
  int kw = min(32, 1 << lw), kh = min(32, 1 << lh);
  const float* Th = (tx & 2 ? DST : DCT)[lh]; const float* Tw = (tx & 1 ? DSTt : DCTt)[lw];
  switch (lw) { case 2: fwdT<4>(r, lh, kw, kh, Th, Tw, out); break; case 3: fwdT<8>(r, lh, kw, kh, Th, Tw, out); break;
    case 4: fwdT<16>(r, lh, kw, kh, Th, Tw, out); break; case 5: fwdT<32>(r, lh, kw, kh, Th, Tw, out); break; default: fwdT<64>(r, lh, kw, kh, Th, Tw, out); }
}
static void inv(const float* c, int lw, int lh, int tx, int nzw, int nzh, float* out) {
  int kw = min(32, 1 << lw);
  const float* Th = (tx & 2 ? DST : DCT)[lh]; const float* Tw = (tx & 1 ? DST : DCT)[lw];
  switch (lw) { case 2: invT<4>(c, lh, kw, nzw, nzh, Th, Tw, out); break; case 3: invT<8>(c, lh, kw, nzw, nzh, Th, Tw, out); break;
    case 4: invT<16>(c, lh, kw, nzw, nzh, Th, Tw, out); break; case 5: invT<32>(c, lh, kw, nzw, nzh, Th, Tw, out); break; default: invT<64>(c, lh, kw, nzw, nzh, Th, Tw, out); }
}

// ------------------------------------------------------------ scans, quant matrices
static vector<u16> scanT[7][7];           // coefficient index (y*kw+x), low to high frequency
static vector<float> qmT[2][7][7];        // relative step per coefficient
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
}

static void initQM(int q) { // luma slope grows with the step: coarse files drop fine detail first
  double ya = max(0.3, QM_A + QM_AQ * (q - 45) / 30.0);
  for (int lw = 2; lw <= 6; lw++) for (int lh = 2; lh <= 6; lh++) {
    int kw = min(32, 1 << lw), kh = min(32, 1 << lh);
    for (int c = 0; c < 2; c++) {
      auto& t = qmT[c][lw][lh]; t.resize(kw * kh);
      for (int y = 0; y < kh; y++) for (int x = 0; x < kw; x++) {
        double fx = (double)x / (1 << lw), fy = (double)y / (1 << lh), f = sqrt(fx * fx + fy * fy);
        double s = pow(2.0, -QM_S * (lw + lh - 8) / 2.0) * (1 + (c ? QM_CA : ya) * pow(f, c ? QM_CP : QM_P));
        t[y * kw + x] = (float)(lrint(s * 64) / 64.0);
      }
    }
  }
}

// ------------------------------------------------------------ frame state
struct Frame {
  int w, h, W, H, w4, h4;                 // real size, padded size (multiple of 8), 4x4 units
  vector<i16> pl[3];
  vector<u8> dec, mode, lw, lh, en[3]; vector<i16> qi; // per 4x4
  vector<u8> edgeV, edgeH;
  Frame(int ww, int hh) : w(ww), h(hh) {
    W = (w + 7) & ~7; H = (h + 7) & ~7; w4 = W / 4; h4 = H / 4;
    for (auto& p : pl) p.assign(W * H, 512);
    dec.assign(w4 * h4, 0); mode = lw = lh = edgeV = edgeH = dec; for (auto& e : en) e = dec; qi.assign(w4 * h4, 0);
  }
};
static double baseStep(int q, int dq) { return 2.0 * pow(2.0, q / 12.0 + dq / 8.0); }  // 10-bit sample units

// ------------------------------------------------------------ intra prediction
enum { M_PLANAR = 0, M_DC = 1, M_H = 18, M_V = 50, NMODES = 67 };
static const int angT[33] = {32,29,26,23,20,18,16,14,12,10,8,6,4,3,2,1,0,-1,-2,-3,-4,-6,-8,-10,-12,-14,-16,-18,-20,-23,-26,-29,-32};
static i16 cubicT[32][4];
static void initPred() {
  for (int f = 0; f < 32; f++) { // Catmull-Rom, sum 128
    double t = f / 32.0;
    int a = (int)lrint(128 * (-t + 2 * t * t - t * t * t) / 2), b = (int)lrint(128 * (2 - 5 * t * t + 3 * t * t * t) / 2), d = (int)lrint(128 * (-t * t + t * t * t) / 2);
    cubicT[f][0] = a; cubicT[f][1] = b; cubicT[f][3] = d; cubicT[f][2] = 128 - a - b - d;
  }
}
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
    for (int y = 0; y < h; y++) { int wt = 32 >> min(31, (y << 1) >> sc);
      for (int x = 0; x < w; x++) { int wl = 32 >> min(31, (x << 1) >> sc); if (!wl && !wt) break; i16& o = out[y * w + x]; o = (l[y] * wl + a[x] * wt + (64 - wl - wt) * o + 32) >> 6; } }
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
  i16 tmp[64];
  for (int y = 0; y < mh; y++) {
    int pos = (y + 1) * ang, ip = pos >> 5, fr = pos & 31;
    const i16* s = r + ip; // s[x+1] base
    if (!gauss && fr == 0) for (int x = 0; x < mw; x++) tmp[x] = s[x + 1];
    else {
      int c0, c1, c2, c3;
      if (gauss) { c0 = 32 - fr; c1 = 64 - fr; c2 = 32 + fr; c3 = fr; } else { c0 = cubicT[fr][0]; c1 = cubicT[fr][1]; c2 = cubicT[fr][2]; c3 = cubicT[fr][3]; }
      for (int x = 0; x < mw; x++) { int v = (c0 * s[x] + c1 * s[x + 1] + c2 * s[x + 2] + c3 * s[x + 3] + 64) >> 7; tmp[x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
    }
    if (vert) memcpy(out + y * w, tmp, w * 2); else for (int x = 0; x < mw; x++) out[x * w + y] = tmp[x];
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
};
struct TB { // coefficient block context
  int pl, lw, lh, kw, kh, tx, mc, nb;      // nb: neighbour energy
  u8 a[34 * 34];                           // |level|, capped at 255, with padding
  const u8* yA; const u8* cbA;           // co-located magnitudes (chroma)
};
static const u8 mqT[32] = {0,1,2,3,4,5,5,6,6,6,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8};
static const u8 zoneT[64] = {0,1,2,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5};
static const u8 bT[32] = {0,1,2,3,4,4,5,5,5,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7};
struct LevCtx { int ix[NIN]; int set, set2, mq, rq, pc, st, bt; };
static const int btStride[NIN] = {6 * 9, 25 * 64, 9 * 9 * 4, 4 * 4 * 16 * 5, 4 * 4 * 3 * 3 * 5, 16 * 5 * 3};
static const u8 fT[48] = {0,1,2,3,4,5,6,7,8,8,9,9,10,10,10,11,11,11,11,12,12,12,12,12,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,15};
static inline void levCtx(const TB& t, const u8* arr, int x, int y, int state, LevCtx& L) {
  const u8* p = arr + y * 34 + x;
  int r = p[1], b = p[34], d = p[35], r2 = p[2], b2 = p[68];
  int m = min(31, r + b + d + r2 + b2), mq = mqT[m], pc = t.pl > 0, z = zoneT[x + y];
  { int g = 2 * (r + b) + d + r2 + b2 + p[36] + p[69]; L.rq = g < 4 ? g / 2 : g < 10 ? 2 + (g - 4) / 3 : g < 16 ? 4 : g < 24 ? 5 : g < 32 ? 6 : g < 44 ? 7 : g < 60 ? 8 : g < 84 ? 9 : g < 120 ? 10 : g < 170 ? 11 : g < 250 ? 12 : g < 400 ? 13 : g < 700 ? 14 : 15; }
  L.mq = mq; L.pc = pc;
  L.ix[0] = C_A + (t.pl * NBT) * 54 + z * 9 + mq;
  L.ix[1] = C_B + (pc * NBT) * 1600 + ((t.lw - 2) * 5 + t.lh - 2) * 64 + bT[y] * 8 + bT[x];
  int c2;
  if (!pc) c2 = t.nb; else { int o = y * 34 + x; int ym = min(2, (int)t.yA[o]); int cm = t.pl == 2 ? min(2, (int)t.cbA[o]) : min(2, (t.yA[o + 1] + t.yA[o + 34] + 1) >> 1); c2 = ym * 3 + cm; }
  L.ix[2] = C_C + (t.pl * NBT) * 324 + (mq * 9 + c2) * 4 + min(z, 3);
  L.ix[3] = C_D + (pc * NBT) * 1280 + ((t.tx * 4 + t.mc) * 16 + min(3, bT[y] >> 1) * 4 + min(3, bT[x] >> 1)) * 5 + min(mq, 4);
  L.ix[4] = C_E + (pc * NBT) * 720 + (((min(r, 3) * 4 + min(b, 3)) * 3 + min(d, 2)) * 3 + min(r2 + b2, 2)) * 5 + max(t.lw, t.lh) - 2;
  int fs = 2 * (r + b) + d + r2 + b2 + p[36] + p[69];
  L.ix[5] = C_F + (t.pl * NBT) * 240 + (fT[min(47, fs)] * 5 + max(t.lw, t.lh) - 2) * 3 + min(2, (t.nb + 1) >> 1);
  L.set = (t.pl * NBT) * 9 + min(8, t.lw + t.lh - 4); L.set2 = SETS_A + (t.pl * NBT) * 9 + mq;
  L.st = state; int sc = state < 2 ? 0 : state - 1; if (sc) { for (int i = 0; i < NIN; i++) L.ix[i] += btStride[i] * sc; L.set += 9 * sc; L.set2 += 9 * sc; }
}
// sig -> gt1 -> gt2
static inline void bump(LevCtx& L, bool first) { int d = first ? 3 + (L.st >> 1) - (L.st < 2 ? 0 : L.st - 1) : 2; for (int i = 0; i < NIN; i++) L.ix[i] += btStride[i] * d; L.set += 9 * d; L.set2 += 9 * d; }
// Trellis-coded quantisation: states 0,1 use even multiples of step/2, states 2,3 odd multiples (and zero).
static inline int nextState(int s, int k) { static const u8 T[4][2] = {{0, 2}, {2, 0}, {1, 3}, {3, 1}}; return NO_TCQ ? 0 : T[s][k & 1]; }
template <int M> static int codeRem(Coder<M>& c, int pc, int mq, int v) { // exp-golomb with adaptive prefix
  int base = C_REM + (pc * 16 + mq) * 40, k = 0;
  if (M != DEC) k = log2i(v + 1);
  int i = 0;
  while (c.bin(base + min(i, 15), M == DEC ? 0 : i < k)) i++;
  if (M == DEC) k = min(i, 20);
  int r = 1;
  for (int j = k - 1; j >= 0; j--) {
    int b = M == DEC ? 0 : ((v + 1) >> j) & 1;
    b = j == k - 1 ? c.bin(base + 16 + min(k, 7), b) : j == k - 2 ? c.bin(base + 24 + min(k, 7) * 2 + (r & 1), b) : c.half(b);
    r = r * 2 + b;
  }
  return r - 1;
}
template <int M> static int codeEob(Coder<M>& c, const TB& t, int eob) { // 1..1024
  int base = C_EOB + (t.pl * 25 + (t.lw - 2) * 5 + t.lh - 2) * 24 + (t.pl ? 0 : (t.nb > 2) * 12);
  int mx = log2i(t.kw * t.kh), k = M == DEC ? 0 : log2i(eob), i = 0; // eob==kw*kh gives k==mx
  while (i < mx && c.bin(base + i, M == DEC ? 0 : i < k)) i++;
  if (M == DEC) k = i;
  if (k == mx) return 1 << mx;
  int r = 1;
  for (int j = k - 1; j >= 0; j--) {
    int b = M == DEC ? 0 : (eob >> j) & 1, d = k - 1 - j;
    b = d < 2 ? c.bin(C_EOBX + ((t.pl > 0) * 12 + k) * 3 + (d ? 1 + (r & 1) : 0), b) : c.half(b);
    r = r * 2 + b;
  }
  return r;
}
// lev: scan order. In DEC fills lev and t.a ; in others t.a is filled too.
template <int M> static void codeCoefs(Coder<M>& c, TB& t, vector<i16>& lev) {
  const auto& sc = scanT[t.lw][t.lh];
  int eob = codeEob(c, t, (int)lev.size());
  if (M == DEC) lev.assign(eob, 0);
  for (int y = 0; y < t.kh + 2; y++) memset(t.a + y * 34, 0, t.kw + 2);
  int lk = log2i(t.kw), st = 0;
  for (int i = eob - 1; i >= 0; i--) {
    int pos = sc[i], x = pos & (t.kw - 1), y = pos >> lk, v = M == DEC ? 0 : abs(lev[i]);
    LevCtx L; levCtx(t, t.a, x, y, st, L);
    int s = 1;
    if (i != eob - 1) s = c.mix(L.ix, L.set, L.set2, v > 0);
    if (!s) { st = nextState(st, 0); continue; }
    bump(L, true); int a = 1;
    if (c.mix(L.ix, L.set, L.set2, v > 1)) { a = 2; bump(L, false); if (c.mix(L.ix, L.set, L.set2, v > 2)) a = 3 + codeRem(c, L.pc, L.rq, v - 3); }
    int sg = c.half(M == DEC ? 0 : lev[i] < 0);
    if (M == DEC) lev[i] = sg ? -a : a;
    t.a[y * 34 + x] = (u8)min(a, 255); st = nextState(st, a);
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
template <int M> static int codeMode(Coder<M>& c, const int* mp, int mode, int szc) {
  int idx = -1; if (M != DEC) for (int i = 0; i < 6; i++) if (mp[i] == mode) idx = i;
  if (c.bin(C_MPM + szc * 8, idx >= 0)) {
    int i = 0; while (i < 5 && c.bin(C_MPM + szc * 8 + 1 + i, M == DEC ? 0 : idx > i)) i++;
    return mp[i];
  }
  int s[6]; memcpy(s, mp, 24); std::sort(s, s + 6);
  int v = 0; if (M != DEC) { v = mode; for (int i = 5; i >= 0; i--) if (mode > s[i]) v--; }
  int r = 1; for (int j = 5; j >= 0; j--) r = r * 2 + c.bin(C_MODE + r, (v >> j) & 1);
  v = r - 64; for (int i = 0; i < 6; i++) if (v >= s[i]) v++;
  return min(v, NMODES - 1);
}
enum { CM_DM, CM_CFL, CM_PLANAR, CM_DC, CM_V, CM_H, NCM };
static int cmodeToMode(int cm, int lm) { switch (cm) { case CM_DM: return lm; case CM_PLANAR: return M_PLANAR; case CM_DC: return M_DC; case CM_V: return M_V; default: return M_H; } }
template <int M> static int codeCMode(Coder<M>& c, int cm, int szc) {
  int b = C_CM + szc * 5;
  if (c.bin(b, cm == CM_CFL)) return CM_CFL;
  if (c.bin(b + 1, cm == CM_DM)) return CM_DM;
  if (c.bin(b + 2, cm >= CM_V)) return CM_V + c.bin(b + 3, cm == CM_H);
  return CM_PLANAR + c.bin(b + 4, cm == CM_DC);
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
static int nbEnergy(const Frame& f, int pl, int x, int y, int w, int h) {
  int e = 0, xm = x + w / 2, ym = y + h / 2;
  if (x > 0) e += f.en[pl][(ym >> 2) * f.w4 + ((x - 1) >> 2)];
  if (y > 0) e += f.en[pl][((y - 1) >> 2) * f.w4 + (xm >> 2)];
  return e; // 0..8
}
static int nbCbf(const Frame& f, int pl, int x, int y, int w, int h) {
  int e = 0, xm = x + w / 2, ym = y + h / 2;
  if (x > 0) e += f.en[pl][(ym >> 2) * f.w4 + ((x - 1) >> 2)] > 0;
  if (y > 0) e += f.en[pl][((y - 1) >> 2) * f.w4 + (xm >> 2)] > 0;
  return e;
}
static int cbfCtx(const Frame& f, int pl, const Leaf& L) {
  int s = min(8, log2i(L.w) + log2i(L.h) - 4), o = pl == 0 ? 0 : pl == 1 ? !L.lev[0].empty() : !L.lev[1].empty() ? 2 : !L.lev[0].empty();
  return C_CBF + ((pl * 9 + s) * 3 + nbCbf(f, pl, L.x, L.y, L.w, L.h)) * 3 + o;
}
static int szClass(int w, int h) { int s = log2i(w) + log2i(h); return s <= 5 ? 0 : s <= 8 ? 1 : 2; }
static bool txAllowed(int w, int h) { return max(w, h) <= 32; }
template <int M> static int codeTx(Coder<M>& c, const Leaf& L, int tx) {
  int b = C_TX + (((log2i(L.w) - 2) * 5 + log2i(L.h) - 2) * 4 + modeClass(L.mode)) * 3;
  int h = c.bin(b, tx & 1), v = c.bin(b + 1 + h, tx >> 1);
  return h | v << 1;
}
static void setupTB(const Frame& f, TB& t, int pl, const Leaf& L) {
  t.pl = pl; t.lw = log2i(L.w); t.lh = log2i(L.h); t.kw = min(32, L.w); t.kh = min(32, L.h);
  t.tx = pl ? 0 : L.tx; t.mc = pl ? (L.cmode == CM_DM ? modeClass(L.mode) : 0) : modeClass(L.mode); t.nb = nbEnergy(f, pl, L.x, L.y, L.w, L.h);
}
static void setMaps(Frame& f, const Leaf& L, int qi) {
  int e[3]; for (int p = 0; p < 3; p++) e[p] = energy(L.lev[p], L.w, L.h);
  for (int y = L.y >> 2; y < (L.y + L.h) >> 2; y++) for (int x = L.x >> 2; x < (L.x + L.w) >> 2; x++) {
    int i = y * f.w4 + x; f.dec[i] = 1; f.mode[i] = L.mode; f.lw[i] = log2i(L.w); f.lh[i] = log2i(L.h); for (int p = 0; p < 3; p++) f.en[p][i] = e[p]; f.qi[i] = qi;
  }
}
// dequantise + inverse transform + add
static void reconstruct(const vector<i16>& lev, int pl, int lw, int lh, int tx, float step, const i16* pred, i16* rec, int stride) {
  int w = 1 << lw, h = 1 << lh;
  if (lev.empty()) { for (int y = 0; y < h; y++) memcpy(rec + y * stride, pred + y * w, w * 2); return; }
  int kw = min(32, w), kh = min(32, h), nzw = 0, nzh = 0; float c[1024];
  memset(c, 0, kw * kh * 4);
  const auto& sc = scanT[lw][lh]; const float* qm = qmT[pl > 0][lw][lh].data(); int lk = log2i(kw);
  int st = 0;
  for (int i = (int)lev.size() - 1; i >= 0; i--) { int k = lev[i], q = st >> 1; st = nextState(st, k); if (!k) continue; int p = sc[i]; c[p] = (k + (q ? (k < 0 ? 0.5f : -0.5f) : 0.0f)) * (qm[p] * step); nzw = max(nzw, (p & (kw - 1)) + 1); nzh = max(nzh, (p >> lk) + 1); }
  float o[4096]; inv(c, lw, lh, tx, nzw, nzh, o);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int v = pred[y * w + x] + (int)floorf(o[y * w + x] + 0.5f); rec[y * stride + x] = v < 0 ? 0 : v > 1023 ? 1023 : v; }
}
static float planeStep(double s, int pl) { return (float)(s * (pl == 0 ? 1 : pl == 1 ? CB_Q : CR_Q)); }

template <int M> static int codeDq(Coder<M>& c, int prev, int v) {
  int d = v - prev;
  if (!c.bin(C_DQ, d != 0)) return prev;
  int s = c.bin(C_DQ + 1, d < 0), i = 1; while (i < 40 && c.bin(C_DQ + 2 + min(i, 20), abs(d) > i)) i++;
  return prev + (s ? -i : i);
}
enum { P_NONE, P_SPLIT, P_H, P_V };
static int partCtx(const Frame& f, int x, int y, int S) {
  int l = log2i(S), a = 0, b = 0;
  if (y > 0) a = f.lw[((y - 1) >> 2) * f.w4 + (x >> 2)] < l; if (x > 0) b = f.lh[(y >> 2) * f.w4 + ((x - 1) >> 2)] < l;
  int o = 0; if (y > 0) o = f.lw[((y - 1) >> 2) * f.w4 + (x >> 2)] < l - 1; if (x > 0) o &= f.lh[(y >> 2) * f.w4 + ((x - 1) >> 2)] < l - 1;
  return C_PART + ((l - 2) * 5 + (o ? 4 : a * 2 + b)) * 3;
}
template <int M> static int codePart(Coder<M>& c, int ctx, int p) {
  if (c.bin(ctx, p == P_SPLIT)) return P_SPLIT;
  if (!c.bin(ctx + 1, p != P_NONE)) return P_NONE;
  return c.bin(ctx + 2, p == P_V) ? P_V : P_H;
}
// leaf syntax. For DEC also reconstructs (chroma parsing needs luma magnitudes only).
template <int M> static void codeLeaf(Coder<M>& c, Frame& f, Leaf& L, int q, int dq) {
  int mp[6]; mpmList(f, L.x, L.y, L.w, L.h, mp); int szc = szClass(L.w, L.h);
  L.mode = codeMode(c, mp, L.mode, szc);
  static thread_local TB t[3];
  for (int pl = 0; pl < 3; pl++) {
    if (pl == 1) { L.cmode = codeCMode(c, L.cmode, szc); if (L.cmode == CM_CFL) codeAlpha(c, L.alpha); }
    int cbf = c.bin(cbfCtx(f, pl, L), !L.lev[pl].empty());
    if (cbf) {
      if (pl == 0 && txAllowed(L.w, L.h)) L.tx = codeTx(c, L, L.tx);
      setupTB(f, t[pl], pl, L); t[pl].yA = t[0].a; t[pl].cbA = t[1].a;
      codeCoefs(c, t[pl], L.lev[pl]);
    } else if (pl < 2) memset(t[pl].a, 0, sizeof t[pl].a);
  }
  if (M == DEC) {
    int lw = log2i(L.w), lh = log2i(L.h); double s = baseStep(q, dq); i16 pred[4096]; Refs R;
    for (int pl = 0; pl < 3; pl++) {
      i16* rec = &f.pl[pl][L.y * f.W + L.x];
      getRefs(f, pl, L.x, L.y, L.w, L.h, R);
      if (pl && L.cmode == CM_CFL) cflPred(&f.pl[0][L.y * f.W + L.x], f.W, L.w, L.h, dcVal(R, L.w, L.h), L.alpha[pl - 1], pred);
      else predict(R, L.w, L.h, pl ? cmodeToMode(L.cmode, L.mode) : L.mode, pred);
      reconstruct(L.lev[pl], pl, lw, lh, pl ? 0 : L.tx, planeStep(s, pl), pred, rec, f.W);
    }
  }
  setMaps(f, L, dq);
}
#include "filters.h"

struct Node { int x, y, S, part = P_NONE, dq = 0; bool hasDq = false; vector<Leaf> leaf; std::unique_ptr<Node> ch[4]; };
template <int M> static void codeNode(Coder<M>& c, Frame& f, Node& n, int q, int& pdq, int curDq) {
  if (n.x >= f.W || n.y >= f.H) return;
  bool inside = n.x + n.S <= f.W && n.y + n.S <= f.H;
  if (!inside) n.part = P_SPLIT; else if (n.S > 4) n.part = codePart(c, partCtx(f, n.x, n.y, n.S), n.part);
  if ((n.S > QG && n.part != P_SPLIT) || n.S == QG) { n.dq = codeDq(c, pdq, n.dq); pdq = curDq = n.dq; }
  if (n.part == P_SPLIT) {
    for (int i = 0; i < 4; i++) {
      if (M == DEC) { n.ch[i].reset(new Node); n.ch[i]->x = n.x + (i & 1) * n.S / 2; n.ch[i]->y = n.y + (i >> 1) * n.S / 2; n.ch[i]->S = n.S / 2; }
      if (n.ch[i]) codeNode(c, f, *n.ch[i], q, pdq, curDq);
    }
    return;
  }
  int k = n.part == P_NONE ? 1 : 2;
  if (M == DEC) { n.leaf.resize(k); for (int i = 0; i < k; i++) { Leaf& L = n.leaf[i]; L.w = n.part == P_V ? n.S / 2 : n.S; L.h = n.part == P_H ? n.S / 2 : n.S; L.x = n.x + (n.part == P_V ? i * n.S / 2 : 0); L.y = n.y + (n.part == P_H ? i * n.S / 2 : 0); } }
  for (int i = 0; i < k; i++) { codeLeaf(c, f, n.leaf[i], q, curDq); }
}

// ------------------------------------------------------------ encoder search
struct Encoder {
  Frame &f; const Frame& org; Model m; Coder<EST> est; int q; double step; int curDq = 0; vector<i16> aqm[3];
  Encoder(Frame& ff, const Frame& o, int qq) : f(ff), org(o), est(&m), q(qq) {}

  void computeAQ() {
    int bw = f.W / 8, bh = f.H / 8; vector<double> lv(bw * bh), ml(bw * bh, 0.0); double tot = 0;
    const i16* p = org.pl[0].data();
    for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
      double mn = 1e18, avg = 0;
      for (int k = 0; k < 4; k++) { double s = 0, ss = 0; for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { double v = p[(by * 8 + (k >> 1) * 4 + y) * f.W + bx * 8 + (k & 1) * 4 + x]; s += v; ss += v * v; } double va = ss / 16 - s * s / 256; mn = min(mn, va); avg += va / 4; ml[by * bw + bx] += s / 64; }
      lv[by * bw + bx] = log2(AQ_MIN * mn + (1 - AQ_MIN) * avg + AQ_C); tot += lv[by * bw + bx];
    }
    tot /= bw * bh;
    auto calc = [&](int x0, int y0, int n) {
      double s = 0, sl = 0; int c = 0; for (int y = y0; y < min(bh, y0 + n); y++) for (int x = x0; x < min(bw, x0 + n); x++) { s += lv[y * bw + x]; sl += ml[y * bw + x]; c++; }
      double d = AQ * 8 * 0.5 * (s / max(c, 1) - tot) + AQ_L * (sl / max(c, 1) - 512) / 64; return (i16)lrint(max(-AQ_MAX, min(AQ_MAX, d)));
    };
    for (int l = 0; l < 3; l++) { int S = 16 << l, W = (f.W + S - 1) / S, H = (f.H + S - 1) / S; aqm[l].resize(W * H); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) aqm[l][y * W + x] = calc(x * S / 8, y * S / 8, S / 8); }
  }
  int aqAt(int x, int y, int S) { return aqm[log2i(S) - 4][(y / S) * ((f.W + S - 1) / S) + x / S]; }
  void setDq(int d) { curDq = d; step = baseStep(q, d); }

  // RDO quantisation. v: coef/step (signed). Returns J (dist + lambda*bits), fills lev.
  double rdoq(TB& t, const float* v, vector<i16>& lev, double lam, double sum2, double bound) {
    const auto& sc = scanT[t.lw][t.lh]; int n = t.kw * t.kh, lk = log2i(t.kw); lev.clear();
    int last = -1; float av[1024]; double retJ = -1, retS = 0;
    for (int i = 0; i < n; i++) { av[i] = fabsf(v[sc[i]]); if (av[i] >= (NO_RDOQ ? 1 - DZ + 0.17 : 0.55f)) last = i; }
    if (last < 0) return 1e30;
    static thread_local i16 L[1024]; static thread_local double cw[1024], cl[1024]; // cost incl. sig / cost as last
    for (int y = 0; y < t.kh + 2; y++) memset(t.a + y * 34, 0, t.kw + 2);
    if (NO_RDOQ) {
      lev.resize(last + 1); for (int i = 0; i <= last; i++) { int a = (int)(av[i] + DZ - 0.17); lev[i] = v[sc[i]] < 0 ? -a : a; }
    } else {
      for (int i = last; i >= 0; i--) {
        int pos = sc[i], x = pos & (t.kw - 1), y = pos >> lk; LevCtx c; levCtx(t, t.a, x, y, 0, c);
        int st[NIN]; int ps = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4;
        double b0 = costT[4096 - ps], b1 = costT[ps];
        float a = av[i]; int hi = (int)(a + 0.5f);
        double J0 = a * a + lam * b0;
        if (hi == 0) { L[i] = 0; cw[i] = J0; cl[i] = 1e30; continue; }
        bump(c, true); int p1 = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4, p2 = -1; double best = 1e30; int bl = 0;
        for (int l = hi; l >= max(1, hi - 1); l--) {
          double b = 1; // sign
          if (l == 1) b += costT[4096 - p1];
          else {
            b += costT[p1]; if (p2 < 0) { bump(c, false); p2 = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4; }
            if (l == 2) b += costT[4096 - p2]; else { b += costT[p2]; est.bits = 0; codeRem(est, c.pc, c.rq, l - 3); b += est.bits; }
          }
          double J = (a - l) * (a - l) + lam * b; if (J < best) { best = J; bl = l; }
        }
        cl[i] = best; best += lam * b1;
        if (J0 <= best) { L[i] = 0; cw[i] = J0; } else { L[i] = bl; cw[i] = best; t.a[y * 34 + x] = min(bl, 255); }
        if (L[i] == 0) cl[i] = 1e30;
      }
      // choose end of block
      double pre = 0, bestJ = 1e30; int be = -1; double tail = 0; for (int i = 0; i < n; i++) tail += av[i] * av[i];
      retS = tail;
      for (int i = 0; i <= last; i++) {
        tail -= av[i] * av[i];
        if (L[i]) { est.bits = 0; codeEob(est, t, i + 1); double J = pre + cl[i] + tail + lam * est.bits; if (J < bestJ) { bestJ = J; be = i; } }
        pre += cw[i];
      }
      if (be < 0) return 1e30;
      if (bestJ > bound * 1.05 + 2) { return 1e30; }
      retJ = bestJ;
      lev.resize(be + 1); for (int i = 0; i <= be; i++) lev[i] = v[sc[i]] < 0 ? -L[i] : L[i];
    }
    while (!lev.empty() && !lev.back()) lev.pop_back();
    if (lev.empty()) return 1e30;
    if (FASTJ && retJ >= 0) return retJ + max(0.0, sum2 - retS);
    double D = sum2; for (size_t i = 0; i < lev.size(); i++) { double a = av[i], e = a - abs(lev[i]); D += e * e - a * a; }
    est.bits = 0; codeCoefs(est, t, lev); return D + lam * est.bits;
  }
  // Viterbi search over the 4-state trellis; each survivor keeps its own magnitude map for context modelling.
  double tcq(TB& t, const float* v, vector<i16>& lev, double lam, double sum2) {
    const auto& sc = scanT[t.lw][t.lh]; int n = t.kw * t.kh, lk = log2i(t.kw), last = -1; float av[1024]; lev.clear();
    double e2 = 0; for (int i = 0; i < n; i++) { av[i] = fabsf(v[sc[i]]); e2 += av[i] * av[i]; if (av[i] >= 0.5f) last = i; }
    if (last < 0) return 1e30;
    struct Bk { i16 k; i8 from; }; static thread_local Bk bk[1024][4]; static thread_local u8 arr[2][4][34 * 34];
    double J[4] = {1e30, 1e30, 1e30, 1e30}; int cur = 0; size_t nb = (t.kh + 2) * 34; double tail = sum2; for (int i = 0; i <= last; i++) tail -= av[i] * av[i];
    static u8 zero[34 * 34];
    for (int i = last; i >= 0; i--) {
      int pos = sc[i], x = pos & (t.kw - 1), y = pos >> lk; float a = av[i]; double NJ[4] = {1e30, 1e30, 1e30, 1e30}; Bk nbk[4];
      for (int s = -1; s < 4; s++) { // s = -1: start a new path here (this is the last coefficient)
        if (s < 0 ? a < 0.5f : J[s] >= 1e30) continue;
        int S = max(s, 0), q = S >> 1; double base = s < 0 ? tail : J[s]; const u8* A = s < 0 ? zero : arr[cur][s];
        if (s < 0) { est.bits = 0; codeEob(est, t, i + 1); base += lam * est.bits; }
        LevCtx c; levCtx(t, A, x, y, S, c); int st[NIN];
        if (s >= 0) {
          int ps = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4; double j0 = base + a * a + lam * costT[4096 - ps]; int ns = nextState(S, 0);
          if (j0 < NJ[ns]) { NJ[ns] = j0; nbk[ns] = {0, (i8)s}; }
          base += lam * costT[ps];
        }
        float kk = a + q * 0.5f; int k0 = (int)kk; if (k0 + 1 - q * 0.5f - a > 0.8f && k0 < 1) continue;
        bump(c, true); int p1 = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4, p2 = -1;
        for (int k = max(1, k0); k <= k0 + 1; k++) {
          double b = 1; if (k == 1) b += costT[4096 - p1]; else {
            b += costT[p1]; if (p2 < 0) { bump(c, false); p2 = Coder<EST>::predict(&m, c.ix, c.set, c.set2, st) >> 4; }
            if (k == 2) b += costT[4096 - p2]; else { b += costT[p2]; est.bits = 0; codeRem(est, c.pc, c.rq, k - 3); b += est.bits; } }
          double e = k - q * 0.5 - a, j = base + e * e + lam * b; int ns = nextState(S, k);
          if (j < NJ[ns]) { NJ[ns] = j; nbk[ns] = {(i16)k, (i8)s}; }
        }
      }
      for (int s = 0; s < 4; s++) { J[s] = NJ[s]; if (NJ[s] >= 1e30) continue; bk[i][s] = nbk[s]; u8* d = arr[cur ^ 1][s]; memcpy(d, nbk[s].from < 0 ? zero : arr[cur][nbk[s].from], nb); d[y * 34 + x] = (u8)min<int>(255, nbk[s].k); }
      cur ^= 1; tail += a * a;
    }
    int s = 0; for (int k = 1; k < 4; k++) if (J[k] < J[s]) s = k;
    if (J[s] >= 1e29) return 1e30;
    double best = J[s]; vector<i16> r; for (int i = 0; s >= 0; i++) { Bk b = bk[i][s]; r.push_back(v[sc[i]] < 0 ? -b.k : b.k); s = b.from; }
    lev.swap(r); return best;
  }
  // transform-quantise-cost one block; residual in res. Returns J including cbf and tx bits.
  double tryTx(const i16* res, Leaf& L, int pl, TB& t, vector<i16>& lev, double lam, double bound, bool fin = false) {
    int lw = log2i(L.w), lh = log2i(L.h), n; setupTB(f, t, pl, L); n = t.kw * t.kh;
    float co[1024]; fwd(res, lw, lh, pl ? 0 : L.tx, co);
    const float* qm = qmT[pl > 0][lw][lh].data(); float st = planeStep(step, pl), is = 1 / st; double s2 = 0;
    // energy outside the kept 32x32 region counts as distortion
    double extra = 0; if (L.w > 32 || L.h > 32) { double r2 = 0, c2 = 0; for (int i = 0; i < L.w * L.h; i++) r2 += res[i] * res[i]; for (int i = 0; i < n; i++) c2 += co[i] * co[i]; extra = max(0.0, r2 - c2) * is * is / 2; }
    for (int i = 0; i < n; i++) { co[i] *= is / qm[i]; s2 += co[i] * co[i]; }
    s2 += extra;
    int cb = cbfCtx(f, pl, L); double p1 = m.c[cb].p >> 4, J0 = s2 + lam * costT[4096 - (int)p1], hb = costT[(int)p1];
    if (pl == 0 && txAllowed(L.w, L.h)) { est.bits = 0; codeTx(est, L, L.tx); hb += est.bits; }
    double J = (fin ? tcq(t, co, lev, lam * TCQ_LAM, s2) : rdoq(t, co, lev, lam, s2, min(bound, J0))) + lam * hb;
    if (J0 <= J) { lev.clear(); J = J0; }
    return J;
  }
  static int satdBlock(const i16* o, int os, const i16* p, int w, int h) {
    int tot = 0;
    if (w >= 8 && h >= 8) {
      for (int y = 0; y < h; y += 8) for (int x = 0; x < w; x += 8) {
        i16 d[8][8]; for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) d[j][i] = o[(y + j) * os + x + i] - p[(y + j) * w + x + i];
        for (int pass = 0; pass < 2; pass++) {
          for (int s = 1; s < 8; s <<= 1) for (int j = 0; j < 8; j++) if (!(j & s)) for (int i = 0; i < 8; i++) { i16 a = d[j][i], b = d[j + s][i]; d[j][i] = a + b; d[j + s][i] = a - b; }
          if (!pass) for (int j = 0; j < 8; j++) for (int i = 0; i < j; i++) std::swap(d[i][j], d[j][i]);
        }
        int s = 0; for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) s += abs(d[j][i]);
        tot += s; }
      return tot / 8;
    }
    for (int y = 0; y < h; y += 4) for (int x = 0; x < w; x += 4) {
      int d[4][4]; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) d[j][i] = o[(y + j) * os + x + i] - p[(y + j) * w + x + i];
      for (int pass = 0; pass < 2; pass++) { for (int s = 1; s < 4; s <<= 1) for (int j = 0; j < 4; j++) if (!(j & s)) for (int i = 0; i < 4; i++) { int a = d[j][i], b = d[j + s][i]; d[j][i] = a + b; d[j + s][i] = a - b; }
        if (!pass) for (int j = 0; j < 4; j++) for (int i = 0; i < j; i++) std::swap(d[i][j], d[j][i]); }
      int s = 0; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) s += abs(d[j][i]); tot += s;
    }
    return tot / 4;
  }
  double evalLeaf(Leaf& L, double bound) {
    int w = L.w, h = L.h, x = L.x, y = L.y, lw = log2i(w), lh = log2i(h), N = w * h, szc = szClass(w, h);
    const double lam = LAMBDA, lamc = LAMBDA_C;
    const i16* o = &org.pl[0][y * f.W + x]; Refs R; getRefs(f, 0, x, y, w, h, R);
    int mp[6]; mpmList(f, x, y, w, h, mp);
    static thread_local i16 preds[NMODES][4096]; double sc[NMODES]; float mb[NMODES];
    for (int i = 0; i < NMODES; i++) sc[i] = 1e30;
    double sk = SATD_K / step;
    auto ev = [&](int md) { if (sc[md] < 1e29) return; predict(R, w, h, md, preds[md]); est.bits = 0; codeMode(est, mp, md, szc); mb[md] = est.bits; sc[md] = satdBlock(o, f.W, preds[md], w, h) * sk + est.bits; };
    int nk = 0, cand[12];
    if (NO_PRED) { ev(M_DC); cand[nk++] = M_DC; }
    else {
      ev(M_PLANAR); ev(M_DC);
      if (!NO_ANG) {
        for (int i = 2; i < NMODES; i += 4) ev(i);
        for (int i = 0; i < 6; i++) ev(mp[i]);
        for (int r = 0, d = 2; r < 2; r++, d = 1) { // refine around best three
          int b[3] = {0, 0, 0}; double bs[3] = {1e29, 1e29, 1e29};
          for (int i = 2; i < NMODES; i++) { if (sc[i] < bs[0]) { bs[2] = bs[1]; b[2] = b[1]; bs[1] = bs[0]; b[1] = b[0]; bs[0] = sc[i]; b[0] = i; } else if (sc[i] < bs[1]) { bs[2] = bs[1]; b[2] = b[1]; bs[1] = sc[i]; b[1] = i; } else if (sc[i] < bs[2]) { bs[2] = sc[i]; b[2] = i; } }
          for (int k = 0; k < 3; k++) if (b[k]) { if (b[k] - d >= 2) ev(b[k] - d); if (b[k] + d < NMODES) ev(b[k] + d); }
        }
      }
      int K = (int)TOPK; bool used[NMODES] = {};
      for (int k = 0; k < K; k++) { int b = -1; for (int i = 0; i < NMODES; i++) if (!used[i] && sc[i] < 1e29 && (b < 0 || sc[i] < sc[b])) b = i; if (b < 0) break; if (k && sc[b] > sc[cand[0]] * 1.25 + 4) break; used[b] = true; cand[nk++] = b; }
    }
    static thread_local TB t[3], tt; i16 res[4096]; vector<i16> lev; double bestJ = 1e30; int bm = -1, btx = 0;
    double jm[12];
    for (int pass = 0; pass < 2; pass++) for (int k = 0; k < nk; k++) {
      int md = cand[k];
      if (pass && (!txAllowed(w, h) || NO_ADST || jm[k] > bestJ * 1.04 + 1)) continue;
      const i16* p = preds[md]; for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) res[j * w + i] = o[j * f.W + i] - p[j * w + i];
      L.mode = md; double J1 = 1e30;
      for (int tx = pass; tx < (pass ? 4 : 1); tx++) {
        L.tx = tx; double J = tryTx(res, L, 0, tt, lev, lam, bestJ) + lam * mb[md];
        J1 = min(J1, J); if (J < bestJ) { bestJ = J; bm = md; btx = tx; L.lev[0] = lev; if (lev.empty()) btx = 0; }
        if (pass && lev.empty()) break;
      }
      if (!pass) jm[k] = J1;
    }
    L.mode = bm; L.tx = btx;
    if (L.lev[0].empty() && bestJ >= 1e29) L.lev[0].clear();
    if (!NO_TCQ) {
      const i16* p = preds[bm]; for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) res[j * w + i] = o[j * f.W + i] - p[j * w + i];
      if (!L.lev[0].empty()) { bestJ = tryTx(res, L, 0, tt, lev, lam, 1e30, true) + lam * mb[bm]; L.lev[0] = lev; if (lev.empty()) L.tx = btx = 0; }
    }
    if (bestJ > bound) return 1e30;
    reconstruct(L.lev[0], 0, lw, lh, btx, planeStep(step, 0), preds[bm], &f.pl[0][y * f.W + x], f.W);
    // magnitudes for chroma contexts
    auto mags = [&](TB& T, int pl) { setupTB(f, T, pl, L); memset(T.a, 0, sizeof T.a); auto& s = scanT[lw][lh]; int lk = log2i(T.kw); for (size_t i = 0; i < L.lev[pl].size(); i++) T.a[(s[i] >> lk) * 34 + (s[i] & (T.kw - 1))] = min(255, abs(L.lev[pl][i])); };
    mags(t[0], 0);
    // chroma
    Refs RC[2]; for (int c = 0; c < 2; c++) getRefs(f, c + 1, x, y, w, h, RC[c]);
    const i16* oc[2] = {&org.pl[1][y * f.W + x], &org.pl[2][y * f.W + x]}; const i16* ry = &f.pl[0][y * f.W + x];
    static thread_local i16 cp[NCM][2][4096]; double cs[NCM]; float cb[NCM]; i16 al[2]; int ord[NCM], no = 0;
    for (int cm = 0; cm < NCM; cm++) {
      cs[cm] = 1e30;
      if (NO_PRED && cm != CM_DM && !(cm == CM_CFL && !NO_CFL)) continue;
      if (cm > CM_CFL && cmodeToMode(cm, L.mode) == L.mode) continue;
      est.bits = 0; codeCMode(est, cm, szc);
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
    double bc = 1e30; int bcm = 0; vector<i16> bl[2];
    for (int k = 0; k < min(no, 2); k++) {
      int cm = ord[k]; L.cmode = cm; double J = lamc * cb[cm]; L.lev[1].clear(); L.lev[2].clear();
      for (int c = 0; c < 2 && J < bc; c++) {
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) res[j * w + i] = oc[c][j * f.W + i] - cp[cm][c][j * w + i];
        t[c + 1].yA = t[0].a; t[c + 1].cbA = t[1].a;
        J += tryTx(res, L, c + 1, t[c + 1], lev, lamc, 1e30); L.lev[c + 1] = lev;
        if (c == 0) { mags(t[1], 1); t[1].yA = t[0].a; }
      }
      if (J < bc) { bc = J; bcm = cm; bl[0] = L.lev[1]; bl[1] = L.lev[2]; }
    }
    if (!NO_TCQ && !(bl[0].empty() && bl[1].empty())) {
      L.cmode = bcm; bc = lamc * cb[bcm]; L.lev[1].clear(); L.lev[2].clear();
      for (int c = 0; c < 2; c++) {
        for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) res[j * w + i] = oc[c][j * f.W + i] - cp[bcm][c][j * w + i];
        t[c + 1].yA = t[0].a; t[c + 1].cbA = t[1].a; bc += tryTx(res, L, c + 1, t[c + 1], lev, lamc, 1e30, true); L.lev[c + 1] = lev; bl[c] = lev;
        if (c == 0) { mags(t[1], 1); t[1].yA = t[0].a; }
      }
    }
    L.cmode = bcm; L.alpha[0] = bcm == CM_CFL ? al[0] : 0; L.alpha[1] = bcm == CM_CFL ? al[1] : 0;
    for (int c = 0; c < 2; c++) { L.lev[c + 1] = bl[c]; reconstruct(bl[c], c + 1, lw, lh, 0, planeStep(step, c + 1), cp[bcm][c], &f.pl[c + 1][y * f.W + x], f.W); }
    setMaps(f, L, curDq);
    return bestJ + bc;
  }
  struct Snap { vector<i16> p[3]; vector<u8> mode, lw, lh, en[3]; vector<i16> qi; } snaps[8];
  template <class A, class B> void cpy(A& a, B& b, int x, int y, int S, int stride, bool save) { typedef typename std::remove_reference<decltype(a[0])>::type T; if (save) b.resize(S * S); for (int j = 0; j < S; j++) if (save) memcpy(&b[j * S], &a[(y + j) * stride + x], S * sizeof(T)); else memcpy(&a[(y + j) * stride + x], &b[j * S], S * sizeof(T)); }
  void snap(int x, int y, int S, bool save) {
    Snap& s = snaps[log2i(S)]; for (int p = 0; p < 3; p++) { cpy(f.pl[p], s.p[p], x, y, S, f.W, save); cpy(f.en[p], s.en[p], x / 4, y / 4, S / 4, f.w4, save); }
    cpy(f.mode, s.mode, x / 4, y / 4, S / 4, f.w4, save); cpy(f.lw, s.lw, x / 4, y / 4, S / 4, f.w4, save); cpy(f.lh, s.lh, x / 4, y / 4, S / 4, f.w4, save); cpy(f.qi, s.qi, x / 4, y / 4, S / 4, f.w4, save);
  }
  void setDec(int x, int y, int S, int v) { for (int j = y / 4; j < min(f.h4, (y + S) / 4); j++) for (int i = x / 4; i < min(f.w4, (x + S) / 4); i++) f.dec[j * f.w4 + i] = v; }
  double search(Node& n, double bound) {
    int x = n.x, y = n.y, S = n.S; if (x >= f.W || y >= f.H) return 0;
    bool inside = x + S <= f.W && y + S <= f.H; double best = 1e30; bool zero = false, have = false;
    if (S >= QG) n.dq = aqAt(x, y, S);
    int d0 = n.dq; if (S >= QG) setDq(d0);
    int pctx = S > 4 ? partCtx(f, x, y, S) : 0;
    auto pbits = [&](int p) { if (S == 4) return 0.0; est.bits = 0; codePart(est, pctx, p); return est.bits * LAMBDA; };
    if (inside && S <= MAXBS && S >= MINBS) {
      for (int p : {P_NONE, P_H, P_V}) {
        if (p != P_NONE && (S == 4 || zero || NO_RECT || (S == 8 && MINBS > 4))) continue;
        setDec(x, y, S, 0);
        vector<Leaf> lf(p == P_NONE ? 1 : 2); double J = pbits(p); bool z = true;
        for (size_t i = 0; i < lf.size(); i++) {
          Leaf& L = lf[i]; L.w = p == P_V ? S / 2 : S; L.h = p == P_H ? S / 2 : S; L.x = x + (p == P_V ? i * S / 2 : 0); L.y = y + (p == P_H ? i * S / 2 : 0);
          double b = min(best, bound) - J; if (b <= 0) { J = 1e30; break; }
          J += evalLeaf(L, b); if (J >= 1e29) break; z &= L.lev[0].empty() && L.lev[1].empty() && L.lev[2].empty();
        }
        if (J < best) { best = J; n.part = p; n.leaf = std::move(lf); snap(x, y, S, true); have = true; if (p == P_NONE) zero = z; }
      }
    }
    if (S > 4 && !(zero && S <= 32) && !(have && S / 2 < MINBS)) {
      setDec(x, y, S, 0);
      double J = inside ? pbits(P_SPLIT) : 0; std::unique_ptr<Node> ch[4];
      for (int i = 0; i < 4; i++) {
        double b = min(best, bound) - J; if (b <= 0) { J = 1e30; break; }
        ch[i].reset(new Node); ch[i]->x = x + (i & 1) * S / 2; ch[i]->y = y + (i >> 1) * S / 2; ch[i]->S = S / 2;
        J += search(*ch[i], b); if (J >= 1e29) break;
      }
      if (S >= QG) setDq(d0);
      if (J < best) { best = J; n.part = P_SPLIT; n.leaf.clear(); for (int i = 0; i < 4; i++) n.ch[i] = std::move(ch[i]); have = false; setDec(x, y, S, 1); return best; }
    }
    if (have) { snap(x, y, S, false); setDec(x, y, S, 1); }
    return best;
  }
};

// ------------------------------------------------------------ file level
static vector<u8> readFile(const char* fn) { FILE* fp = fopen(fn, "rb"); if (!fp) { fprintf(stderr, "cannot open %s\n", fn); exit(1); } vector<u8> d; u8 b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, fp)) > 0) d.insert(d.end(), b, b + n); fclose(fp); return d; }
static void writeFile(const char* fn, const vector<u8>& d) { FILE* fp = fopen(fn, "wb"); if (!fp || fwrite(d.data(), 1, d.size(), fp) != d.size()) { fprintf(stderr, "cannot write %s\n", fn); exit(1); } fclose(fp); }
static vector<u8> readPPM(const char* fn, int& w, int& h) {
  auto d = readFile(fn); size_t p = 2; int v[3];
  if (d.size() < 8 || d[0] != 'P' || d[1] != '6') { fprintf(stderr, "need 8-bit binary PPM (P6)\n"); exit(1); }
  for (int i = 0; i < 3; i++) { while (p < d.size() && (isspace(d[p]) || d[p] == '#')) { if (d[p] == '#') while (p < d.size() && d[p] != '\n') p++; else p++; } v[i] = 0; while (p < d.size() && isdigit(d[p])) v[i] = v[i] * 10 + d[p++] - '0'; }
  p++; w = v[0]; h = v[1]; if (v[2] != 255 || w < 1 || h < 1 || w > 65535 || h > 65535 || d.size() < p + (size_t)w * h * 3) { fprintf(stderr, "bad PPM\n"); exit(1); }
  return vector<u8>(d.begin() + p, d.begin() + p + (size_t)w * h * 3);
}
static void writePPM(const char* fn, const vector<u8>& rgb, int w, int h) { char hd[64]; int n = sprintf(hd, "P6\n%d %d\n255\n", w, h); vector<u8> d(hd, hd + n); d.insert(d.end(), rgb.begin(), rgb.end()); writeFile(fn, d); }
static void toYcc(const vector<u8>& rgb, Frame& f) { // BT.601 full range, 10-bit
  for (int y = 0; y < f.H; y++) for (int x = 0; x < f.W; x++) {
    const u8* p = &rgb[((size_t)min(y, f.h - 1) * f.w + min(x, f.w - 1)) * 3]; double r = p[0] * (1023 / 255.0), g = p[1] * (1023 / 255.0), b = p[2] * (1023 / 255.0);
    double Y = 0.299 * r + 0.587 * g + 0.114 * b; double v[3] = {Y, 512 + (b - Y) * 0.564334, 512 + (r - Y) * 0.713267};
    for (int c = 0; c < 3; c++) f.pl[c][y * f.W + x] = (i16)max(0.0, min(1023.0, floor(v[c] + 0.5)));
  }
}
static vector<u8> toRGB(const Frame& f) { // integer arithmetic
  vector<u8> o((size_t)f.w * f.h * 3);
  for (int y = 0; y < f.h; y++) for (int x = 0; x < f.w; x++) {
    i64 Y = f.pl[0][y * f.W + x], cb = f.pl[1][y * f.W + x] - 512, cr = f.pl[2][y * f.W + x] - 512;
    i64 v[3] = {65536 * Y + 91881 * cr, 65536 * Y - 22554 * cb - 46802 * cr, 65536 * Y + 116130 * cb};
    for (int c = 0; c < 3; c++) { i64 t = (v[c] * 255 + 1023 * 32768LL) / (1023 * 65536LL); o[((size_t)y * f.w + x) * 3 + c] = t < 0 ? 0 : t > 255 ? 255 : (u8)t; }
  }
  return o;
}
static void putVar(vector<u8>& o, u32 v) { while (v > 127) { o.push_back(v & 127 | 128); v >>= 7; } o.push_back(v); }

static vector<u8> encode(const vector<u8>& rgb, int w, int h, int q, vector<u8>* recon, const char* dump) {
  initQM(q); Frame org(w, h), f(w, h); toYcc(rgb, org);
  Encoder E(f, org, q); E.computeAQ();
  Coder<ENC> c(&E.m); int pdq = 0;
  for (int y = 0; y < f.H; y += 64) for (int x = 0; x < f.W; x += 64) {
    Node n; n.x = x; n.y = y; n.S = 64; E.search(n, 1e30);
    E.setDec(x, y, 64, 0); codeNode(c, f, n, q, pdq, 0);
  }
  FilterParams fp; chooseFilters(f, org, q, fp);
  codeFilters(c, f, fp);
  applyFilters(f, q, fp);
  c.flush();
  vector<u8> o = {'N', 'I'}; putVar(o, w); putVar(o, h); o.push_back(q); o.insert(o.end(), c.out.begin(), c.out.end());
  if (recon) *recon = toRGB(f);
  if (dump) { FILE* d = fopen(dump, "wb"); fwrite(E.m.cnt.data(), 4, 2 * NCTX, d); fwrite(E.m.w, 4, MIXSETS * NIN, d); fclose(d); }
  return o;
}
static vector<u8> decode(const vector<u8>& d, int& w, int& h) {
  size_t p = 2; auto var = [&]() { u32 v = 0; int s = 0; while (p < d.size() && s < 28) { v |= (d[p] & 127) << s; s += 7; if (!(d[p++] & 128)) break; } return v; };
  if (d.size() < 6 || d[0] != 'N' || d[1] != 'I') { fprintf(stderr, "not a Krymp file\n"); exit(1); }
  w = var(); h = var(); if (w < 1 || h < 1 || w > 65535 || h > 65535 || p >= d.size()) { fprintf(stderr, "bad header\n"); exit(1); }
  int q = d[p++]; initQM(q); Frame f(w, h); Model m; Coder<DEC> c(&m); c.start(d.data() + p, d.data() + d.size()); int pdq = 0;
  for (int y = 0; y < f.H; y += 64) for (int x = 0; x < f.W; x += 64) { Node n; n.x = x; n.y = y; n.S = 64; codeNode(c, f, n, q, pdq, 0); }
  FilterParams fp; fp.init(f); codeFilters(c, f, fp); applyFilters(f, q, fp);
  return toRGB(f);
}
int main(int argc, char** argv) {
  initEntropy(); initTransforms(); initScans(); initPred();
  if (argc >= 4 && !strcmp(argv[1], "enc")) {
    int q = 60; const char *rec = 0, *dump = 0; for (int i = 4; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "-q")) q = max(0, min(127, atoi(argv[i + 1]))); if (!strcmp(argv[i], "-r")) rec = argv[i + 1]; if (!strcmp(argv[i], "-d")) dump = argv[i + 1]; }
    int w, h; auto rgb = readPPM(argv[2], w, h); vector<u8> r; auto o = encode(rgb, w, h, q, rec ? &r : 0, dump); writeFile(argv[3], o); if (rec) writePPM(rec, r, w, h); return 0;
  }
  if (argc == 4 && !strcmp(argv[1], "dec")) { int w, h; auto r = decode(readFile(argv[2]), w, h); writePPM(argv[3], r, w, h); return 0; }
  fprintf(stderr, "usage: krymp enc in.ppm out.krymp [-q 0..127, lower is better] [-r recon.ppm]\n       krymp dec in.krymp out.ppm\n"); return 1;
}
