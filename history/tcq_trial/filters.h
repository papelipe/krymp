// In-loop position does not matter for a still image: filters run once after decoding.
// Stage 1: deblocking on block edges. Stage 2: CDEF-style directional denoiser.
struct FilterParams {
  int db = 2; vector<u8> cd; int bw = 0, bh = 0;      // cd: strength index per 64x64
  void init(const Frame& f) { bw = (f.W + 63) / 64; bh = (f.H + 63) / 64; cd.assign(bw * bh, 0); }
};
enum { NCD = 8 };
static const int cdPri[NCD] = {0, 0, 1, 2, 3, 4, 6, 9}, cdSec[NCD] = {0, 1, 1, 1, 2, 2, 3, 4}; // 8-bit units per 16 of step
template <int M> static void codeFilters(Coder<M>& c, const Frame&, FilterParams& p) {
  int v = 0; for (int i = 2; i >= 0; i--) v = v * 2 + c.bin(C_CDEF, (p.db >> i) & 1); p.db = v;
  int any = 0; if (M != DEC) for (int a : p.cd) any |= a > 0;
  any = c.bin(C_CDEF + 1, any); if (!any) return;
  for (size_t i = 0; i < p.cd.size(); i++) {
    int l = i % p.bw ? p.cd[i - 1] : i >= (size_t)p.bw ? p.cd[i - p.bw] : 0, k = l < 2 ? 0 : l < 5 ? 1 : 2, r = 1;
    for (int j = 2; j >= 0; j--) r = r * 2 + c.bin(C_CDEF + 2 + k * 8 + r, (p.cd[i] >> j) & 1);
    p.cd[i] = r - 8;
  }
}
static inline int clp(int v, int a, int b) { return v < a ? a : v > b ? b : v; }
static void deblock(Frame& f, int q, int db) {
  if (!db) return;
  static const double strg[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  for (int dir = 0; dir < 2; dir++) for (int y4 = 0; y4 < f.h4; y4++) for (int x4 = 0; x4 < f.w4; x4++) {
    int i = y4 * f.w4 + x4, j = dir ? i - f.w4 : i - 1;
    if (dir ? y4 == 0 : x4 == 0) continue;
    int lq = dir ? f.lh[i] : f.lw[i], lp = dir ? f.lh[j] : f.lw[j];
    if ((dir ? y4 * 4 : x4 * 4) & ((1 << lq) - 1)) continue;      // not on this block's edge
    int st = f.W; int s = dir ? st : 1, t = dir ? 1 : st;           // s: across, t: along
    double step = baseStep(q, 0) * pow(2.0, (f.qi[i] + f.qi[j]) / 16.0) * strg[db];
    for (int pl = 0; pl < 3; pl++) {
      if (!f.en[pl][i] && !f.en[pl][j] && f.mode[i] == f.mode[j] && 0) continue;
      double ps = planeStep(step, pl); int tc = (int)(ps * DB_T + 0.5), beta = (int)(ps * DB_B + 0.5);
      if (tc < 1) continue;
      i16* p = &f.pl[pl][y4 * 4 * st + x4 * 4]; int mn = min(lp, lq);
      auto sd = [&](i16* a, int d) { return abs(a[2 * d] - 2 * a[d] + a[0]); };
      int d = sd(p, s) + sd(p + 3 * t, s) + sd(p - s, -s) + sd(p + 3 * t - s, -s);
      if (d >= beta) continue;
      bool strong = mn >= 3 && 2 * d < (beta >> 1) && abs(p[0] - p[-s]) < 3 * tc && abs(p[3 * t] - p[3 * t - s]) < 3 * tc;
      bool wide = strong && mn >= 4;
      for (int k = 0; k < 4; k++, p += t) {
        int p0 = p[-s], p1 = p[-2 * s], p2 = p[-3 * s], q0 = p[0], q1 = p[s], q2 = p[2 * s];
        if (wide) { // linear blend over 6 samples each side
          int v[14]; for (int a = 0; a < 14; a++) v[a] = p[(a - 7) * s];
          for (int a = 1; a < 13; a++) { int sum = 0; for (int b = -3; b <= 3; b++) sum += v[clp(a + b, 0, 13)]; sum += v[a]; int n = (sum + 4) >> 3; p[(a - 7) * s] = clp(n, v[a] - 2 * tc, v[a] + 2 * tc); }
        } else if (strong) {
          int p3 = p[-4 * s], q3 = p[3 * s], T = 2 * tc;
          p[-s] = clp((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0 - T, p0 + T); p[-2 * s] = clp((p2 + p1 + p0 + q0 + 2) >> 2, p1 - T, p1 + T); p[-3 * s] = clp((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - T, p2 + T);
          p[0] = clp((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0 - T, q0 + T); p[s] = clp((p0 + q0 + q1 + q2 + 2) >> 2, q1 - T, q1 + T); p[2 * s] = clp((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2 - T, q2 + T);
        } else {
          int D = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4; if (abs(D) >= tc * 10) continue; D = clp(D, -tc, tc);
          p[-s] = clp(p0 + D, 0, 1023); p[0] = clp(q0 - D, 0, 1023);
          if (mn >= 3) { p[-2 * s] = clp(p1 + clp((((p2 + p0 + 1) >> 1) - p1 + D) >> 1, -tc / 2, tc / 2), 0, 1023); p[s] = clp(q1 + clp((((q2 + q0 + 1) >> 1) - q1 - D) >> 1, -tc / 2, tc / 2), 0, 1023); }
        }
      }
    }
  }
}
static const int cdDir[8][2][2] = {{{1, -1}, {2, -2}}, {{1, 0}, {2, -1}}, {{1, 0}, {2, 0}}, {{1, 0}, {2, 1}}, {{1, 1}, {2, 2}}, {{0, 1}, {1, 2}}, {{0, 1}, {0, 2}}, {{0, 1}, {-1, 2}}}; // {dx,dy}
static int cdefDir(const i16* p, int st, int& var) {
  // sum of squared line sums per direction, normalised by line length
  static bool init = false; static u8 line[8][64]; static int cnt[8][16];
  if (!init) {
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) { int i = y * 8 + x; line[0][i] = x + y; line[1][i] = x / 2 + y; line[2][i] = y; line[3][i] = 3 + y - x / 2; line[4][i] = 7 + y - x; line[5][i] = 3 - y / 2 + x; line[6][i] = x; line[7][i] = y / 2 + x; }
    // match offsets above: dir0 moves (+1,-1) keeps x+y const etc.
    memset(cnt, 0, sizeof cnt); for (int d = 0; d < 8; d++) for (int i = 0; i < 64; i++) cnt[d][line[d][i]]++;
    init = true;
  }
  int mean = 0; for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) mean += p[y * st + x]; mean /= 64;
  i64 best = -1, c[8]; int bd = 0;
  for (int d = 0; d < 8; d++) { int s[16] = {0}; for (int i = 0; i < 64; i++) s[line[d][i]] += p[(i >> 3) * st + (i & 7)] - mean; c[d] = 0; for (int k = 0; k < 16; k++) if (cnt[d][k]) c[d] += (i64)s[k] * s[k] * 840 / cnt[d][k]; if (c[d] > best) { best = c[d]; bd = d; } }
  var = (int)min<i64>(2000000000, (best - c[(bd + 4) & 7]) / 840); return bd;
}
static inline int constrain(int d, int thr, int sh) { int a = abs(d), v = thr - (a >> sh); if (v <= 0) return 0; v = min(a, v); return d < 0 ? -v : v; }
// filter one 8x8 block from src into dst
static void cdef8(const i16* src, i16* dst, int W, int H, int x0, int y0, int dir, int pri, int sec) {
  int sp = pri ? max(0, 5 - log2i(pri)) : 0, ss = sec ? max(0, 5 - log2i(sec)) : 0; sp = max(0, sp - 0); 
  for (int y = y0; y < y0 + 8; y++) for (int x = x0; x < x0 + 8; x++) {
    int v = src[y * W + x], sum = 0, mx = v, mn = v;
    auto tap = [&](int dx, int dy, int s, int sh, int w) { int xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= W || yy >= H) return; int n = src[yy * W + xx]; sum += w * constrain(n - v, s, sh); mx = max(mx, n); mn = min(mn, n); };
    for (int k = 0; k < 2; k++) {
      if (pri) { const int* o = cdDir[dir][k]; tap(o[0], o[1], pri, sp, k ? 2 : 4); tap(-o[0], -o[1], pri, sp, k ? 2 : 4); }
      if (sec) for (int e : {2, 6}) { const int* o = cdDir[(dir + e) & 7][k]; tap(o[0], o[1], sec, ss, k ? 1 : 2); tap(-o[0], -o[1], sec, ss, k ? 1 : 2); }
    }
    dst[y * W + x] = clp(v + ((8 + sum - (sum < 0)) >> 4), mn, mx);
  }
}
struct CdefInfo { vector<u8> dir; vector<int> var; };
static void cdefAnalyse(const Frame& f, CdefInfo& I) {
  int bw = f.W / 8, bh = f.H / 8; I.dir.resize(bw * bh); I.var.resize(bw * bh);
  for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) { int v; I.dir[y * bw + x] = cdefDir(&f.pl[0][y * 8 * f.W + x * 8], f.W, v); I.var[y * bw + x] = v; }
}
static void cdefBlock(const Frame& f, const vector<i16>& src, vector<i16>& dst, const CdefInfo& I, int pl, int bx, int by, int idx, double bs) {
  int i = by * (f.W / 8) + bx, qi = (by * 2) * f.w4 + bx * 2;
  if (!f.en[0][qi] && !f.en[0][qi + 1] && !f.en[0][qi + f.w4] && !f.en[1][qi] && !f.en[2][qi]) return; // nothing coded here
  double st = bs * pow(2.0, f.qi[qi] / 8.0) / 16;
  int pri = (int)(cdPri[idx] * st + 0.5), sec = (int)(cdSec[idx] * st + 0.5);
  if (pl == 0 && pri) { int v = I.var[i] >> 10; int k = v ? min(12, log2i(v)) : 0; pri = I.var[i] ? (pri * (4 + k) + 8) >> 4 : 0; }
  if (pri || sec) cdef8(src.data(), dst.data(), f.W, f.H, bx * 8, by * 8, I.dir[i], pri, sec);
}
static void applyCdef(Frame& f, int q, const FilterParams& p) {
  bool any = false; for (int a : p.cd) any |= a > 0; if (!any) return;
  CdefInfo I; cdefAnalyse(f, I); double bs = baseStep(q, 0);
  for (int pl = 0; pl < 3; pl++) { vector<i16> src = f.pl[pl]; for (int by = 0; by < f.H / 8; by++) for (int bx = 0; bx < f.W / 8; bx++) { int idx = p.cd[(by / 8) * p.bw + bx / 8]; if (idx) cdefBlock(f, src, f.pl[pl], I, pl, bx, by, idx, bs); } }
}
static void applyFilters(Frame& f, int q, const FilterParams& p) { deblock(f, q, p.db); applyCdef(f, q, p); }
static void chooseFilters(const Frame& f, const Frame& org, int q, FilterParams& p) {
  p.init(f); p.db = 0;
  // perceptually weighted squared error per 8x8 block
  auto err = [&](const vector<i16>& a, int pl, int bx, int by) { double s = 0; for (int y = by * 8; y < by * 8 + 8; y++) for (int x = bx * 8; x < bx * 8 + 8; x++) { double d = a[y * f.W + x] - org.pl[pl][y * f.W + x]; s += d * d; } int qi = f.qi[(by * 2) * f.w4 + bx * 2]; return s * pow(2.0, -qi / 4.0) * (pl ? 0.5 : 1); };
  Frame best = f;
  if (!NO_DB) { double be = 1e30; for (int d = 0; d < 8; d++) { Frame g = f; deblock(g, q, d); double e = 0; for (int pl = 0; pl < 3; pl++) for (int y = 0; y < f.H / 8; y++) for (int x = 0; x < f.W / 8; x++) e += err(g.pl[pl], pl, x, y); if (e < be) { be = e; p.db = d; best = g; } } }
  if (NO_CDEF) return;
  CdefInfo I; cdefAnalyse(best, I); double bs = baseStep(q, 0); vector<double> e(p.cd.size() * NCD, 0);
  for (int pl = 0; pl < 3; pl++) for (int k = 0; k < NCD; k++) { vector<i16> dst = best.pl[pl]; for (int by = 0; by < f.H / 8; by++) for (int bx = 0; bx < f.W / 8; bx++) { if (k) cdefBlock(best, best.pl[pl], dst, I, pl, bx, by, k, bs); e[((by / 8) * p.bw + bx / 8) * NCD + k] += err(dst, pl, bx, by); } }
  double lam = LAMBDA * bs * bs;
  for (size_t i = 0; i < p.cd.size(); i++) { double b = 1e30; for (int k = 0; k < NCD; k++) { double J = e[i * NCD + k] * (1 + CDEF_BIAS * k) + (k ? lam * 2 : 0); if (J < b) { b = J; p.cd[i] = k; } } }
}
