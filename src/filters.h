// Deblocking of block edges. It runs once, after all blocks are decoded, so nothing predicts from filtered samples.
static inline int clp(int v, int a, int b) { return v < a ? a : v > b ? b : v; }
template <int M> static void codeFilters(Coder<M>& c, int& db) { int v = 0; for (int i = 2; i >= 0; i--) v = v * 2 + c.bin(C_DB, (db >> i) & 1); db = v; }
static void deblock(Frame& f, int q, int db) {
  if (!db) return;
  static const int strg[8] = {0, 1, 2, 3, 4, 6, 8, 12}; // in halves
  for (int dir = 0; dir < 2; dir++) for (int y4 = 0; y4 < f.h4; y4++) for (int x4 = 0; x4 < f.w4; x4++) {
    int i = y4 * f.w4 + x4, j = dir ? i - f.w4 : i - 1;
    if (dir ? y4 == 0 : x4 == 0) continue;
    int lq = dir ? f.lh[i] : f.lw[i], lp = dir ? f.lh[j] : f.lw[j];
    if ((dir ? y4 * 4 : x4 * 4) & ((1 << lq) - 1)) continue;      // not on this block's edge
    if (f.screen && (f.tool[i] == T_PAL || f.tool[j] == T_PAL)) continue; // palette pixels are exact
    int st = f.W; int s = dir ? st : 1, t = dir ? 1 : st;           // s: across, t: along
    i64 step = stepQ12(q, f.qi[i] + f.qi[j]) * strg[db];
    for (int pl = 0; pl < 3; pl++) {
      i64 ps = planeStepQ(step, pl); int tc = (int)min<i64>(1 << 20, (ps * 102 + (1 << 22)) >> 23), beta = (int)min<i64>(1 << 20, (ps * 358 + (1 << 22)) >> 23);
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
