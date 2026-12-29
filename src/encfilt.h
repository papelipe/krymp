// Encoder: picks the deblocking strength with the least error, weighted by the local step.
static int chooseFilters(const Frame& f, const Frame& org, int q) {
  double wt[201]; for (int i = 0; i < 201; i++) wt[i] = pow(2.0, -(i - 100) / 4.0);
  auto err = [&](const vector<i16>& a, int pl, int bx, int by) { double s = 0; for (int y = by * 8; y < by * 8 + 8; y++) for (int x = bx * 8; x < bx * 8 + 8; x++) { double d = a[y * f.W + x] - org.pl[pl][y * f.W + x]; s += d * d; } int qi = f.qi[(by * 2) * f.w4 + bx * 2]; return s * wt[qi + 100] * (pl ? 0.5 : 1); };
  int db = 0; if (NO_DB) return db;
  double be = 1e30; for (int d = 0; d < 8; d++) { Frame g = f; deblock(g, q, d); double e = 0; for (int pl = 0; pl < 3; pl++) for (int y = 0; y < f.H / 8; y++) for (int x = 0; x < f.W / 8; x++) e += err(g.pl[pl], pl, x, y); if (e < be) { be = e; db = d; } }
  return db;
}
// Texture synthesis: strength from the high-pass energy lost in coding, shape from the autocorrelation of the residual.
static void chooseGrain(const Frame& f, const Frame& org, GrainParams& g) {
  g.init(f); initGrain(); int W = f.W, H = f.H;
  double ac[GSH][4]; static const int lg[4][2] = {{1, 0}, {0, 1}, {1, 1}, {-1, 1}};
  for (int s = 0; s < GSH; s++) for (int l = 0; l < 4; l++) { double e = 0, z = 0; for (int y = 0; y < GT; y++) for (int x = 0; x < GT; x++) { int a = grainT[s][y * GT + x]; e += a * grainT[s][((y + lg[l][1]) % GT) * GT + (x + lg[l][0] + GT) % GT]; z += a * a; } ac[s][l] = e / z; }
  auto hp = [&](const vector<i16>& p) { vector<float> o(W * H), t(W * H); // sample minus 5x5 mean
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { int s = 0; for (int d = -2; d <= 2; d++) s += p[y * W + clp(x + d, 0, W - 1)]; t[y * W + x] = s; }
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { float s = 0; for (int d = -2; d <= 2; d++) s += t[clp(y + d, 0, H - 1) * W + x]; o[y * W + x] = p[y * W + x] - s / 25; } return o; };
  vector<float> a = hp(org.pl[0]), b = hp(f.pl[0]);
  for (int by = 0; by < g.bh; by++) for (int bx = 0; bx < g.bw; bx++) {
    int i = by * g.bw + bx, x1 = min(W, bx * GB + GB), y1 = min(H, by * GB + GB); vector<double> c;
    for (int y = by * GB; y < y1; y += 4) for (int x = bx * GB; x < x1; x += 4) { double e = 0; for (int k = 0; k < 16; k++) { int j = (y + (k >> 2)) * W + x + (k & 3); e += a[j] * a[j] - b[j] * b[j]; } c.push_back(e / 16); }
    std::sort(c.begin(), c.end());
    double v = c[(size_t)(c.size() * GR_PCT)]; // low percentile: an edge or a letter fills few cells, texture fills all
    double sd = v > 0 ? GRAIN * sqrt(v) * 16 : 0; if (sd < GR_MIN * 64) continue;
    double r = 1 + 2 * log2(sd / grAmp[1]); int L = bx ? g.s[i - 1] : 0, A = by ? g.s[i - g.bw] : 0, pr = L ? L : A;
    g.s[i] = pr && fabs(r - pr) < GR_HYS ? pr : clp((int)floor(r + 0.5), 1, 7);
    double q[4] = {0}, z = 1e-9; auto rs = [&](int y, int x) { return (double)a[y * W + x] - b[y * W + x]; };
    for (int yy = by * GB; yy < y1; yy += 8) for (int xx = bx * GB; xx < x1; xx += 8) { // every 8x8 cell counts equally, so one edge cannot decide the shape
      double cq[4] = {0}, cz = 0; for (int y = yy; y < min(y1 - 1, yy + 8); y++) for (int x = max(xx, bx * GB + 1); x < min(x1 - 1, xx + 8); x++) { double e = rs(y, x); cz += e * e; for (int l = 0; l < 4; l++) cq[l] += e * rs(y + lg[l][1], x + lg[l][0]); }
      if (cz > 0) { z += 1; for (int l = 0; l < 4; l++) q[l] += cq[l] / cz; }
    }
    int pk = L ? g.k[i - 1] : A ? g.k[i - g.bw] : 0; double best = 1e9;
    for (int s = 0; s < GSH; s++) { double d = 0; for (int l = 0; l < 4; l++) d += pow(q[l] / z - ac[s][l], 2); d = sqrt(d) + (s != pk) * GR_SHB; if (d < best) { best = d; g.k[i] = s; } }
  }
}
