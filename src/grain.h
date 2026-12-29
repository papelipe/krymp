// Texture synthesis ("grain"), optional: runs once on the final luma, after deblocking, so nothing predicts from it.
// Per 32x32 area the file holds a strength and one of six spectral shapes. Present only when FL_GRAIN is set in the header.
enum { GB = 32, GSH = 6, GT = 128, GR_EDGE = 5 }; // GR_EDGE: gradient limit, in standard deviations. Contexts C_GR: 3*8 strength, 1 same-shape, 7 shape
struct GrainParams { int bw = 0, bh = 0; vector<u8> s, k; void init(const Frame& f) { bw = (f.W + GB - 1) / GB; bh = (f.H + GB - 1) / GB; s.assign(bw * bh, 0); k = s; } };
static i16 grainT[GSH][GT * GT];                          // toroidal tiles, standard deviation 32
static u32 ghash(u32 x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; return x ^ (x >> 16); }
static void initGrain() {
  static const int K[GSH][5][5] = {
    {{0,-1,-1,-1,0},{-1,-2,0,-2,-1},{-1,0,20,0,-1},{-1,-2,0,-2,-1},{0,-1,-1,-1,0}},                       // fine
    {{-2,-3,-4,-3,-2},{-3,2,6,2,-3},{-4,6,20,6,-4},{-3,2,6,2,-3},{-2,-3,-4,-3,-2}},                // medium
    {{-1,-2,-2,-2,-1},{-1,-2,-2,-2,-1},{4,8,8,8,4},{-1,-2,-2,-2,-1},{-1,-2,-2,-2,-1}},             // horizontal streaks
    {{-1,-1,4,-1,-1},{-2,-2,8,-2,-2},{-2,-2,8,-2,-2},{-2,-2,8,-2,-2},{-1,-1,4,-1,-1}},             // vertical
    {{0,0,-2,-1,1},{0,-3,-2,5,-1},{-2,-2,14,-2,-2},{-1,5,-2,-3,0},{1,-1,-2,0,0}},                   // rising diagonal
    {{1,-1,-2,0,0},{-1,5,-2,-3,0},{-2,-2,14,-2,-2},{0,-3,-2,5,-1},{0,0,-2,-1,1}}};                  // falling diagonal
  vector<int> w(GT * GT), o(GT * GT);
  for (int i = 0; i < GT * GT; i++) w[i] = __builtin_popcount(ghash(i + 1)) - 16;
  for (int s = 0; s < GSH; s++) {
    u64 e = 0;
    // The row pointer matters: with the whole index in the inner loop, Apple clang 21 at -O2 and above computes wrong values.
    for (int y = 0; y < GT; y++) for (int x = 0; x < GT; x++) { int a = 0; for (int j = 0; j < 5; j++) { const int* r = &w[((y + j) & (GT - 1)) * GT]; for (int i = 0; i < 5; i++) a += K[s][j][i] * r[(x + i) & (GT - 1)]; } o[y * GT + x] = a; e += (i64)a * a; }
    int sd = 1; while ((u64)sd * sd * GT * GT < e) sd++;
    for (int i = 0; i < GT * GT; i++) grainT[s][i] = (i16)max(-96, min(96, o[i] * 32 / sd));
  }
}
template <int M> static void codeGrain(Coder<M>& c, GrainParams& g) {
  for (int i = 0; i < g.bw * g.bh; i++) {
    int L = i % g.bw ? g.s[i - 1] : 0, A = i >= g.bw ? g.s[i - g.bw] : 0, t = L + A, cl = t == 0 ? 0 : t < 5 ? 1 : 2, r = 1;
    for (int j = 2; j >= 0; j--) r = r * 2 + c.bin(C_GR + cl * 8 + r, (g.s[i] >> j) & 1);
    g.s[i] = r - 8; int pk = L ? g.k[i - 1] : A ? g.k[i - g.bw] : 0; if (!g.s[i]) continue;
    if (c.bin(C_GR + 24, g.k[i] == pk)) { g.k[i] = pk; continue; }
    r = 1; for (int j = 2; j >= 0; j--) r = r * 2 + c.bin(C_GR + 24 + r, (g.k[i] >> j) & 1);
    g.k[i] = min(r - 8, GSH - 1);
  }
}
static const int grAmp[8] = {0, 20, 28, 40, 56, 80, 113, 160}; // standard deviation, 1/16 of a 10-bit step
static void applyGrain(Frame& f, const GrainParams& g) {
  initGrain(); const vector<i16> src = f.pl[0]; int W = f.W, H = f.H;
  for (int by = 0; by < g.bh; by++) for (int bx = 0; bx < g.bw; bx++) {
    int i = by * g.bw + bx, a = grAmp[g.s[i]]; if (!a) continue;
    u32 hs = ghash(i * 2 + 77777); int ox = hs & (GT - 1), oy = (hs >> 8) & (GT - 1); const i16* T = grainT[g.k[i]];
    int g1 = a * GR_EDGE >> 4, rc = 65536 / max(1, g1);        // fade out between g1 and 2*g1 of local gradient
    for (int y = by * GB; y < min(H, by * GB + GB); y++) for (int x = bx * GB; x < min(W, bx * GB + GB); x++) {
      int xl = max(0, x - 1), xr = min(W - 1, x + 1), yu = max(0, y - 1), yd = min(H - 1, y + 1);
      int gr = max(abs(src[y * W + xl] - src[y * W + xr]), abs(src[yu * W + x] - src[yd * W + x]));
      int m = gr <= g1 ? 256 : max(0, (2 * g1 - gr) * rc >> 8);
      int n = T[((y + oy) & (GT - 1)) * GT + ((x + ox) & (GT - 1))] * a * m; // 5+4+8 fractional bits
      f.pl[0][y * W + x] = (i16)clp(src[y * W + x] + ((n + 65536) >> 17), 0, 1023);
    }
  }
}
