  // Encoder side of the screen tools (member functions of Encoder).
  vector<u32> hv[2], hhead[2], hcnt[2]; vector<i32> hnext[2]; enum { HB = 16 };
  void buildHash() { // every position's 4x4 and 8x8 source block; flat blocks are left out
    int W = f.W, H = f.H; vector<u32> v(W * H), a(W * H, 0); vector<u8> fl(W * H, 0);
    for (int i = 0; i < W * H; i++) v[i] = (org.pl[0][i] | org.pl[1][i] << 10 | (u32)(org.pl[2][i] >> 1) << 20) + 1;
    for (int k = 0; k < 2; k++) { hv[k].assign(W * H, 0); hhead[k].assign(1 << HB, 0); hcnt[k].assign(1 << HB, 0); hnext[k].assign(W * H, -1); }
    for (int y = 0; y + 4 <= H; y++) for (int x = 0; x + 4 <= W; x++) { u32 h = 0; bool fx = true, fy = true; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) { u32 p = v[(y + j) * W + x + i]; h = (h ^ p) * 0x9E3779B1u; h ^= h >> 15; fx &= p == v[(y + j) * W + x]; fy &= p == v[y * W + x + i]; } a[y * W + x] = h | 1; fl[y * W + x] = fx | fy << 1; }
    for (int y = 0; y + 4 <= H; y++) for (int x = 0; x + 4 <= W; x++) {
      int i = y * W + x; if (!fl[i]) ins(0, i, a[i]);
      if (y + 8 <= H && x + 8 <= W && !(fl[i] & fl[i + 4] & fl[i + 4 * W] & fl[i + 4 * W + 4])) ins(1, i, ((a[i] * 31 + a[i + 4]) * 0x85EBCA6Bu ^ (a[i + 4 * W] * 37 + a[i + 4 * W + 4])) * 0xC2B2AE35u | 1);
    }
  }
  void ins(int k, int i, u32 h) { hv[k][i] = h; u32 b = h >> (32 - HB); hnext[k][i] = (i32)hhead[k][b] - 1; hhead[k][b] = i + 1; hcnt[k][b]++; }
  // weighted squared error, on the same scale as the coefficient-domain error of intra blocks
  double wdist(const i16* res, int lw, int lh, int pl) {
    float co[1024]; static thread_local FwdCache fc; fc.have[0] = false; fwd(res, lw, lh, 0, co, fc); int w = 1 << lw, h = 1 << lh, n = min(32, w) * min(32, h); const i32* qm = qmT[pl > 0][lw][lh].data(); const float* dw = dwT[pl > 0][lw][lh].data(); double s = 0, c2 = 0, is = 1 / planeStep(step, pl);
    for (int i = 0; i < n; i++) { double a = co[i] * 64 / qm[i] * is; s += a * a * dw[i]; c2 += co[i] * co[i]; }
    if (w > 32 || h > 32) { double r2 = 0; for (int i = 0; i < w * h; i++) r2 += res[i] * res[i]; s += max(0.0, r2 - c2) / 2 * is * is; }
    return s * SCR_W;
  }
  double tryPalette(Leaf& L, double bound) {
    const double pwt = leafWeight(L); int w = L.w, h = L.h, N = w * h; if (N < 32) return 1e30;
    struct E { Col c; int n; }; static thread_local vector<E> hist; hist.clear(); static thread_local i16 id[4096];
    int last = 0; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int o = (L.y + y) * f.W + L.x + x; Col c{{org.pl[0][o], org.pl[1][o], org.pl[2][o]}};
      if (hist.empty() || !(hist[last].c == c)) { size_t k = 0; while (k < hist.size() && !(hist[k].c == c)) k++; if (k == hist.size()) { if (k >= 160) return 1e30; hist.push_back({c, 0}); } last = k; }
      hist[last].n++; id[y * w + x] = last; }
    int nh = hist.size(); vector<int> od(nh); for (int i = 0; i < nh; i++) od[i] = i; std::sort(od.begin(), od.end(), [&](int a, int b) { return hist[a].n != hist[b].n ? hist[a].n > hist[b].n : a < b; });
    double best = 1e30; vector<Col> bp; vector<u8> bi; vector<Col> tried;
    const double iy = 1 / planeStep(step, 0), ib = 1 / planeStep(step, 1), ir = 1 / planeStep(step, 2);
    auto dist = [&](const Col& a, const Col& b) { double y = (a.v[0] - b.v[0]) * iy, u = (a.v[1] - b.v[1]) * ib, v = (a.v[2] - b.v[2]) * ir; return y * y + u * u + v * v; };
    for (double tol : {1.0, 2.0, 0.4}) {
      double T = tol * SCR_TOL; T *= T; vector<Col> pal; vector<double> sm; vector<char> fix; vector<int> as(nh); bool ok = true;
      for (int k : od) {
        int b = -1; double bd = T; for (size_t j = 0; j < pal.size(); j++) { double d = dist(pal[j], hist[k].c); if (d <= bd) { bd = d; b = j; } }
        if (b < 0) { if ((int)pal.size() >= PALMAX) { ok = false; break; }
          int pb = -1; double pd = T * 0.5; for (int j = 0; j < f.ss.np; j++) { double d = dist(f.ss.pp[j], hist[k].c); if (d < pd) { pd = d; pb = j; } }
          b = pal.size(); pal.push_back(pb >= 0 ? f.ss.pp[pb] : hist[k].c); fix.push_back(pb >= 0); }
        as[k] = b;
      }
      if (!ok) continue;
      int K = pal.size(); sm.assign(K * 4, 0); for (int k = 0; k < nh; k++) { double* s = &sm[as[k] * 4]; s[3] += hist[k].n; for (int p = 0; p < 3; p++) s[p] += (double)hist[k].c.v[p] * hist[k].n; }
      for (int j = 0; j < K; j++) if (!fix[j]) { double* s = &sm[j * 4]; pal[j].v[0] = colY(invY((int)lrint(s[0] / s[3]))); for (int p = 1; p < 3; p++) pal[j].v[p] = colC(invC((int)lrint(s[p] / s[3]))); }
      std::sort(pal.begin(), pal.end()); pal.erase(std::unique(pal.begin(), pal.end()), pal.end()); K = pal.size();
      if (pal.size() == tried.size() && std::equal(pal.begin(), pal.end(), tried.begin())) continue; tried = pal;
      static thread_local vector<float> dm; dm.resize(nh * K); vector<u8> nr(nh);
      for (int k = 0; k < nh; k++) { int b = 0; for (int j = 0; j < K; j++) { dm[k * K + j] = dist(pal[j], hist[k].c); if (dm[k * K + j] < dm[k * K + b]) b = j; } nr[k] = b; }
      L.pal = pal; L.idx.resize(N); est.bits = 0; codeColours(est, f, L.pal); double J = LAMBDA * est.bits; if (J >= min(best, bound)) continue;
      if (K > 1) {
        static thread_local PixCtx P; pixInit(f, L, P); const double wt = SCR_W * 0.35 * pwt; // mean frequency weight, for index choice only
        est.bits = 0;
        for (int y = 0; y < h; y++) { u8* p = &P.m[(y + 2) * P.stride + 2]; p[w] = p[w - P.stride]; p[w + 1] = p[w];
          for (int x = 0; x < w; x++) {
            int k = id[y * w + x], v = nr[k];
            if (SCR_IRDO) { double b0 = est.bits; codePix(est, P, p + x, K, v); double bv = est.bits - b0, bj = wt * dm[k * K + v] + LAMBDA * bv; 
              if (bv > 0.5) for (int a : {(int)p[x - 1], (int)p[x - P.stride], v - 1, v + 1}) { if (a < 0 || a >= K || a == v) continue; double d = wt * dm[k * K + a]; if (d >= bj) continue; est.bits = b0; codePix(est, P, p + x, K, a); double bb = est.bits - b0; if (d + LAMBDA * bb < bj) { bj = d + LAMBDA * bb; bv = bb; p[x] = a; L.idx[y * w + x] = a; v = a; } }
              est.bits = b0 + bv; }
            else codePix(est, P, p + x, K, v);
            p[x] = v; L.idx[y * w + x] = v;
          }
          if (J + LAMBDA * est.bits > min(best, bound)) break;
        }
        J += LAMBDA * est.bits; if (J >= min(best, bound)) continue;
      } else std::fill(L.idx.begin(), L.idx.end(), 0);
      i16 res[4096]; for (int pl = 0; pl < 3; pl++) { bool nz = false; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) nz |= (res[y * w + x] = org.pl[pl][(L.y + y) * f.W + L.x + x] - pal[L.idx[y * w + x]].v[pl]) != 0; if (nz) J += pwt * wdist(res, log2i(w), log2i(h), pl); }
      if (J < best) { best = J; bp = pal; bi = L.idx; }
    }
    if (best < 1e29) { L.pal = bp; L.idx = bi; L.mode = M_DC; for (int p = 0; p < 3; p++) L.lev[p].clear(); }
    return best;
  }
  double tryCopy(Leaf& L, double bound) {
    const double pwt = leafWeight(L); int w = L.w, h = L.h, x = L.x, y = L.y, W = f.W; double bj = 1e30; int bbx = 0, bby = 0;
    double k0 = 0.35 * pwt / (planeStep(step, 0) * planeStep(step, 0)), k1 = 0.35 * pwt / (planeStep(step, 1) * planeStep(step, 1));
    auto ev = [&](int bx, int by) {
      if (by < 0 || by > 32000 || abs(bx) > 32000 || (!bx && !by) || (bx == bbx && by == bby) || !copyOK(f, x, y, w, h, bx, by)) return;
      L.bx = bx; L.by = by; est.bits = 0; codeBV(est, f, L); double J = LAMBDA * est.bits;
      for (int j = 0; j < h && J < bj; j++) { int o = (y + j) * W + x, s = (y + j - by) * W + x - bx; i64 a = 0, b = 0; for (int i = 0; i < w; i++) { int d = org.pl[0][o + i] - f.pl[0][s + i]; a += d * d; d = org.pl[1][o + i] - f.pl[1][s + i]; b += d * d; d = org.pl[2][o + i] - f.pl[2][s + i]; b += d * d; } J += a * k0 + b * k1; }
      if (J < bj) { bj = J; bbx = bx; bby = by; }
    };
    for (int i = 0; i < NBV; i++) ev(f.ss.bv[i][0], f.ss.bv[i][1]);
    int k = min(w, h) >= 8, u = k ? 8 : 4, an[2] = {-1, -1}; // up to two anchors: the rarest non-flat sub-blocks
    for (int j = 0; j < h; j += u) for (int i = 0; i < w; i += u) { int o = (y + j) * W + x + i; if (!hv[k][o]) continue; auto ct = [&](int q) { return hcnt[k][hv[k][q] >> (32 - HB)]; }; if (ct(o) < 2) continue; if (an[0] < 0 || ct(o) < ct(an[0])) { an[1] = an[0]; an[0] = o; } else if (an[1] < 0 || ct(o) < ct(an[1])) an[1] = o; }
    for (int o : an) if (o >= 0) { int st = 0, ok = 0; for (int i = hnext[k][o]; i >= 0 && st < 512 && ok < 48; i = hnext[k][i], st++) if (hv[k][i] == hv[k][o]) { ok++; ev(o % W - i % W, o / W - i / W); } }
    if (bj >= 1e29) return 1e30;
    L.bx = bbx; L.by = bby; est.bits = 0; codeBV(est, f, L); double J = LAMBDA * est.bits; L.tx = 0;
    static thread_local TB t[3]; static thread_local FwdCache fc; vector<i16> lev; i16 res[4096], pred[4096]; int lw = log2i(w), lh = log2i(h); for (auto& l : L.lev) l.clear();
    for (int pl = 0; pl < 3; pl++) {
      copyPred(f, pl, L, pred); const i16* o = &org.pl[pl][y * W + x]; for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) res[j * w + i] = o[j * W + i] - pred[j * w + i];
      if (pl) { t[pl].yA = t[0].a; t[pl].cbA = t[1].a; }
      fc.have[0] = false; J += pwt * tryTx(res, fc, L, pl, t[pl], lev, (pl ? LAMBDA_C : LAMBDA) / pwt, 1e30); if (J >= bound) return 1e30; L.lev[pl] = lev;
      setupTB(f, t[pl], pl, L); memset(t[pl].a, 0, sizeof t[pl].a); auto& s = scanT[lw][lh]; int lk = log2i(t[pl].kw); for (size_t i = 0; i < lev.size(); i++) t[pl].a[(s[i] >> lk) * 34 + (s[i] & (t[pl].kw - 1))] = abs(lev[i]);
    }
    return J;
  }
  double evalScreen(Leaf& L, double bound, int hint) {
    double tb[3]; for (int k = 0; k < 3; k++) { L.tool = k; est.bits = 0; codeTool(est, f, L); tb[k] = LAMBDA * est.bits; }
    double best = bound; Leaf B = L; B.tool = T_INTRA; bool alt = false;
    if (SCR_IBC) { Leaf C = L; C.tool = T_IBC; double J = tryCopy(C, best - tb[1]) + tb[1]; if (J < best) { best = J; B = std::move(C); alt = true; } }
    if (SCR_PAL) { Leaf C = L; C.tool = T_PAL; double J = tryPalette(C, best - tb[2]) + tb[2]; if (J < best) { best = J; B = std::move(C); alt = true; } }
    L.tool = T_INTRA; double J = evalIntra(L, best - tb[0], hint) + tb[0];
    if (J < best || !alt) return J;
    L = std::move(B);
    if (L.tool == T_PAL) paintPalette(f, L);
    else { i16 pred[4096]; for (int pl = 0; pl < 3; pl++) { copyPred(f, pl, L, pred); reconstruct(L.lev[pl], pl, log2i(L.w), log2i(L.h), 0, planeStepQ(stepQ12(q, 2 * curDq), pl), pred, &f.pl[pl][L.y * f.W + L.x], f.W); } }
    updScr(f.ss, L); setMaps(f, L, curDq); return best;
  }
  // drawn content has many 8x8 blocks with real contrast but only a few exact colours; camera pictures have next to none
  static bool looksDrawn(const vector<u8>& rgb, int w, int h) {
    int hit = 0, tot = 0;
    for (int y = 0; y + 8 <= h; y += 8) for (int x = 0; x + 8 <= w; x += 8) {
      u32 c[17]; int n = 0, lo = 255, hi = 0; tot++;
      for (int j = 0; j < 64 && n < 17; j++) { const u8* p = &rgb[((size_t)(y + (j >> 3)) * w + x + (j & 7)) * 3]; u32 v = p[0] << 16 | p[1] << 8 | p[2]; lo = min(lo, (int)p[1]); hi = max(hi, (int)p[1]); int k = 0; while (k < n && c[k] != v) k++; if (k == n) c[n++] = v; }
      hit += n > 1 && n <= 16 && hi - lo >= 24;
    }
    return hit > SCR_FRAC * tot;
  }
