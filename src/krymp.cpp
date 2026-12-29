// Krymp: an experimental lossy still-image codec. Command line program.
#include <cctype>
#include "decoder.h"
#ifndef KRYMP_DECODER_ONLY
#include "encoder.h"
#endif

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
int main(int argc, char** argv) {
  initTables();
#ifndef KRYMP_DECODER_ONLY
  initTransforms();
  if (argc >= 4 && !strcmp(argv[1], "enc")) {
    int q = 60, e = (int)EFFORT; const char *rec = 0, *dump = 0; for (int i = 4; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "-q")) q = max(0, min(127, atoi(argv[i + 1]))); if (!strcmp(argv[i], "-e")) e = max(0, min(4, atoi(argv[i + 1]))); if (!strcmp(argv[i], "-g")) GRAIN = max(0.0, min(1.0, atof(argv[i + 1]))); if (!strcmp(argv[i], "-r")) rec = argv[i + 1]; if (!strcmp(argv[i], "-d")) dump = argv[i + 1]; }
    int w, h; auto rgb = readPPM(argv[2], w, h); vector<u8> r; auto o = encode(rgb, w, h, q, rec ? &r : 0, dump, e); writeFile(argv[3], o); if (rec) writePPM(rec, r, w, h); return 0;
  }
#endif
  if (argc == 4 && !strcmp(argv[1], "dec")) { int w, h; auto r = decode(readFile(argv[2]), w, h); writePPM(argv[3], r, w, h); return 0; }
  fprintf(stderr, "usage: krymp enc in.ppm out.krymp [-q 0..127, lower is better] [-e effort 0..4, default 3] [-g 0..1 texture synthesis, default 0 = off] [-r recon.ppm]\n       krymp dec in.krymp out.ppm\n"); return 1;
}
