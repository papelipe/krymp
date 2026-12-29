// Small CLI around the library's butteraugli: prints max norm and 3-norm. (added for the benchmark)
#include <cstdio>
#include <vector>
#include "lib/base/span.h"
#include "lib/base/status.h"
#include "lib/extras/dec/color_hints.h"
#include "lib/extras/dec/decode.h"
#include "lib/extras/metrics.h"
#include "lib/extras/packed_image.h"
#include "tools/file_io.h"
#include "tools/no_memory_manager.h"
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  std::vector<jpegli::extras::PackedPixelFile> ppf(2);
  for (size_t i = 0; i < 2; ++i) {
    std::vector<uint8_t> e;
    if (!jpegli_tools::ReadFile(argv[1 + i], &e) || !jpegli::extras::DecodeBytes(jpegli::Bytes(e), jpegli::extras::ColorHints(), &ppf[i])) return 2;
  }
  jpegli::ButteraugliParams p; jpegli::ImageF map;
  float mx = jpegli::ButteraugliDistance(jpegli_tools::NoMemoryManager(), ppf[0], ppf[1], p, &map);
  auto r = jpegli::ComputeDistanceP(map, p, 3); if (!r.ok()) return 3;
  printf("%.6f %.6f\n", mx, std::move(r).value_());
}
