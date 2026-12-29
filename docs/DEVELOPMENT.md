# Krymp, merged version

Percentages are BD-rate against the first version (`history/first_version_src`), negative = smaller files. Order: SSIMULACRA2 / PSNR / Butteraugli, worst image in brackets.
Encoder noise: a tiny change flips decisions, so a quick run moves by about 0.4 and a full run by roughly 0.2.

## Files
- `krymp.h` shared, `decoder.h`, `encoder.h`, `krymp.cpp` (command line). `screen.h`, `filters.h`, `grain.h` are part of the format. `screen_enc.h`, `encfilt.h` are encoder only.
- `tables.h` from `training/gen_tables.py`. `priors.h` from `training/train.py`.
- `krymp`: release binary. `krymp_tune`: same source with -DTUNE, reads KRYMP_x variables, for example KRYMP_EFFORT=4. Output is the same otherwise.
- `tests/check_builds.sh`, `tests/check_robust.py`: the tests below. The numbers below come from the development photos. The repository versions use two included images instead, so their file counts differ. `results/ablation.log`: raw results.

## Final numbers
| Set | Effort | SSIMULACRA2 | PSNR | Butteraugli | encode | decode |
|---|---|---|---|---|---|---|
| dev, 14 photos, full | default 3 | -3.18 (-1.62) | -3.01 (-1.98) | -3.71 (-2.02) | x0.40 | x0.98 |
| dev, full | 4 | -4.05 (-2.42) | -3.81 (-2.52) | -4.79 (-2.32) | x1.15 | x1.03 |
| uigraphic (dev_screen), 5 qualities | 3 | -67.7 | -73.5 | -68.0 | | |
| uigraphic | 4 | -67.4 | -73.5 | -67.7 | | |
| 4 screens (uigraphic + 3 synthetic) | 3 | -61.2 (-39.7) | -65.5 (-45.4) | -58.4 (-30.4) | x1.09 | x0.67 |
| 4 screens | 4 | -61.5 (-40.6) | -65.6 (-45.8) | -59.8 (-34.7) | x1.56 | x0.77 |
| 2 screens a04 held back | 3 | -61.3 (-42.2) | -59.2 (-38.7) | -61.9 (-44.0) | | |

The harness has no full baseline for dev_screen, so the screen rows use a04's `evals.py` and its stored baseline. The harness quick run on uigraphic gives -67.7 / -73.7 (effort 3), encode x0.90, decode x0.52, and -67.2 / -73.6 (effort 4), encode x1.13, decode x0.53.
The two held back screens are one synthetic page and one resize of a tuning image. That is weak evidence.
The start state is trained on the 8 Kodak dev images. The 6 other photos did not take part. At default they gain -3.10 / -3.35 / -4.02, the Kodak images -3.23 / -2.75 / -3.46. No sign of overfitting there, but all 14 were used for tuning.

Time, user seconds, single thread, machine otherwise idle, encode best of 3, decode best of 9:

| Image | q | -e 1 | -e 3 | -e 4 | base | decode | base decode |
|---|---|---|---|---|---|---|---|
| kodim13, 0.39 MP | 28 | 1.14 | 2.57 | 9.36 | 5.93 | 0.102 | 0.085 |
| kodim13 | 54 | 0.68 | 1.87 | 4.93 | 3.61 | 0.046 | 0.037 |
| kodim07 | 28 | 0.66 | 1.63 | 4.91 | 3.51 | 0.056 | 0.042 |
| kodim07 | 54 | 0.43 | 1.09 | 2.16 | 1.86 | 0.018 | 0.020 |
| uigraphic | 28 | 0.85 | 2.52 | 3.33 | 2.60 | 0.012 | 0.023 |
| uigraphic | 54 | 1.03 | 2.06 | 2.51 | 1.78 | 0.017 | 0.026 |
| flower, 3.4 MP | 28 | 5.81 | 11.10 | 32.17 | 26.53 | 0.400 | 0.320 |
| flower | 54 | 4.28 | 8.67 | 16.38 | 14.30 | 0.173 | 0.162 |

Decoding is up to x1.33 on single files at high quality. The harness average is lower because it includes process start and small files.

## Ablation (one tool removed, full runs)
| Removed | Effort | SSIMULACRA2 | PSNR | Butteraugli |
|---|---|---|---|---|
| nothing | 3 | -3.18 | -3.01 | -3.71 |
| a10 block shapes | 3 | -2.03 | -1.92 | -2.69 |
| a02 perceptual decisions | 3 | -2.14 | -1.75 | -2.04 |
| a02, only the energy term PSY_M | 3 | -2.76 | -3.16 | -3.78 |
| trained start state | 3 | -1.71 | -1.94 | -2.57 |
| nothing | 4 | -4.05 | -3.81 | -4.79 |
| a10 block shapes | 4 | -2.21 | -2.44 | -3.21 |
| a05 entropy coding (note 1) | 4 | -1.90 | -1.58 | -2.32 |
| 6 instead of 3 luma modes tried in full | 4 | -3.59 | -3.54 | -4.27 |
| screens: nothing | 3 | -61.2 | -65.5 | -58.4 |
| screens: a04 | 3 | -6.0 | -3.4 | -7.3 |
| screens: palette | 3 | -45.0 | -44.8 | -43.5 |
| screens: block copy | 3 | -48.0 | -55.6 | -46.5 |
| screens: a10 | 3 | -59.4 | -64.6 | -58.3 |
| screens: a02 | 3 | -60.8 | -66.0 | -59.2 |
| screens: trained start state | 3 | -60.4 | -65.3 | -59.3 |

Note 1: measured on the source before a05 with a02 added. It has a10's start state, not a retrained one, and tries 3 modes. Against "3 modes" the difference is 1.7 / 2.0 / 2.0. Part of that may be training.
a02 and the trained start state do little or nothing for screens. They do not hurt either, within noise.
a03 (speed) and a06 (integer) change no compression: x0.51 encode time for a03 alone at effort 4.

## Decisions
- **Header**: signature F5 4B 79, version, flags for screen, grain and an extension area. Unknown flags are refused. See FORMAT.md.
- **a06 integers**: also the quantiser weights, chroma step factors and filter thresholds are integer now. All tables computed with exp, log, sin or pow are literals in `tables.h`.
- **a10**: strips and mixed halves are in at efforts 3 and 4. At first the merge lost half of a10's gain. a03's early exit gave up the four-way split too early, and the mixed shapes need its result. A slack factor of 1.08 at effort 4 fixed it. a03's rule "no 2:1 shapes if the split is clearly better" cost about 1 % at effort 3 and is off there.
- **a05**: a03's tables were extended to it: cached remainder costs, end position costs per block, both estimates in the frozen tables. Constants are fixed in the format.
- **a05 start state**: 78147 contexts, about half are reached in training. They are not removed. Instead each takes one byte (confidence class and log odds) instead of three. Quick runs: exact -4.64 / -3.78, packed -4.58 / -3.81. `priors.h` went from 654 to 274 kB, the binary is 494 kB.
- **Screens and the start state**: photo statistics made uigraphic files up to 4 % larger. Coefficient contexts now start untrained in screen files. The other contexts and the weights are trained on a04's three synthetic screens.
- **a02**: the penalty for lost coefficient magnitude (PSY_Q) was dropped. Without it: SSIMULACRA2 +0.08 at effort 3, -0.17 at effort 4, PSNR -0.5 to -0.6, Butteraugli -0.3 and 0. The rest stays.
- **a06 extra transform types**: not merged. Effort 4 quick: -2.95 / -2.36 without, -2.90 / -2.83 with, encode x1.45. On uigraphic they lost 0.3 to 0.4 on top of the palette. That is not worth the time and the 8000 contexts.
- **a01 grain**: optional, `-g 0..1`, off by default. Off it changes neither bytes nor pixels. It never helped the metrics. Whether it looks better was not tested here.
- **a07, a08, a09**: not merged, as asked. TOPK 6 from a07's hint is used at effort 4 only.
- `min(32767, ...)` for decoded levels and 64-bit sums for the sign contexts were added against damaged files.

## Tests
- `check_builds.sh`: 16 files, 12 x86-64 builds (gcc and clang, -O0 to -O3, -march=native, -ffast-math): identical pixels. Also a decoder compiled with -mgeneral-regs-only, which makes any floating point use a compile error.
- ARM: aarch64 builds (-O0, -O3, -O3 -ffast-math, and without floating point registers) run in qemu: identical pixels. Not run on real hardware, no ARM timing, only gcc.
- `check_robust.py`: 312 round trips from 1x1 to 257x100 with odd sizes, noise and flat pictures, photo and forced screen mode, all efforts, with and without grain, in a build with address and undefined behaviour sanitizers. 600 damaged files in the same build: no reports, no hangs, slowest 1.2 s.
- Not tested: 32-bit and big endian machines, compilers other than gcc and clang.

## Weak points
- Encoding is slow: 11 s for 3.4 MP at default, one thread. Decoding cannot use threads, there are no tiles.
- Fine texture is still soft at low quality. a02 helps a little, and no better proof than metrics exists.
- Effort 4 costs 1.9 to 3.6 times the default on photos, for about 1 % smaller files.
- Screen numbers rest on one real graphic and synthetic pages.
- A tiny damaged file can claim up to 400 million samples. The decoder then allocates several GB before it notices. A 20000 x 20000 claim took 1.9 s. Programs should set their own limit.
- No alpha, colour profile, high bit depth or progressive display. The chunk area has room for metadata.
- The release binary is built with -march=native and only runs on similar processors.

## Suspected patents (not a legal judgement)
Palette and block copy (HEVC-SCC, VVC, AV1), angular prediction with edge blending and 4:1 blocks (VVC), chroma from luma (AV1, VVC), sign contexts from decoded levels, grain synthesis (AV1 has another method). None of this has been reviewed. It should be before release.
