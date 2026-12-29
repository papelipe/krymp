# Krymp: an experimental still-image codec compared with JPEG

All figures come from real files on disk, headers included. Negative percent means smaller files. "Held-out" images were never used for training or tuning.

## Headline (16 held-out Kodak images, reference libjpeg-turbo 4:2:0 with optimised Huffman)

| | mean | median | worst image |
|---|---|---|---|
| BD-rate, SSIMULACRA2 30 to 90 | -53.7 % | -54.0 % | -42.6 % (kodim18) |
| Size at SSIMULACRA2 50 | -55.8 % | -56.5 % | -44.1 % |
| Size at SSIMULACRA2 70 | -49.3 % | -48.4 % | -38.3 % |
| Size at SSIMULACRA2 80 | -47.9 % | -46.9 % | -38.6 % |
| BD-rate, PSNR | -55.4 % | | |
| BD-rate, MS-SSIM | -58.6 % | | |
| BD-rate, Butteraugli 3-norm (never used in tuning) | -50.7 % | -48.0 % | -34.6 % |

"Half the size of JPEG at the same measured quality" is a fair summary. SSIMULACRA2 90 could not be compared on Kodak: JPEG 4:2:0 at quality 95 does not reach it.
The 7 extra held-out images give -60.1 % mean, but one is a synthetic screenshot (-77.9 %). The 8 tuning images give -50.5 % mean and include the worst image overall, kodim13 at -35.6 %.
No image and no quality level was found where our file was larger than JPEG's (31 images, whole common quality range). The smallest gain at any single point was -31.7 % (kodim13, SSIMULACRA2 87).

## Against other codecs (held-out Kodak, mean BD-rate vs libjpeg-turbo)

| Codec | SSIMULACRA2 | PSNR | MS-SSIM | Butteraugli |
|---|---|---|---|---|
| libjpeg-turbo, default Huffman | +6.1 | +13.0 | +30.6 | |
| libjpeg-turbo 4:4:4 | +4.3 | +8.2 | +24.7 | |
| mozjpeg 5.0.0 | -13.6 | -10.4 | -15.5 | |
| jpegli 4:2:0 | -18.9 | -13.2 | -6.5 | -15.0 |
| WebP, method 6 | -20.8 | -37.5 | -23.6 | |
| JPEG XL, effort 7 | -28.4 | -23.6 | -12.6 | -19.3 |
| JPEG XL, effort 9 | -29.6 | -24.4 | -13.2 | |
| AVIF, speed 6, 4:2:0 | -38.3 | -46.0 | -40.0 | -36.9 |
| AVIF, speed 2, tune=iq, 4:4:4 | -44.4 | -52.1 | -41.8 | |
| **Ours** | **-53.7** | **-55.4** | **-58.6** | **-50.7** |

Read the lead over AVIF with care:
- Direct comparison with the strongest AVIF setting: ours is 17 % smaller by SSIMULACRA2 but only 4 % smaller by PSNR.
- AVIF was run at 8 bits. A side check on 4 held-out images shows 10-bit AVIF is another 1 to 5 % better by SSIMULACRA2 and 2 to 9 % better by PSNR. That would remove the PSNR lead.
- Our parameters were tuned directly on SSIMULACRA2. JPEG XL is tuned for other goals, notably higher quality levels, large images and speed.
- Both AVIF settings beat us on the text/graphics image (-85.2 and -80.5 against our -77.9). AV1 has palette and block-copy tools that we lack.
- These are small images (mostly 0.4 megapixel). Only one large image (3.4 megapixels) was tested.

## What it looks like

I inspected crops of the output images.
- Same size, about 0.3 bpp: clear win. JPEG shows blocks, colour banding and ringing. Ours is somewhat soft but clean.
- Same SSIMULACRA2 score, about 70: ours is **visibly softer in fine texture** than JPEG when enlarged. Examples: wood grain in kodim02, hair in kodim18, rocks in kodim21, thin rigging lines in kodim09, and faint grid lines in the screenshot. JPEG keeps more grain but adds noise near edges. The metric calls them equal. Some viewers would prefer the JPEG on such textures, so the visual saving there may be smaller than the number says. Butteraugli agrees in part: it rates our file slightly worse on 3 of the 6 pairs and better on 3.
- No human viewing test was done.

## Research: where the gains in modern codecs come from

Sourced: Google's announcement says jpegli compresses high quality images 35 % more than traditional JPEG codecs, using adaptive quantisation ideas from JPEG XL (https://opensource.googleblog.com/2024/04/introducing-jpegli-new-jpeg-coding-library.html). A Cloudinary guide puts AVIF at roughly 30 to 50 % smaller than JPEG (https://cloudinary.com/guides/image-formats/avif-vs-jpeg). Our own measurement of jpegli is lower (-19 %), over a wider quality range than that claim. The two pages were read through search summaries, not in full.

General knowledge, not looked up: HEVC, VVC and AV1 intra coding gain most from variable block sizes, directional prediction and adaptive arithmetic coding, then from rate-distortion optimised quantisation, chroma-from-luma, and loop filters. JPEG XL uses variable DCT sizes, XYB colour, adaptive quantisation and ANS coding with context modelling, without directional prediction in its lossy mode. WebP is VP8 intra: 4x4 and 16x16 prediction, 4:2:0 only. Learned codecs can go further but were out of scope.

## Codec design

C++17, about 1000 lines plus a generated table, no external libraries (`src/krymp.cpp`, `src/filters.h`, `src/priors.h`).
- 10-bit YCbCr, 4:4:4. Blocks 4x4 to 64x64 by quadtree, plus 2:1 rectangles.
- Prediction: planar, DC, 65 directions. Chroma can also be predicted from luma.
- Transforms: float DCT up to 64 and DST-VII up to 32, chosen per direction.
- Frequency weighting whose slope depends on the quality setting. Step size varies per 32x32 area by local activity.
- Entropy coding: binary arithmetic coder. Each coefficient decision mixes six adaptive context models with an online-trained logistic mixer. Initial states were trained on the 8 tuning images and are compiled into both programs.
- Encoder: full rate-distortion search over partition, mode, transform and coefficient levels.
- Deblocking filter with encoder-chosen strength.

File: 2-byte magic, width and height as varints, 1 quality byte, one arithmetic-coded stream.

## Ablation (8 tuning images, BD-rate vs libjpeg-turbo)

Built up step by step:

| Step | SSIMULACRA2 | PSNR |
|---|---|---|
| 8x8 DCT, DC prediction, adaptive arithmetic coding | -9.4 | -35.6 |
| + variable and rectangular blocks | -20.9 | -43.8 |
| + directional and planar prediction | -29.8 | -50.8 |
| + DST and chroma-from-luma | -31.7 | -52.5 |
| + RDO quantisation | -35.4 | -53.6 |
| + context mixing and trained priors | -36.5 | -54.4 |
| + deblocking | -37.0 | -55.1 |
| + frequency weighting and adaptive quantisation (full) | -50.5 | -49.7 |

The last step is perceptual tuning. It gives 13.5 points on SSIMULACRA2 and **costs** 5.4 points on PSNR. It is also the reason for the softer texture described above.

Remove one tool from the full codec (full = -50.5): fixed 8x8 blocks -45.2, DC-only prediction -43.9, no directions -46.2, near-flat weighting -41.7, no RDO quantisation -48.6, no DST -49.0, no adaptive quantisation -49.1, no rectangles -49.3, no trained priors -50.0, max block 16x16 -50.1, no mixing -50.1, no chroma-from-luma -50.3, no deblocking -50.5. The last few are worth under 1 point each.

Tried and dropped:
- Trellis-coded quantisation (4 states, as in VVC): about 0.4 % gain for 1.4 to 1.8 times the encode time. Code kept in `tcq_trial/`.
- Directional post filter (CDEF style): 0.3 points worse by SSIMULACRA2, slightly better PSNR. The code is present but switched off.
- Finer quantiser areas (16x16), brightness-dependent steps, more context models: no useful gain.
- XYB colour was not tried.

## Speed (single thread, no other load, results/timing.json)

| | encode, 0.4 MP | decode, 0.4 MP | encode, 3.4 MP | decode, 3.4 MP |
|---|---|---|---|---|
| libjpeg-turbo | 0.003 s | 0.003 s | 0.02 s | 0.02 s |
| AVIF speed 6 | 0.24 to 0.62 s | 0.007 s | 2.1 s | 0.03 s |
| AVIF speed 2, tune=iq | 8.6 to 11 s | 0.01 s | 70 s | 0.04 s |
| JPEG XL effort 7 | 0.14 s | 0.01 s | 1.3 s | 0.08 s |
| Ours | 2.2 to 5.0 s | 0.04 to 0.06 s | 20 s | 0.29 s |

Encoding is roughly 1000 times slower than JPEG, decoding roughly 15 times. Times for ours, mozjpeg and jpegli include process start and file access.

## Method and overfit control

- Tuning images: kodim01, 04, 07, 10, 13, 16, 19, 22 (every third, fixed in advance). About 70 parameter runs were made on them. Source and binary were frozen (`results/frozen_sha256.txt`) before our codec was run on the held-out images, and not changed afterwards.
- Before the freeze, the only held-out image our codec touched was chelsea, once, as input for a round-trip and robustness test (no scores were read).
- Remaining risk: Kodak images share one origin (scanned film), so held-out Kodak images resemble the tuning ones. Tuning targeted one metric.
- SSIMULACRA2 is the original C++ tool from the jpegli repository. An independent Python version agreed within 0.7 points. PSNR is on RGB. MS-SSIM is our implementation on luma. Identity gives 100 / 1.0, a constant offset of 10 gives 28.13 dB as expected.
- BD-rate uses monotone cubic interpolation of log size over quality. Sweeps cover more than 0.2 to 2 bpp.
- For every one of the 372 benchmark encodes, a separate decoder process reproduced the encoder's reconstruction byte for byte. A generic x86-64 clang build decoded test files identically. Sizes from 1x1 upwards were tested. 80 corrupted files gave no memory errors.

## Limitations

- Experimental format: no alpha, no metadata or colour profiles, no HDR, no progressive decoding, no browser support, no tiles or threads.
- The inverse transform uses floating point. Results matched on x86-64 only; other processors are untested.
- No patent review was done. Several ideas are close to those in HEVC, VVC and AV1.

## Before/after images

`before_after/manifest.json` has bytes, bpp and metrics per file. Selection rule: worst held-out Kodak image (kodim18), the two nearest the median (kodim02, kodim21), the best (kodim09), plus coffee (product-like) and uigraphic (text), the last two chosen for their content. The rule was written after the per-image results were known, but the Kodak picks follow mechanically from it. Same-quality pairs match SSIMULACRA2 near 70. Same-size pairs use about 0.30 bpp, with ours never larger than the JPEG.

## Image sources

| Images | Source | Licence |
|---|---|---|
| kodim01 to 24 | github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite (dd2e110) | The repository states none. Widely described as free to use, but **not verified here**. Check before publishing. |
| coffee, chelsea | scikit-image 0.26.0 package | CC0 (Rachel Michetti; Stefan van der Walt) |
| ria, macan, bliznaca | github.com/libjxl/testdata, wesaturate folder (73695d3) | CC0 |
| flower | github.com/libjxl/testdata | CC BY 4.0, attribution needed |
| uigraphic | drawn by `src/make_ui.py` | our own |

All 24 Kodak files are RGB PNG at 768x512 or 512x768. Embedded colour profiles were dropped and pixels treated as sRGB for all codecs.

## Reproduce

Run from the `codec` folder.

```
uv venv venv && uv pip install --python venv/bin/python numpy pillow scipy imagecodecs ssimulacra2 cmake ninja
git clone --depth 1 https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite data/kodak_repo
git clone --depth 1 https://github.com/libjxl/testdata data/libjxl_testdata
mkdir -p data/skimg && (cd data/skimg && pip download --no-deps --only-binary :all: scikit-image -d . && unzip -oq *.whl 'skimage/data/*')
git clone --depth 1 https://github.com/google/jpegli ext/jpegli
git clone --depth 1 https://github.com/mozilla/mozjpeg ext/mozjpeg
(cd ext/jpegli && git submodule update --init --depth 1 third_party/{highway,lcms,libpng,zlib,sjpeg,skcms,libjpeg-turbo,googletest})
cp src/metric_patch/* ext/jpegli/tools/
cmake -S ext/jpegli -B ext/jpegli/build -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/venv/bin/ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DJPEGXL_ENABLE_DEVTOOLS=ON -DJPEGLI_ENABLE_DEVTOOLS=ON -DCMAKE_CXX_FLAGS=-march=native && venv/bin/ninja -C ext/jpegli/build
cmake -S ext/mozjpeg -B ext/mozjpeg/build -DCMAKE_BUILD_TYPE=Release -DPNG_SUPPORTED=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_C_FLAGS=-fPIC && make -C ext/mozjpeg/build -j4
venv/bin/python -I src/prep.py $PWD && venv/bin/python -I src/make_ui.py $PWD
sh src/build.sh -o krymp src/krymp.cpp && sh src/build.sh -DTUNE -o krymp_tune src/krymp.cpp
venv/bin/python src/run_krymp.py; venv/bin/python src/baselines.py; venv/bin/python src/ablation.py
venv/bin/python src/timing.py; venv/bin/python src/butter.py; venv/bin/python src/avif10.py
venv/bin/python src/before_after.py; venv/bin/python src/summary.py
```

Single files: `./krymp enc in.ppm out.krymp -q 52` (0 best, 127 smallest) and `./krymp dec out.krymp out.ppm`. `src/train.py` regenerates the priors from the tuning images; `src/tune.py` runs one tuning experiment. `src/before_after.py` does not write the Butteraugli values in the manifest; those were added afterwards with `butteraugli_main`.

## Name

The codec was called NIC while it was developed and measured, and was renamed to Krymp afterwards. The bitstream is unchanged. `frozen_sha256.txt` refers to the source and binary before the rename.
