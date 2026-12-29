# Krymp

![A flower photo shown as blocks, as guesses, as corrections and as the finished picture](docs/images/how-it-works.png)

**Photos 14 % smaller than AVIF and less than half the size of JPEG, at the same measured quality.** Krymp is written from scratch in C++17 with no external libraries. The decoder uses integer arithmetic only, and as WebAssembly it takes 118 kB compressed.

> This is a research prototype. The format can change, and no browser supports it.

## Results

Tested on 30 images that were not used in development. The code was locked before the test.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.png"><img alt="File size when JPEG is 100. Photos: Krymp 46, AVIF 54, JPEG XL 71, WebP 81, jpegli 84. Screenshots: Krymp 15, AVIF 22, WebP 47, JPEG XL 52, jpegli 75." src="docs/images/results-light.png"></picture>

Average size difference between Krymp and AVIF at equal quality, by three metrics:

| Metric | 23 photos | 7 screenshots |
|---|---|---|
| SSIMULACRA2 (main tuning target) | -15 % | -33 % |
| Butteraugli | -14 % | -37 % |
| PSNR | 0 % | -39 % |

AVIF is libaom, 10-bit 4:4:4, at speed 2 for photos and at its slowest speed for screenshots. On the 12 smallest photos AVIF was also run at its slowest speed, and Krymp stayed 14 % ahead. Raw numbers are in [results/sealed_test](results/sealed_test).

**Repeat it yourself:** [bench/README.md](bench/README.md) shows how to rerun the photo test, or test your own images. The web pages in the screenshots cannot be shared, so that part can only be repeated with your own.

## See the difference

Details at three times normal size. The AVIF and JPEG files are never smaller than the Krymp file. The score is SSIMULACRA2, where 100 is identical to the original.

![Crops of a brick building and of interface text as original, Krymp, AVIF and JPEG](docs/images/comparison.png)

The building is the photo with the middle result in the test. The interface graphic is our own and was used in development. It is an extreme case: its JPEG and AVIF files are at the lowest quality setting.

## How it works

```mermaid
flowchart LR
  A[Picture] --> B[Cut into blocks<br>4x4 to 64x64]
  B --> C[Guess from<br>neighbours]
  C --> D[Turn the error<br>into frequencies]
  D --> E[Round]
  E --> F[Predict and<br>pack every bit]
  F --> G[.krymp file]
  B -. text and graphics .-> H[Palette and<br>block copy]
  H --> F
```

1. **Blocks** follow the content, square or up to four times as long as wide.
2. **Guesses** continue what is already drawn, along one of 65 directions or as a smooth surface. Colour can be guessed from brightness.
3. **Corrections** are transformed and rounded. The encoder keeps the choice with the best trade between bytes and visible error.
4. **Every bit** is predicted by up to six small statistics that keep learning inside the file.
5. **Screens** get two extra tools: a palette of exact colours, and copying of shapes that already appeared.

The full description is in [docs/FORMAT.md](docs/FORMAT.md).

## Build and use

    sh src/build.sh -o krymp src/krymp.cpp
    ./krymp enc in.ppm out.krymp -q 52 -e 3
    ./krymp dec out.krymp out.ppm

`-q` is 0 (best quality) to 127 (smallest file). `-e` is effort 0 to 4. `build.sh` uses `-march=native`, so remove that flag for a program that must run on other machines.

Input is 8-bit binary PPM (P6).

Run the tests (needs NumPy and Pillow, which `bench/setup.sh` installs):

    bench/work/venv/bin/python tests/check_robust.py
    PYTHON=$PWD/bench/work/venv/bin/python bash tests/check_builds.sh

## Limits

- **Speed:** on one core, a 1.9 megapixel photo takes 5 to 9 seconds to encode at default effort. Decoding takes 0.1 to 0.2 seconds, about three times as long as 10-bit AVIF.
- **Texture:** grass, stone and wood get softer at low quality.
- **Evidence:** AV2 has not been tested, and no blind test with people has been done.
- **Safety:** the decoder is C++. It has passed 600 damaged files with sanitizers on, but not a long fuzzing run. Do not use it on untrusted files outside a sandbox.
- **Patents:** some tools resemble ones in HEVC, VVC and AV1. No review has been done.
- **Missing:** transparency, colour profiles, HDR and progressive display.

## Contents

- `src/`: encoder, decoder and tables. `docs/FORMAT.md` describes the format, `docs/DEVELOPMENT.md` the decisions and ablations.
- `wasm/`: the WebAssembly decoder for the browser demo.
- `results/sealed_test/`: raw results per codec and image. `krymp3` is the default, `krymp4` is effort 4, `krympold` is the first version. The screenshots are not included.
- `bench/`: downloads the photos, builds the metrics and repeats the test.
- `tests/`: round trips, damaged files and many compilers. `training/`: how the generated tables are made.
- `history/`: the first version with its own report. Its scripts are kept for reference and do not run from here. `metric_patch/` holds files adapted from google/jpegli, under that project's licence.

## Licence

The code is under the [MIT licence](LICENSE), except `bench/metrics/` and `history/first_version_src/metric_patch/`, which follow the licence of google/jpegli.

The photos in `docs/images/` come from Google's [HDR+ Burst Photography Dataset](https://hdrplusdata.org/), CC BY-SA. They are scaled down, compressed and cropped, and those images are shared under the same licence. The coffee cup in `tests/` and `history/` is by Rachel Michetti, CC0.
