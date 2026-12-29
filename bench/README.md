# Repeat the test

Everything lands in `bench/work`, which git ignores. Needs git, cmake, ninja, a C++ compiler, Python 3.12 or newer, and about 1 GB of disk. On a Mac: `brew install cmake ninja python`.

**See the recorded numbers.** This needs only Python with NumPy and SciPy:

    python3 bench/summary.py

**Measure again.** Setup builds Krymp and the metrics. A small check with two photos takes a few minutes. The full run takes hours, mostly for AVIF.

    sh bench/setup.sh
    bench/work/venv/bin/python bench/fetch.py
    bench/work/venv/bin/python bench/run.py jpeg avif10 krymp3 --only p00,p08
    bench/work/venv/bin/python bench/run.py all
    bench/work/venv/bin/python bench/summary.py bench/work/results
    bench/work/venv/bin/python bench/summary.py bench/work/results --check

**Use your own images.** Point `--images` at a folder with PNG or PPM files and `--out` at a new folder. Names cannot contain `_`.

## What can differ

- `--check` compares every file with the recorded test. The recording was made on x86-64 Linux with GCC. The Krymp decoder gives the same pixels everywhere. The encoder uses floating point to choose, so another processor or compiler can give slightly different file sizes.
- `fetch.py` checks each photo against the image used in the test and warns if it differs.
- **The seven screenshots cannot be repeated exactly.** They show other people's web pages, which change and cannot be shared here. The raw measurements are in `results/sealed_test` as `s0` to `s7`. To test the claim, take your own screenshots and use `--images`.

`images.json` lists the photos. They come from Google's HDR+ Burst Photography Dataset, CC BY-SA. `metrics/` adds a small Butteraugli program to google/jpegli and follows that project's licence. How the images were chosen: a random draw with a fixed seed from the gallery images that development had not used. One photo (`p17`) and one screenshot (`s1`) were left out before any result was known.
