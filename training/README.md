# Generated tables

`src/tables.h` holds fixed number tables. `gen_tables.py` writes the same file again.

`src/priors.h` holds the trained start state. Run `sh bench/setup.sh` first, then from the top folder:

    P=bench/work/venv/bin/python
    $P bench/fetch.py --dev
    $P training/make_screens.py
    sh src/build.sh -DTUNE -o bench/work/krymp_tune src/krymp.cpp
    $P training/train.py bench/work/krymp_tune
    $P training/train.py bench/work/krymp_tune -s

This takes a few minutes. `make_screens.py` draws three test pages and needs the Inter, DejaVu and serif fonts of a Debian or Ubuntu system.

Training encodes images with the present start state, so a new run gives a slightly different file, not the same bytes. In our check it was within about 1 % of the present one on four photos. **A changed `priors.h` changes the format:** old Krymp files can then no longer be read.
