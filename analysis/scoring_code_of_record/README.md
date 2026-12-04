# SYMPHONY v2 scoring code of record

This folder holds the scoring code of record for SYMPHONY v2, jobs 1 to 9. The jobs ran on the LIH cluster beside
the study code at HEAD `464b7b48b5b888ae8d064914a81a084fe9eb70db`.

Code only. It reads PPMI files that are not included; PPMI data are available to qualified researchers under the
PPMI data use agreement.

The scripts read PPMI files that are not included here. This folder holds no data, no run outputs and no
participant-level values. Only `.py`, `.sbatch`, `.sh` and `.md` files were copied, each folder under its original
name.

## Hashes of the scoring scripts

| script | sha256 |
|---|---|
| `r1_rescore/rescore.py` | `978fc1a298f0445608caac1bf12077479bca4dd3319a5d55f87c87196cc2cba2` |
| `r1_rescore2/rescore2.py` | `750f3c2d2a184146555040604eb7848749f6216d482054620108c493074ceacf` |
| `r2_x12/rescore3.py` | `cec48fe19e3780bdf8e7e332091acc66190757559162f0167d2d60d7ce61c50b` |
| `r2_x345/rescore4.py` | `d9d00a62245a511c5f2dca98ebf647b57775f76410f03990ebf6be3f0ffa4b8c` |
| `r2_x6/rescore5.py` | `0738f8ba2dd69b70631e868f671f5ed73c8fd733d00f38224b5ecb6be6cf799f` |
| `r2_x7/rescore7.py` | `3f8030b5cd8b446ef2f9015147ea777dbb6621f426ea6636b261ee82c1129f4f` |
| `r2_x8/rescore8.py` | `94bd94a622f470498881c08bdd46651aef8a942d0ccde28093e7b52ab3c88b10` |
| `r2_x9/rescore9.py` | `a4d5d25213a75515d360bcd88e0bcb79803f8d739c254f4617d378c64c347f43` |

`SHA256SUMS` lists every copied file. Check it from this folder with `shasum -a 256 -c SHA256SUMS`.

One note, `r2_x8/ADDENDUM_X8_2026-12-04.md`, is kept outside this repository. Every other matching file was copied.

These files are kept as run, so they are not linted, typed or tested with the package.
