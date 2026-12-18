# thermalization-d56

Repository: https://github.com/deeptell-inc/thermalization-d56

Code and stored results for the paper

> H. Wakaura, *Undecidability of quantum thermalization with local dimension 56*.

The paper gives two explicit sets of two-site rules for a translation-invariant, nearest-neighbor
Hamiltonian `H = U + U†` on a ring: one with local dimension 54 (373 rules), for which relaxation is
undecidable, and one with local dimension 56 (397 rules), for which thermalization is undecidable.
This repository contains the code that builds both rule sets, the checks reported in the paper, their
stored output, and the script that regenerates every number, table and figure of the paper.

## What is here

| path | content |
|---|---|
| `ruleset.py` | the two rule sets: `build()` (54 levels) and `build(turns=True)` (56 levels) |
| `tagsys.py` | reader of Morita's description file, cyclic tag systems, test configurations |
| `check_decoding.py` | checks of the decoder, the failure bound, the universal machine and the interference bound (54 levels) |
| `check_thermal.py` | checks of the 56-level rule set: structure, runs with turns, agreement of the decoding with the 54-level set |
| `exact_diag.py` | exact diagonalization on the orbits, with an independent implementation of the two-site action |
| `tests/` | quick pytest checks of the two rule sets |
| `scripts/fetch_morita_table.py` | fetches Morita's description file of the universal machine (see below) |
| `scripts/reproduce_paper.sh` | reruns all checks and rebuilds the assets of the paper |
| `paper/logs/` | stored output of the checks |
| `paper/make_assets.py` | builds `numbers.tex`, `rules.tex`, `runs.tex` and `fig1.pdf`–`fig3.pdf` from the rule sets and the logs |

The manuscript itself is not included.

## Requirements

Python 3.9 or later with `numpy`, `scipy`, `numba`, `matplotlib` and `pytest`, and `pymupdf` for the fetch script:

```bash
pip install -r requirements.txt
```

## Morita's universal machine

The rule sets contain the 10-state, 8-symbol universal reversible Turing machine of K. Morita. Its
transition table is not redistributed here. It is read from Morita's description file `urtm10-8.txt`,
an attachment of the PDF of K. Morita, *Constructing small universal reversible Turing machines*
(Hiroshima University Institutional Repository, record 2000034,
https://hiroshima.repo.nii.ac.jp/records/2000034). Fetch it once (about 19 MB):

```bash
python scripts/fetch_morita_table.py
```

The script accepts the PDF and the extracted file only if their SHA-256 values equal the recorded
ones, and writes `data/urtm10-8.txt`. If you already have the PDF, pass its path as an argument.
Everything else in this repository needs this file.

## Use

Quick checks of the two rule sets (a few seconds):

```bash
python -m pytest
```

All checks of the paper and its assets (about 13 minutes, most of it in `check_decoding.py`):

```bash
sh scripts/reproduce_paper.sh
```

The script overwrites `paper/logs/*.log`, `paper/*.tex` and `paper/fig*.pdf`. All random numbers are
seeded, so that the logs and the `.tex` files are reproduced exactly; `git diff` should then show no
change in them.

The printed rule table of the paper (all phases except the universal machine):

```bash
python ruleset.py table turns
```

## Labels in the logs

`paper/logs/proof_check.log` labels its lines by lemma. Lemmas 1 to 3 are those of the paper
(decoder, failure bound, universal machine); the lines labeled `lemma 4` belong to Lemma 6 of the
paper (halting inputs, 54-level table).

## License

MIT, see `LICENSE`. Morita's description file is not covered: it is fetched from its original source.
