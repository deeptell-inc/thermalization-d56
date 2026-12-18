#!/bin/sh
# Reruns every check of the paper and rebuilds its numbers, tables and figures.  Usage: sh scripts/reproduce_paper.sh
# The first check takes about 12 minutes; the others take about one minute together.
set -e
cd "$(dirname "$0")/.."
python check_decoding.py > paper/logs/proof_check.log
python check_thermal.py  > paper/logs/thermal_check.log
for s in 1 2 3; do python exact_diag.py $s > paper/logs/thermal_exact_$s.log; done
python paper/make_assets.py
