#!/usr/bin/env bash
# Reproduces every number, table and figure in the paper. Run from this folder.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # avoids thread oversubscription in the boosting runs
python3 prep.py data            # emotion.csv, hate.csv, fake.csv (main tasks)
python3 prep2.py data           # gossip.csv, hate_off.csv, hate_nei.csv, hate_all.csv (extra tasks)
python3 exp.py                  # naive comparison against the thresholded baseline -> results.json
python3 exp2.py                 # stronger detector, concatenation                  -> exp2.json
python3 lc.py                   # naive low-data experiment                         -> lc.json
for t in hate fake; do python3 exp3.py $t; python3 lc2.py $t; python3 mask2.py $t; python3 exp7.py $t; done   # exp7: positive control (incl. text-correlated features)
for t in hate hate_all fake gossip hate_off hate_nei; do python3 exp5.py $t; python3 exp8.py $t; python3 exp9.py $t; python3 exp10.py $t; done   # exp8: static-vector stacks, exp9: frozen-transformer stacks, exp10: pseudo-lexicon control (needs exp9's cached features)          # macro-F1, ROC-AUC, log-loss, Brier, cross-fitting
for t in hate fake; do CLEAN=1 python3 exp5.py $t; done                           # sensitivity: ISEAR placeholder rows removed
python3 prof.py                 # profiles, domain shift, duplicates              -> prof.json, hate_dd.csv, fake_dd.csv
python3 dd_check.py
python3 make_report.py          # writes paper/numbers.tex, paper/tab_*.tex, results/*.csv
cd paper && pdflatex main.tex && pdflatex main.tex
