# Emotion features for fake news and hate speech detection: code and results

Reproduces the paper "Do Weak, Frozen, Out-of-Domain Emotion Features Help Linear English Fake News and Hate Speech Classifiers? A Pilot Study with Matched and Positive Controls".

## Data (public; download into `data/`)
| File in `data/` | Source |
|---|---|
| `isear.csv` (pipe-separated, columns `Field1`, `SIT`) | ISEAR (Scherer & Wallbott); the copy used is the `isear.csv` in github.com/sinmaniphel/py_isear_dataset |
| `hate.csv` | `labeled_data.csv` of Davidson et al., github.com/t-davidson/hate-speech-and-offensive-language (rename to `hate.csv`) |
| `pf_fake.csv`, `pf_real.csv` | `politifact_fake.csv`, `politifact_real.csv` of FakeNewsNet, github.com/KaiDMML/FakeNewsNet/tree/master/dataset |
| `gossipcop_fake.csv`, `gossipcop_real.csv` | same FakeNewsNet folder (GossipCop headlines) |

Expected counts after `prep.py`: ISEAR 7,666 (1,505 sampled), hate 1,500 (750/750), fake 979 (427 fake / 552 real). After `prep2.py`: `hate_off.csv` and `hate_nei.csv` (750/750 each), `gossip.csv` (750/750) and `hate_all.csv` (1,430/1,430).

## Run
`pip install -r requirements.txt` then `./run_all.sh` (about 20 minutes on 2 CPU cores).
`prep.py` writes `emotion.csv`, `hate.csv`, `fake.csv` into the working folder; the raw Davidson file stays in `data/`.
Keep `OMP_NUM_THREADS=1`: the gradient-boosting second stage is very slow under thread oversubscription.

## Scripts
`exp.py`, `exp2.py`, `lc.py`: the original pilot analyses (the naive comparison; unchanged). `exp5.py`: macro-F1, ROC-AUC, log-loss and Brier score on five tasks, with a cross-fitted second stage (`CLEAN=1` drops ISEAR placeholder rows). `exp7.py`: positive control with a synthetic feature of known strength, independent of or correlated with the text score. `exp8.py`: stacks built on pretrained static word vectors (spaCy `en_core_web_md`). `exp9.py`: stacks built on mean-pooled states of a frozen RoBERTa-base encoder (spaCy `en_core_web_trf`; it applies a one-line shim if the installed PyTorch lacks `torch.jit.script`). `exp10.py`: frequency-matched pseudo-lexicon control for the dense-only stacks (uses the transformer features cached by `exp9.py`). `prep2.py`: builds the four extra tasks (gossip, hate_off, hate_nei, hate_all). `exp3.py`: matched score-only control, NRC lexicon, standardised and boosted second stages, corrected resampled t-test, CIs, TOST. `lc2.py`: low-data with controls. `mask2.py`: emotion-word masking against frequency-matched random words, with direct paired tests (`mask.py`: earlier random-token version, not used in the paper). `prof.py`: tested profiles, detector confidence, duplicates. `make_report.py`: all tables, figures and number macros for the paper.

## Notes
- Environment of the reported run: Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, NRCLex 4.1.0. spaCy 3.8 with `en_core_web_md` and `en_core_web_trf` 3.8.0, PyTorch 2.16. Seeds: outer folds 42, inner split and sampling 0, positive-control draws 1000-1019.
- `results/extended_metrics.csv`, `results/positive_control.csv`, `results/embedding_stacks.csv`, `results/full_grid.csv`: all comparisons as tables.
- Folds: `RepeatedStratifiedKFold(5, 5, random_state=42)`, identical for all models.
- NRC features use the word list shipped with the `nrclex` package (6,468 words).
- `results/` holds the JSON outputs used in the paper.

## Licence
MIT (see `LICENSE`). Please deposit this folder in a public repository (e.g. GitHub or Zenodo) before camera-ready and insert its URL in the paper.
