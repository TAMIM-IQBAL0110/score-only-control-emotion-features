"""Threshold-free and probabilistic metrics (ROC-AUC, log-loss, Brier) next to macro-F1, on the same 5x5 folds,
for the main tasks (hate, fake) and three extra tasks (gossip, hate_off, hate_nei).
Also a cross-fitted variant that removes the stacking mismatch: the second stage is applied to the AVERAGE
score of the five inner-fold first-stage models (each fitted on 80% of the training data, like the
out-of-fold scores the second stage was trained on) instead of to the score of a model refitted on all of it."""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, log_loss, brier_score_loss
from sklearn.pipeline import make_pipeline
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
import os, re
E = pd.read_csv('emotion.csv'); iseal = load_isear_full()
CLEAN = os.environ.get('CLEAN') == '1'      # sensitivity: drop ISEAR placeholder rows ("[ No response.]") from detector training
if CLEAN:
    ph = lambda df: df.text.map(lambda t: bool(re.match(r'^\[?\s*no response', t, re.I)))
    E, iseal = E[~ph(E)], iseal[~ph(iseal)]
det_small = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
det_full = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(iseal.text, iseal.label)
P_small, P_full, P_nrc = det_small.predict_proba(X), det_full.predict_proba(X), nrc_features(X)
SRC = {'none': None, 'isear_small': P_small, 'isear_full': P_full, 'nrc': P_nrc, 'isear_small+nrc': np.c_[P_small, P_nrc]}
if task in ('hate', 'fake'):   # ISEAR-full / combined inputs only needed once; keep all for the main tasks
    pass

F = {}
def rec(k, yt, p, pred):
    for m, v in (('f1', f1_score(yt, pred, average='macro')), ('auc', roc_auc_score(yt, p)),
                 ('ll', log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6))), ('brier', brier_score_loss(yt, p))):
        F.setdefault(f'{k}|{m}', []).append(float(v))

for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te]); yt, ye = y[tr], y[te]
    oof = np.zeros(len(tr)); s_in = np.zeros(len(te))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xt, yt):   # same split as cross_val_predict
        mm = LogisticRegression(C=3, max_iter=2000).fit(Xt[a], yt[a])
        oof[b] = mm.decision_function(Xt[b]); s_in += mm.decision_function(Xe) / 5
    base = LogisticRegression(C=3, max_iter=2000).fit(Xt, yt); s_te = base.decision_function(Xe)
    rec('text', ye, base.predict_proba(Xe)[:, 1], (s_te > 0).astype(int))
    for cfg in ['raw_C1', 'std_C1']:
        for name, P in SRC.items():
            Ftr = oof[:, None] if P is None else np.c_[oof, P[tr]]
            m = stage(cfg).fit(Ftr, yt)
            for tag, s in (('', s_te), ('xfit', s_in)):
                if tag and cfg != 'raw_C1': continue
                if tag and name not in ('none', 'isear_small', 'nrc'): continue
                Fte = s[:, None] if P is None else np.c_[s, P[te]]
                rec(f'{cfg}|{name}' + (f'|{tag}' if tag else ''), ye, m.predict_proba(Fte)[:, 1], m.predict(Fte))

ratio = 0.25
out = {'task': task, 'n': len(y), 'pos_rate': float(y.mean()), 'means': {k: [float(np.mean(v)), float(np.std(v))] for k, v in F.items()}, 'cmp': {}}
def cmp(name, a, b):
    for m in ('f1', 'auc', 'll', 'brier'):
        out['cmp'][f'{name}|{m}'] = paired_stats(np.array(F[f'{a}|{m}']) - np.array(F[f'{b}|{m}']), ratio)
cmp('score_only_vs_text', 'raw_C1|none', 'text')
for cfg in ['raw_C1', 'std_C1']:
    for name in SRC:
        if name != 'none': cmp(f'{cfg}|{name}_vs_scoreonly', f'{cfg}|{name}', f'{cfg}|none')
for name in ('isear_small', 'nrc'):
    cmp(f'xfit|{name}_vs_scoreonly', f'raw_C1|{name}|xfit', 'raw_C1|none|xfit')
cmp('xfit_scoreonly_vs_text', 'raw_C1|none|xfit', 'text')
json.dump(out, open(f'exp5{"c" if CLEAN else ""}_{task}.json', 'w'), indent=1)
json.dump(F, open(f'exp5{"c" if CLEAN else ""}_{task}_folds.json', 'w'))
print(task, 'done', {k: round(v[0], 4) for k, v in out['means'].items() if k.endswith('|f1') and k.split('|')[0] in ('text', 'raw_C1') and k.count('|') <= 2})
