"""Positive control with a TEXT-CORRELATED feature. Like exp6, but the informative synthetic feature also carries part of the
text signal: z = sqrt(1-rho^2) * (d*(y-.5) + noise)/sd_z + rho * s, where s is a global out-of-fold text score (standardised, one 5-fold
cross-validated TF-IDF score per example, computed once), so z is correlated with the text classifier's score by about rho and is partly redundant
with it. d is the incremental class separation; the marginal AUC and the correlation with the fold-level text score are reported."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
DS = [0.0, 0.3, 0.5, 0.75, 1.0, 1.5]; RHOS = [0.0, 0.5, 0.8]; SEEDS = 20; SD = 0.1

vec = tfidf(); Xa = vec.fit_transform(X)     # label-free vectoriser fit; only used to build the synthetic feature
s_glob = cross_val_predict(LogisticRegression(C=3, max_iter=2000), Xa, y, cv=StratifiedKFold(5, shuffle=True, random_state=7), method='decision_function')
s_glob = (s_glob - s_glob.mean()) / s_glob.std()

folds = []
for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    v_ = tfidf(); Xt = v_.fit_transform(X[tr]); Xe = v_.transform(X[te]); oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xt, y[tr]):
        oof[b] = LogisticRegression(C=3, max_iter=2000).fit(Xt[a], y[tr][a]).decision_function(Xt[b])
    folds.append((tr, te, oof, LogisticRegression(C=3, max_iter=2000).fit(Xt, y[tr]).decision_function(Xe)))

def run(feat):
    out = {'f1': [], 'auc': [], 'll': []}
    for tr, te, oof, s_te in folds:
        Ftr = oof[:, None] if feat is None else np.c_[oof, feat[tr]]; Fte = s_te[:, None] if feat is None else np.c_[s_te, feat[te]]
        m = stage('raw_C1').fit(Ftr, y[tr]); p = m.predict_proba(Fte)[:, 1]
        out['f1'].append(f1_score(y[te], m.predict(Fte), average='macro')); out['auc'].append(roc_auc_score(y[te], p))
        out['ll'].append(-log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)))
    return {k: np.array(v) for k, v in out.items()}

ctrl = run(None); res = {}
for rho in RHOS:
    for dd in DS:
        rows = {m: [] for m in ctrl}; aucs = []; cors = []
        for seed in range(SEEDS):
            r = np.random.RandomState(1000 + seed)
            lab = dd * (y - 0.5) + r.randn(len(y)); lab = (lab - lab.mean()) / lab.std()
            z = np.sqrt(1 - rho ** 2) * lab + rho * s_glob
            feats = SD * r.randn(len(y), 7); feats[:, 0] = SD * z
            aucs.append(roc_auc_score(y, z)); cors.append(np.corrcoef(z, s_glob)[0, 1])
            res_ = run(feats)
            for m in ctrl: rows[m].append(paired_stats(res_[m] - ctrl[m], 0.25))
        key = f'rho{rho}|d{dd}'
        res[key] = dict(rho=rho, d=dd, marginal_auc=float(np.mean(aucs)), corr_text=float(np.mean(cors)))
        for m, rs in rows.items():
            res[key][m] = dict(gain=float(np.mean([q['mean'] for q in rs])), detect=float(np.mean([(q['p_corr'] < .05) and q['mean'] > 0 for q in rs])),
                               false_alarm=float(np.mean([(q['p_corr'] < .05) and q['mean'] < 0 for q in rs])))
        print(task, key, round(res[key]['marginal_auc'], 3), round(res[key]['corr_text'], 2), {m: (round(res[key][m]['gain'], 4), res[key][m]['detect']) for m in ctrl}, flush=True)
json.dump(res, open(f'exp7_{task}.json', 'w'), indent=1)
