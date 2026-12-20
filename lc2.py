"""Low-data experiment with matched controls (same seeds and splits as lc.py)."""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from common import *

task = sys.argv[1]
E = pd.read_csv('emotion.csv'); det = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
P = det.predict_proba(X); N = nrc_features(X)
out = {}
for frac in [0.05, 0.1, 0.2, 0.5]:
    F = {}
    def rec(k, v): F.setdefault(k, []).append(v)
    rng = np.random.RandomState(7)
    for seed in range(20):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
        tr = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)[0]
        vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te])
        base = LogisticRegression(C=3, max_iter=2000)
        oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(3, shuffle=True, random_state=0), method='decision_function')
        base.fit(Xt, y[tr]); s = base.decision_function(Xe)
        rec('text', f1_score(y[te], (s > 0).astype(int), average='macro'))
        def run(key, cfg, Ftr, Fte):
            m = stage(cfg).fit(Ftr, y[tr]); rec(key, f1_score(y[te], m.predict(Fte), average='macro'))
        for cfg in ['raw_C1', 'std_C1']:
            run(f'{cfg}|none', cfg, oof[:, None], s[:, None])
            run(f'{cfg}|isear_small', cfg, np.c_[oof, P[tr]], np.c_[s, P[te]])
            run(f'{cfg}|nrc', cfg, np.c_[oof, N[tr]], np.c_[s, N[te]])
            run(f'{cfg}|shuffled', cfg, np.c_[oof, P[tr][rng.permutation(len(tr))]], np.c_[s, P[te][rng.permutation(len(te))]])
    ratio = 0.3 / (0.7 * frac); n_train = len(tr)
    r = {'n_train': int(n_train), 'ratio': ratio, 'means': {k: float(np.mean(v)) for k, v in F.items()}, 'cmp': {}}
    def cmp(name, a, b): r['cmp'][name] = paired_stats(np.array(F[a]) - np.array(F[b]), ratio)
    cmp('score_only_vs_text', 'raw_C1|none', 'text')
    cmp('orig_vs_text', 'raw_C1|isear_small', 'text')
    for cfg in ['raw_C1', 'std_C1']:
        cmp(f'{cfg}|isear_vs_scoreonly', f'{cfg}|isear_small', f'{cfg}|none')
        cmp(f'{cfg}|nrc_vs_scoreonly', f'{cfg}|nrc', f'{cfg}|none')
        cmp(f'{cfg}|shuffled_vs_scoreonly', f'{cfg}|shuffled', f'{cfg}|none')
    out[str(frac)] = r
    c = r['cmp']
    print(task, frac, n_train, 'text %.3f score-only %.3f +emo %.3f shuf %.3f | orig-vs-text %+.3f (pcorr %.3f) | emo-vs-scoreonly %+.3f (pcorr %.3f)' % (
        r['means']['text'], r['means']['raw_C1|none'], r['means']['raw_C1|isear_small'], r['means']['raw_C1|shuffled'],
        c['orig_vs_text']['mean'], c['orig_vs_text']['p_corr'], c['raw_C1|isear_vs_scoreonly']['mean'], c['raw_C1|isear_vs_scoreonly']['p_corr']), flush=True)
json.dump(out, open(f'lc2_{task}.json', 'w'), indent=1)
