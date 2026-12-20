"""Extended main comparison on the same 5x5 folds as the paper.
Adds: score-only matched control, NRC lexicon, combined features, standardised/less-regularised
and non-linear second stages, corrected resampled t-test, CIs and equivalence tests."""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values

# emotion sources (all fixed before the task data are seen; none uses task labels)
E = pd.read_csv('emotion.csv'); iseal = load_isear_full()
det_small = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
det_full = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(iseal.text, iseal.label)
P_small, P_full, P_nrc = det_small.predict_proba(X), det_full.predict_proba(X), nrc_features(X)
SRC = {'none': None, 'isear_small': P_small, 'isear_full': P_full, 'nrc': P_nrc,
       'isear_small+nrc': np.c_[P_small, P_nrc]}
CFGS = ['raw_C1', 'std_C1', 'std_C10', 'hgb']
rng = np.random.RandomState(1)

F = {}
def rec(k, v): F.setdefault(k, []).append(v)

for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te])
    base = LogisticRegression(C=3, max_iter=2000)
    oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
    base.fit(Xt, y[tr]); s_te = base.decision_function(Xe)
    rec('text', f1_score(y[te], (s_te > 0).astype(int), average='macro'))
    for cfg in CFGS:
        for name, P in SRC.items():
            Ftr = oof[:, None] if P is None else np.c_[oof, P[tr]]
            Fte = s_te[:, None] if P is None else np.c_[s_te, P[te]]
            m = stage(cfg).fit(Ftr, y[tr]); rec(f'{cfg}|{name}', f1_score(y[te], m.predict(Fte), average='macro'))
    # shuffled-emotion control (rows of the emotion block permuted independently in train and test)
    for cfg in ['raw_C1', 'std_C1']:
        Ps, Pt = P_small[tr][rng.permutation(len(tr))], P_small[te][rng.permutation(len(te))]
        m = stage(cfg).fit(np.c_[oof, Ps], y[tr]); rec(f'{cfg}|shuffled_isear_small', f1_score(y[te], m.predict(np.c_[s_te, Pt]), average='macro'))
    # stand-alone signal of each emotion source (no text score)
    for name, P in SRC.items():
        if P is not None:
            m = stage('std_C1').fit(P[tr], y[tr]); rec(f'alone|{name}', f1_score(y[te], m.predict(P[te]), average='macro'))

ratio = 0.25  # n_test / n_train for 5-fold CV
out = {'task': task, 'n': len(y), 'means': {k: [float(np.mean(v)), float(np.std(v))] for k, v in F.items()}, 'cmp': {}}
T = np.array(F['text'])
def cmp(name, a, b): out['cmp'][name] = paired_stats(np.array(F[a]) - np.array(F[b]), ratio)
cmp('score_only_vs_text', 'raw_C1|none', 'text')                      # recalibration effect alone
cmp('orig_isear_small_vs_text', 'raw_C1|isear_small', 'text')         # the paper's comparison
for cfg in CFGS:
    for name in SRC:
        if name != 'none': cmp(f'{cfg}|{name}_vs_scoreonly', f'{cfg}|{name}', f'{cfg}|none')
for cfg in ['raw_C1', 'std_C1']:
    cmp(f'{cfg}|real_vs_shuffled', f'{cfg}|isear_small', f'{cfg}|shuffled_isear_small')
json.dump(out, open(f'exp3_{task}.json', 'w'), indent=1)
json.dump({k: [float(x) for x in v] for k, v in F.items()}, open(f'exp3_{task}_folds.json', 'w'))
print(task, 'done', {k: round(v[0], 4) for k, v in out['means'].items() if k in ['text', 'raw_C1|none', 'raw_C1|isear_small']})
