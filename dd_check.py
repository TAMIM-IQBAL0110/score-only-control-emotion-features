"""Main comparison after removing exact and near-duplicate texts (lower-cased alphanumeric key)."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from common import *
E = pd.read_csv('emotion.csv'); det = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
out = {}
for task in ['hate', 'fake']:
    d = pd.read_csv(f'{task}_dd.csv'); X = d.text.values; y = d.label.values; P = det.predict_proba(X); F = {}
    def rec(k, v): F.setdefault(k, []).append(v)
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
        vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te]); base = LogisticRegression(C=3, max_iter=2000)
        oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
        base.fit(Xt, y[tr]); s = base.decision_function(Xe); rec('text', f1_score(y[te], (s > 0).astype(int), average='macro'))
        m = stage('raw_C1').fit(oof[:, None], y[tr]); rec('none', f1_score(y[te], m.predict(s[:, None]), average='macro'))
        m = stage('raw_C1').fit(np.c_[oof, P[tr]], y[tr]); rec('emo', f1_score(y[te], m.predict(np.c_[s, P[te]]), average='macro'))
    out[task] = dict(n=len(y), text=float(np.mean(F['text'])), score_only=float(np.mean(F['none'])), emotion=float(np.mean(F['emo'])),
                     emo_vs_scoreonly=paired_stats(np.array(F['emo']) - np.array(F['none']), 0.25), emo_vs_text=paired_stats(np.array(F['emo']) - np.array(F['text']), 0.25))
    print(task, out[task]['n'], round(out[task]['text'], 4), round(out[task]['score_only'], 4), round(out[task]['emotion'], 4), round(out[task]['emo_vs_scoreonly']['mean'], 4), round(out[task]['emo_vs_scoreonly']['p_corr'], 3))
json.dump(out, open('dd_check.json', 'w'), indent=1)
