"""Pretrained-embedding baseline. Text model = logistic regression on mean pretrained word vectors (spaCy en_core_web_md, 300-d static vectors,
frozen, no fine-tuning). Two stacks per task: (a) embedding score alone, (b) TF-IDF score + embedding score. Each is compared with its own
score-only control (same learner, no emotion) when ISEAR-1.5k probabilities or NRC shares are added. Same folds, metrics and corrected test."""
import sys, json, numpy as np, pandas as pd, spacy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
nlp = spacy.load('en_core_web_md', disable=['tok2vec', 'tagger', 'parser', 'ner', 'attribute_ruler', 'lemmatizer', 'senter'])
V = np.vstack([doc.vector for doc in nlp.pipe(list(X), batch_size=256)])
E = pd.read_csv('emotion.csv')
P = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label).predict_proba(X); N = nrc_features(X)
SRC = {'none': None, 'isear_small': P, 'nrc': N}
emb = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))

F = {}
def rec(k, yt, p, pred):
    for m, v in (('f1', f1_score(yt, pred, average='macro')), ('auc', roc_auc_score(yt, p)), ('ll', log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)))):
        F.setdefault(f'{k}|{m}', []).append(float(v))

for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te]); yt, ye = y[tr], y[te]
    o1 = np.zeros(len(tr)); o2 = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xt, yt):
        o1[b] = LogisticRegression(C=3, max_iter=2000).fit(Xt[a], yt[a]).decision_function(Xt[b]); o2[b] = emb().fit(V[tr][a], yt[a]).decision_function(V[tr][b])
    m1 = LogisticRegression(C=3, max_iter=2000).fit(Xt, yt); m2 = emb().fit(V[tr], yt)
    s1, s2 = m1.decision_function(Xe), m2.decision_function(V[te])
    rec('emb_text', ye, m2.predict_proba(V[te])[:, 1], (s2 > 0).astype(int))
    for stack, (Otr, Ote) in {'emb': (o2[:, None], s2[:, None]), 'both': (np.c_[o1, o2], np.c_[s1, s2])}.items():
        for cfg in ['raw_C1', 'std_C1']:
            for name, Pm in SRC.items():
                Ftr = Otr if Pm is None else np.c_[Otr, Pm[tr]]; Fte = Ote if Pm is None else np.c_[Ote, Pm[te]]
                m = stage(cfg).fit(Ftr, yt); rec(f'{stack}|{cfg}|{name}', ye, m.predict_proba(Fte)[:, 1], m.predict(Fte))

out = {'task': task, 'means': {k: [float(np.mean(v)), float(np.std(v))] for k, v in F.items()}, 'cmp': {}}
for stack in ['emb', 'both']:
    for cfg in ['raw_C1', 'std_C1']:
        for name in ['isear_small', 'nrc']:
            for m in ('f1', 'auc', 'll'):
                out['cmp'][f'{stack}|{cfg}|{name}_vs_scoreonly|{m}'] = paired_stats(np.array(F[f'{stack}|{cfg}|{name}|{m}']) - np.array(F[f'{stack}|{cfg}|none|{m}']), 0.25)
json.dump(out, open(f'exp8_{task}.json', 'w'), indent=1)
print(task, 'done', {k: round(v[0], 4) for k, v in out['means'].items() if k in ('emb_text|f1', 'emb_text|auc', 'emb|raw_C1|none|f1', 'both|raw_C1|none|f1', 'both|raw_C1|none|auc')})
