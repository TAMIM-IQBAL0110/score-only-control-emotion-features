"""Frequency-matched pseudo-lexicon control for the dense-model result. For each task, every NRC word type that occurs in the corpus is paired with a
non-lexicon type of similar corpus frequency (nearest unused log-frequency, random among ties); the pseudo type inherits the NRC categories, so the 10
'pseudo-NRC' shares have the same category structure and almost the same token share as the real ones but no emotional meaning. Five pseudo-lexicons (seeds).
Stacks: dense text model alone (static vectors 'emb' or frozen transformer 'trf'), raw second stage, C=1. Reports NRC - score-only, pseudo - score-only,
and NRC - pseudo (paired, corrected)."""
import sys, os, re, json, numpy as np, pandas as pd, torch
if not hasattr(torch.jit, 'script'): torch.jit.script = lambda f=None, *a, **k: f
import spacy
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
nlp = spacy.load('en_core_web_md', disable=['tok2vec', 'tagger', 'parser', 'ner', 'attribute_ruler', 'lemmatizer', 'senter'])
VEC = {'emb': np.vstack([doc.vector for doc in nlp.pipe(list(X), batch_size=256)]), 'trf': np.load(f'trf_{task}.npy')}
CLF = {'emb': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000)), 'trf': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))}
N = nrc_features(X); lex = lexicon()
toks = [re.findall(r"[a-z']+", str(t).lower()) for t in X]; cnt = Counter(w for ts in toks for w in ts)
emo_types = sorted((w for w in cnt if w in lex), key=lambda w: -cnt[w])

def pseudo(seed):
    rng = np.random.RandomState(seed); pool = {}
    for w, c in cnt.items():
        if w not in lex: pool.setdefault(c, []).append(w)
    for c in pool: pool[c].sort(); rng.shuffle(pool[c])
    mp = {}
    for w in emo_types:
        for c in sorted((c for c in pool if pool[c]), key=lambda c: abs(np.log(c) - np.log(cnt[w]))):
            mp[pool[c].pop()] = lex[w]; break
    out = np.zeros((len(X), len(NRC_CATS)))
    for i, ts in enumerate(toks):
        for w in ts:
            for c in mp.get(w, ()): out[i, NRC_CATS.index(c)] += 1
        out[i] /= max(len(ts), 1)
    return out, sum(cnt[w] for w in mp) / sum(cnt.values())
PS = [pseudo(s) for s in range(5)]
share_real = sum(cnt[w] for w in emo_types) / sum(cnt.values())
FEATS = {'none': None, 'nrc': N, **{f'pseudo{s}': PS[s][0] for s in range(5)}}

F = {}
def rec(k, yt, p, pred):
    for m, v in (('f1', f1_score(yt, pred, average='macro')), ('auc', roc_auc_score(yt, p)), ('ll', log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)))):
        F.setdefault(f'{k}|{m}', []).append(float(v))

for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    yt, ye = y[tr], y[te]
    for mdl in ('emb', 'trf'):
        V = VEC[mdl]; oof = np.zeros(len(tr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(V[tr], yt):
            oof[b] = CLF[mdl]().fit(V[tr][a], yt[a]).decision_function(V[tr][b])
        s_te = CLF[mdl]().fit(V[tr], yt).decision_function(V[te])
        for name, P in FEATS.items():
            Ftr = oof[:, None] if P is None else np.c_[oof, P[tr]]; Fte = s_te[:, None] if P is None else np.c_[s_te, P[te]]
            m = stage('raw_C1').fit(Ftr, yt); rec(f'{mdl}|{name}', ye, m.predict_proba(Fte)[:, 1], m.predict(Fte))

out = {'task': task, 'token_share_real': share_real, 'token_share_pseudo': float(np.mean([p[1] for p in PS])), 'cmp': {}}
for mdl in ('emb', 'trf'):
    for m in ('f1', 'auc', 'll'):
        base = np.array(F[f'{mdl}|none|{m}']); nrc = np.array(F[f'{mdl}|nrc|{m}']); ps = np.mean([F[f'{mdl}|pseudo{s}|{m}'] for s in range(5)], axis=0)
        out['cmp'][f'{mdl}|nrc_vs_none|{m}'] = paired_stats(nrc - base, 0.25)
        out['cmp'][f'{mdl}|pseudo_vs_none|{m}'] = paired_stats(ps - base, 0.25)
        out['cmp'][f'{mdl}|nrc_vs_pseudo|{m}'] = paired_stats(nrc - ps, 0.25)
json.dump(out, open(f'exp10_{task}.json', 'w'), indent=1)
print(task, 'token share real %.3f pseudo %.3f' % (share_real, out['token_share_pseudo']), {k: round(v['mean'], 4) for k, v in out['cmp'].items() if k.startswith('trf') and k.endswith('auc')})
