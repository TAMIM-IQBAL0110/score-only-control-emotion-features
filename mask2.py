"""Redundancy test. Emotion-lexicon words are removed from the text classifier's INPUT; the emotion
features are still computed from the ORIGINAL text. If emotion features are redundant with emotion
words already in the text, giving them back should help more once those words are masked.
A random-masking control removes the same number of other words."""
import sys, re, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from common import *

task = sys.argv[1]
d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
E = pd.read_csv('emotion.csv'); det = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
P = det.predict_proba(X); N = nrc_features(X)
PLUTCHIK = {'anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust'}
mask_words = {w for w, c in lexicon().items() if set(c) & PLUTCHIK}
rng = np.random.RandomState(3)
WORD = re.compile(r"[A-Za-z']+$")

from collections import Counter
TOK = re.compile(r"[A-Za-z']+")
cnt = Counter(w.lower() for t in X for w in TOK.findall(t))
emo_types = [w for w in cnt if w in mask_words]
pool = {}
for w, c in cnt.items():
    if w not in mask_words: pool.setdefault(c, []).append(w)
for c in pool: pool[c].sort(); rng.shuffle(pool[c])
rand_types = set()
for w in sorted(emo_types, key=lambda w: -cnt[w]):          # most frequent emotion words first
    for c in sorted((c for c in pool if pool[c]), key=lambda c: abs(np.log(c) - np.log(cnt[w]))):
        rand_types.add(pool[c].pop()); break
print('emotion types', len(emo_types), 'matched random types', len(rand_types),
      'token share emo %.4f rand %.4f' % (sum(cnt[w] for w in emo_types) / sum(cnt.values()), sum(cnt[w] for w in rand_types) / sum(cnt.values())))

def masked(t, mode):
    toks = re.findall(r"[A-Za-z']+|[^A-Za-z']+", t)
    drop_set = mask_words if mode == 'emo' else rand_types
    kept = [tk for tk in toks if not (WORD.match(tk) and tk.lower() in drop_set)]
    nw = sum(1 for tk in toks if WORD.match(tk)); nd = sum(1 for tk in toks if WORD.match(tk) and tk.lower() in drop_set)
    return ''.join(kept).strip(), nw, nd

COND = {'none': X}
stats_ = {}
for mode in ['emo', 'rand']:
    res = [masked(t, mode) for t in X]; COND[mode] = np.array([r[0] for r in res], dtype=object)
    stats_[mode] = dict(mask_rate=float(sum(r[2] for r in res) / max(sum(r[1] for r in res), 1)), texts_touched=float(np.mean([r[2] > 0 for r in res])))

F = {}
def rec(k, v): F.setdefault(k, []).append(v)
for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
    for cond, XC in COND.items():
        vec = tfidf(); Xt = vec.fit_transform(XC[tr]); Xe = vec.transform(XC[te])
        base = LogisticRegression(C=3, max_iter=2000)
        oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
        base.fit(Xt, y[tr]); s = base.decision_function(Xe)
        rec(f'{cond}|text', f1_score(y[te], (s > 0).astype(int), average='macro'))
        for name, Pm in [('none', None), ('isear_small', P), ('nrc', N)]:
            Ftr = oof[:, None] if Pm is None else np.c_[oof, Pm[tr]]; Fte = s[:, None] if Pm is None else np.c_[s, Pm[te]]
            m = stage('std_C1').fit(Ftr, y[tr]); rec(f'{cond}|{name}', f1_score(y[te], m.predict(Fte), average='macro'))

ratio = 0.25
out = {'task': task, 'mask_stats': stats_, 'means': {k: [float(np.mean(v)), float(np.std(v))] for k, v in F.items()}, 'cmp': {}}
def cmp(name, a, b): out['cmp'][name] = paired_stats(np.array(F[a]) - np.array(F[b]), ratio)
for cond in ['emo', 'rand']:
    cmp(f'drop_text_{cond}', f'{cond}|text', 'none|text')            # how much F1 the masking costs
for cond in ['none', 'emo', 'rand']:
    for name in ['isear_small', 'nrc']:
        cmp(f'{cond}|{name}_vs_scoreonly', f'{cond}|{name}', f'{cond}|none')
# does the emotion gain grow when emotion words are masked? (difference of differences)
for name in ['isear_small', 'nrc']:
    g = lambda c: np.array(F[f'{c}|{name}']) - np.array(F[f'{c}|none'])
    out['cmp'][f'{name}_gain_emo_minus_none'] = paired_stats(g('emo') - g('none'), ratio)
cmp('drop_emo_minus_rand', 'emo|text', 'rand|text')                 # direct paired test: masking emotion words vs matched random words
for name in ['isear_small', 'nrc']:
    g = lambda c: np.array(F[f'{c}|{name}']) - np.array(F[f'{c}|none'])
    out['cmp'][f'{name}_gain_emo_minus_rand'] = paired_stats(g('emo') - g('rand'), ratio)
json.dump({k: [float(x) for x in v] for k, v in F.items()}, open(f'mask2_{task}_folds.json', 'w'))
json.dump(out, open(f'mask2_{task}.json', 'w'), indent=1)
print(task, stats_, {k: round(v[0], 4) for k, v in out['means'].items()})
