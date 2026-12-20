"""Descriptive/diagnostic analyses: tested emotion profiles, hate negative-class composition,
detector confidence and agreement with an independent lexicon (domain-shift evidence), duplicates."""
import re, json, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from common import *

def clean(s):  # identical to prep.py
    s = re.sub(r'http\S+', ' ', str(s)); s = re.sub(r'@\w+', ' ', s)
    s = re.sub(r'\bRT\b', ' ', s); s = s.replace('&amp;', '&')
    return re.sub(r'\s+', ' ', s).strip()

out = {}
E = pd.read_csv('emotion.csv')
det = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
assert list(det.classes_) == EMO

# ---- reconstruct the hate sample with the original three-way class (same code and seeds as prep.py)
h = pd.read_csv('data/hate.csv'); h['text'] = h.tweet.map(clean); h['label'] = (h['class'] == 0).astype(int)
hh = pd.concat([h[h.label == 1].sample(750, random_state=0), h[h.label == 0].sample(750, random_state=0)])
hate = pd.read_csv('hate.csv'); assert (hh.text.values == hate.text.values).all() and (hh.label.values == hate.label.values).all()
hh['cls'] = hh['class'].map({0: 'hate', 1: 'offensive', 2: 'neither'})
out['hate_composition'] = hh.cls.value_counts().to_dict()
fake = pd.read_csv('fake.csv')

# ---- tested profiles: AUC of each emotion probability for the positive class, Mann-Whitney, Holm
P = {'hate': det.predict_proba(hate.text.values), 'fake': det.predict_proba(fake.text.values)}
Y = {'hate': hate.label.values, 'fake': fake.label.values}
prof = {}
for t in ['hate', 'fake']:
    rows = []
    for j, e in enumerate(EMO):
        a, b = P[t][Y[t] == 1, j], P[t][Y[t] == 0, j]
        u = stats.mannwhitneyu(a, b, alternative='two-sided')
        rows.append(dict(emotion=e, mean_pos=float(a.mean()), mean_neg=float(b.mean()), auc=float(u.statistic / (len(a) * len(b))), p=float(u.pvalue)))
    adj = holm([r['p'] for r in rows])
    for r, a_ in zip(rows, adj): r['p_holm'] = float(a_)
    prof[t] = rows
out['profiles'] = prof
# three-way profile for hate
pp = pd.DataFrame(P['hate'], columns=EMO); pp['cls'] = hh.cls.values
out['hate_by_class3'] = pp.groupby('cls').mean().round(3).to_dict('index')
# offensive vs neither vs hate: Kruskal-Wallis on anger and disgust
out['hate_kw'] = {e: float(stats.kruskal(*[pp[pp.cls == c][e] for c in ['hate', 'offensive', 'neither']]).pvalue) for e in ['anger', 'disgust']}

# ---- domain-shift evidence: confidence and agreement with NRC lexicon
isear = load_isear_full()
rawi = pd.read_csv('data/isear.csv', sep='|', usecols=['Field1', 'SIT'], on_bad_lines='skip').dropna(); rawi.columns = ['label', 'text']
rawi = rawi[rawi.label.isin(EMO)]; rawi['text'] = rawi.text.str.replace('á', '', regex=False).map(clean)
held = rawi[~rawi.text.isin(set(E.text))].reset_index(drop=True)      # ISEAR posts never seen by the detector
heldP = det.predict_proba(held.text.values)
out['isear_heldout'] = dict(n=len(held), acc=float((np.array(EMO)[heldP.argmax(1)] == held.label.values).mean()))
corp = {'isear_heldout': (held.text.values, heldP), 'tweets': (hate.text.values, P['hate']), 'headlines': (fake.text.values, P['fake'])}
common = ['anger', 'disgust', 'fear', 'joy', 'sadness']
conf = {}
for name, (txt, Pm) in corp.items():
    N = nrc_features(txt); toks = np.array([len(re.findall(r"[a-z']+", str(t).lower())) for t in txt])
    cors = {}
    for e in common:
        r = stats.spearmanr(Pm[:, EMO.index(e)], N[:, NRC_CATS.index(e)])
        cors[e] = float(r.statistic)
    conf[name] = dict(n=len(txt), mean_max_prob=float(Pm.max(1).mean()), mean_entropy=float((-(Pm * np.log(Pm + 1e-12)).sum(1)).mean()),
                      mean_tokens=float(toks.mean()), lexicon_hit_rate=float((N[:, :8].sum(1) > 0).mean()), spearman_vs_nrc=cors,
                      mean_spearman=float(np.mean(list(cors.values()))))
out['domain'] = conf

# ---- duplicates (exact and near: lower-cased alphanumerics only)
def key(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
dup = {}
for t, df in [('hate', hate), ('fake', fake)]:
    k = df.text.map(key); dup[t] = dict(n=len(df), exact=int(df.text.duplicated().sum()), near=int(k.duplicated().sum()))
    df['key'] = k
    df[~df.key.duplicated()][['text', 'label']].to_csv(f'{t}_dd.csv', index=False)
    # label conflicts among near duplicates
    dup[t]['conflicts'] = int((df.groupby('key').label.nunique() > 1).sum())
out['dups'] = dup
json.dump(out, open('prof.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['hate_composition', 'hate_by_class3', 'hate_kw', 'isear_heldout', 'dups']}, indent=1))
for t in ['hate', 'fake']:
    print(t); print(pd.DataFrame(out['profiles'][t]).round(4).to_string(index=False))
print(pd.DataFrame({k: {a: v[a] for a in ['n', 'mean_max_prob', 'mean_entropy', 'mean_tokens', 'lexicon_hit_rate', 'mean_spearman']} for k, v in conf.items()}).round(3))
print(pd.DataFrame({k: v['spearman_vs_nrc'] for k, v in conf.items()}).round(3))
