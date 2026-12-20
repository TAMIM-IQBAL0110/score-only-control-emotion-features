import numpy as np, pandas as pd, json
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline, make_union
def tfidf(): return make_union(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True), TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), min_df=2, sublinear_tf=True))
E = pd.read_csv('emotion.csv'); emo = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
out = {}
for name in ['hate', 'fake']:
    d = pd.read_csv(f'{name}.csv'); X = d.text.values; y = d.label.values; P = emo.predict_proba(X)
    for frac in [0.05, 0.1, 0.2, 0.5]:
        a, b = [], []
        for seed in range(20):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
            tr = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)[0]
            vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te])
            base = LogisticRegression(C=3, max_iter=2000)
            oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(3, shuffle=True, random_state=0), method='decision_function')
            base.fit(Xt, y[tr]); s = base.decision_function(Xe)
            a.append(f1_score(y[te], (s > 0).astype(int), average='macro'))
            m = LogisticRegression(C=1, max_iter=2000).fit(np.c_[oof, P[tr]], y[tr]); b.append(f1_score(y[te], m.predict(np.c_[s, P[te]]), average='macro'))
        diff = np.array(b) - np.array(a)
        out[f'{name}_{frac}'] = dict(n_train=len(tr), text=float(np.mean(a)), text_emo=float(np.mean(b)), gain=float(diff.mean()), p=float(wilcoxon(diff).pvalue))
        print(name, frac, len(tr), {k: round(v, 3) for k, v in out[f'{name}_{frac}'].items()})
json.dump(out, open('lc.json', 'w'), indent=1)
