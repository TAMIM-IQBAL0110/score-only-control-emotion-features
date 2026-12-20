import numpy as np, pandas as pd, json
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.pipeline import make_pipeline, make_union
EMO = ['anger','disgust','fear','guilt','joy','sadness','shame']
def tfidf(): return make_union(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True), TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), min_df=2, sublinear_tf=True))
import re
def clean(s):
    s = re.sub(r'http\S+',' ',str(s)); s = re.sub(r'\s+',' ', s.replace('á','')); return s.strip()
raw = pd.read_csv('data/isear.csv', sep='|', usecols=['Field1','SIT'], on_bad_lines='skip').dropna(); raw.columns = ['label','text']
raw = raw[raw.label.isin(EMO)]; raw['text'] = raw.text.map(clean)
small = pd.read_csv('emotion.csv')
out = {}
dets = {}
for name, D in [('small', small), ('full', raw)]:
    tr, te = train_test_split(D, test_size=0.2, stratify=D.label, random_state=0)
    m = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(tr.text, tr.label); p = m.predict(te.text)
    out[f'emo_{name}'] = dict(n=len(D), acc=accuracy_score(te.label, p), f1=f1_score(te.label, p, average='macro'))
    print('emotion detector', name, len(D), out[f'emo_{name}'])
    dets[name] = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(D.text, D.label)
for task in ['hate', 'fake']:
    d = pd.read_csv(f'{task}.csv'); X = d.text.values; y = d.label.values
    Ps = {k: dets[k].predict_proba(X) for k in dets}
    res = {k: [] for k in ['text','stack_small','stack_full','concat_small_s1','concat_small_s5']}
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y):
        vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te])
        base = LogisticRegression(C=3, max_iter=2000)
        oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
        base.fit(Xt, y[tr]); s_te = base.decision_function(Xe)
        res['text'].append(f1_score(y[te], (s_te>0).astype(int), average='macro'))
        for k in ['small','full']:
            P = Ps[k]; m = LogisticRegression(C=1, max_iter=2000).fit(np.c_[oof, P[tr]], y[tr])
            res[f'stack_{k}'].append(f1_score(y[te], m.predict(np.c_[s_te, P[te]]), average='macro'))
        for sc in [1, 5]:
            P = Ps['small']; m = LogisticRegression(C=3, max_iter=2000).fit(hstack([Xt, csr_matrix(sc*P[tr])]).tocsr(), y[tr])
            res[f'concat_small_s{sc}'].append(f1_score(y[te], m.predict(hstack([Xe, csr_matrix(sc*P[te])]).tocsr()), average='macro'))
    t = np.array(res['text']); out[task] = {}
    for k, v in res.items():
        v = np.array(v); dlt = v - t
        out[task][k] = dict(f1=float(v.mean()), sd=float(v.std()), gain=float(dlt.mean()), p=float(wilcoxon(dlt).pvalue) if k != 'text' and np.any(dlt != 0) else None)
        print(task, k, {a: (round(b, 4) if b is not None else None) for a, b in out[task][k].items()})
    # meta-model coefficients on full data (small detector), emotion probs only effect
    base = LogisticRegression(C=3, max_iter=2000); V = tfidf(); Xa = V.fit_transform(X)
    oof = cross_val_predict(base, Xa, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
    F = np.c_[oof, Ps['small']]; mu, sd = F.mean(0), F.std(0)
    m = LogisticRegression(C=1, max_iter=2000).fit((F-mu)/sd, y)
    out[task]['coef'] = dict(zip(['text_score'] + EMO, [round(float(c), 3) for c in m.coef_[0]])); print(task, 'coef', out[task]['coef'])
json.dump(out, open('exp2.json','w'), indent=1)
