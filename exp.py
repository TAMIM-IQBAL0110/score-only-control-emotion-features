import numpy as np, pandas as pd, json
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import make_pipeline, make_union

EMO = ['anger', 'disgust', 'fear', 'guilt', 'joy', 'sadness', 'shame']
def tfidf(): return make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                               TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True))
out = {}
# ---- 1. emotion detector on ISEAR subset
E = pd.read_csv('emotion.csv')
Xtr, Xte, ytr, yte = train_test_split(E.text, E.label, test_size=0.2, stratify=E.label, random_state=0)
emo = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000))
emo.fit(Xtr, ytr); p = emo.predict(Xte)
out['emotion'] = dict(n=len(E), train=len(Xtr), test=len(Xte), acc=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average='macro'),
                      per_class=classification_report(yte, p, output_dict=True))
print('EMOTION acc %.3f macroF1 %.3f' % (out['emotion']['acc'], out['emotion']['macro_f1']))
emo_full = make_pipeline(tfidf(), LogisticRegression(C=10, max_iter=2000)).fit(E.text, E.label)
assert list(emo_full.classes_) == EMO

# ---- 2. ablation on each task
def run(name, path):
    d = pd.read_csv(path); X = d.text.values; y = d.label.values
    P = emo_full.predict_proba(X)  # emotion features (7 probs)
    rng = np.random.RandomState(1)
    res = {k: [] for k in ['text', 'text+emotion', 'text+shuffled_emotion', 'emotion_only']}
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    for tr, te in rskf.split(X, y):
        vec = tfidf(); Xt = vec.fit_transform(X[tr]); Xe = vec.transform(X[te])
        base = LogisticRegression(C=3, max_iter=2000)
        oof = cross_val_predict(base, Xt, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=0), method='decision_function')
        base.fit(Xt, y[tr]); s_te = base.decision_function(Xe)
        res['text'].append(f1_score(y[te], (s_te > 0).astype(int), average='macro'))
        def meta(F_tr, F_te):
            m = LogisticRegression(C=1, max_iter=2000).fit(F_tr, y[tr]); return f1_score(y[te], m.predict(F_te), average='macro')
        res['text+emotion'].append(meta(np.c_[oof, P[tr]], np.c_[s_te, P[te]]))
        Ps = P[tr][rng.permutation(len(tr))]; Pt = P[te][rng.permutation(len(te))]
        res['text+shuffled_emotion'].append(meta(np.c_[oof, Ps], np.c_[s_te, Pt]))
        res['emotion_only'].append(meta(P[tr], P[te]))
    r = {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}
    diff = np.array(res['text+emotion']) - np.array(res['text'])
    r['gain'] = float(diff.mean()); r['wilcoxon_p'] = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    d2 = np.array(res['text+emotion']) - np.array(res['text+shuffled_emotion'])
    r['gain_vs_shuffled'] = float(d2.mean()); r['wilcoxon_p_vs_shuffled'] = float(wilcoxon(d2).pvalue)
    # emotion profile by class (mean predicted prob)
    prof = pd.DataFrame(P, columns=EMO).groupby(y).mean().round(3); r['profile'] = prof.to_dict('index')
    r['n'] = len(d); r['pos'] = int(y.sum())
    print(name, {k: (round(v[0], 3), round(v[1], 3)) if isinstance(v, tuple) else v for k, v in r.items() if k != 'profile'})
    print(prof); return r
out['hate'] = run('HATE', 'hate.csv'); out['fake'] = run('FAKE', 'fake.csv')
json.dump(out, open('results.json', 'w'), indent=1, default=float)
