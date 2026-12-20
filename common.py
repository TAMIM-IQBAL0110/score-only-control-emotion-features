"""Shared helpers for the extended experiments."""
import re, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings('ignore')
EMO = ['anger', 'disgust', 'fear', 'guilt', 'joy', 'sadness', 'shame']
NRC_CATS = ['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust', 'positive', 'negative']
import os, nrclex
NRC_PATH = os.path.join(os.path.dirname(nrclex.__file__), 'data', 'nrc_en.json')
DELTA = 0.01  # pre-specified equivalence margin: one macro-F1 point


def tfidf():
    return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True))


def clean_isear(s):
    s = re.sub(r'http\S+', ' ', str(s)); return re.sub(r'\s+', ' ', s.replace('á', '')).strip()


def load_isear_full():
    raw = pd.read_csv('data/isear.csv', sep='|', usecols=['Field1', 'SIT'], on_bad_lines='skip').dropna()
    raw.columns = ['label', 'text']; raw = raw[raw.label.isin(EMO)]; raw['text'] = raw.text.map(clean_isear)
    return raw


_LEX = None
def lexicon():
    global _LEX
    if _LEX is None:
        _LEX = json.load(open(NRC_PATH))
    return _LEX


def nrc_features(texts):
    """Share of tokens associated with each NRC EmoLex category (10 features)."""
    lex = lexicon(); out = np.zeros((len(texts), len(NRC_CATS)))
    for i, t in enumerate(texts):
        toks = re.findall(r"[a-z']+", str(t).lower())
        n = max(len(toks), 1)
        for w in toks:
            for c in lex.get(w, ()):
                out[i, NRC_CATS.index(c)] += 1
        out[i] /= n
    return out


def stage(kind):
    """Second-stage learner. kind in raw_C1, std_C1, std_C10, hgb."""
    if kind == 'raw_C1': return LogisticRegression(C=1, max_iter=2000)
    if kind == 'std_C1': return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    if kind == 'std_C10': return make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=2000))
    if kind == 'hgb': return HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05,
                                                            l2_regularization=1.0, random_state=0)
    raise ValueError(kind)


def paired_stats(diff, ratio, delta=DELTA):
    """Paired comparison over J resampled estimates.
    Nadeau-Bengio corrected resampled t-test (variance inflated by 1/J + n_test/n_train),
    95% CI, TOST equivalence p-value for |mean| < delta, and the uncorrected Wilcoxon p."""
    diff = np.asarray(diff, float); J = len(diff); m = diff.mean(); s2 = diff.var(ddof=1)
    se = max(np.sqrt((1 / J + ratio) * s2), 1e-12); df = J - 1
    t = m / se; p = 2 * stats.t.sf(abs(t), df); tc = stats.t.ppf(0.975, df)
    p_tost = max(stats.t.sf((m + delta) / se, df), stats.t.sf((delta - m) / se, df))
    wil = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    return dict(mean=float(m), se=float(se), ci_lo=float(m - tc * se), ci_hi=float(m + tc * se),
                p_corr=float(p), p_tost=float(p_tost), p_wilcoxon=wil, J=J)


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0; m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1.0)
    return adj
