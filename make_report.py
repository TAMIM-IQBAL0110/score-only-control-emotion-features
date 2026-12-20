"""Generate all tables (LaTeX fragments), figures (PDF) and number macros for the paper from the result JSON files."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import holm, EMO

os.makedirs('paper', exist_ok=True)
J = lambda f: json.load(open(f))
ex = {t: J(f'exp3_{t}.json') for t in ['hate', 'fake']}
lc = {t: J(f'lc2_{t}.json') for t in ['hate', 'fake']}
mk = {t: J(f'mask2_{t}.json') for t in ['hate', 'fake']}
TASKS5 = ['hate', 'hate_all', 'hate_off', 'hate_nei', 'fake', 'gossip']   # (name kept; now six tasks)
e5 = {t: J(f'exp5_{t}.json') for t in TASKS5}; e5c = {t: J(f'exp5c_{t}.json') for t in ['hate', 'fake']}
pc = {t: J(f'exp7_{t}.json') for t in ['hate', 'fake']}
T6 = ['hate', 'hate_all', 'hate_off', 'hate_nei', 'fake', 'gossip']
em = {t: J(f'exp8_{t}.json') for t in T6}; tr = {t: J(f'exp9_{t}.json') for t in T6}
from scipy import stats as _st
pr = J('prof.json'); dd = J('dd_check.json'); ex2 = J('exp2.json') if os.path.exists('exp2.json') else None

def d(x, k=3):  # signed delta
    if round(x, k) == 0: return f'{0:.{k}f}'
    s = f'{x:+.{k}f}'; return s.replace('-', '$-$')
def v(x, k=3): return f'{x:.{k}f}'.lstrip('0') if abs(x) < 1 else f'{x:.{k}f}'
def p(x):
    if x < 0.001: return '$<$.001'
    if x < 0.01: return f'{x:.3f}'.lstrip('0')
    return f'{x:.2f}'.lstrip('0') if x < 0.995 else '1.00'
def ci(c): return f'[{d(c["ci_lo"])}, {d(c["ci_hi"])}]'
def ms(m): return f'{v(m[0])}$\\pm${v(m[1])}'

# ------------------------------------------------------------------ number macros
M = {}
def mac(name, val): M[name] = val
for t, T in [('hate', 'Hate'), ('fake', 'Fake')]:
    c = ex[t]['cmp']
    mac(f'{T}DeltaText', d(c['orig_isear_small_vs_text']['mean'])); mac(f'{T}CIText', ci(c['orig_isear_small_vs_text']))
    mac(f'{T}DeltaScore', d(c['raw_C1|isear_small_vs_scoreonly']['mean'])); mac(f'{T}CIScore', ci(c['raw_C1|isear_small_vs_scoreonly']))
    mac(f'{T}PScore', p(c['raw_C1|isear_small_vs_scoreonly']['p_corr']))
    mac(f'{T}Recal', d(c['score_only_vs_text']['mean']))
neg = tot = tost = 0; allmean = []
for t in ex:
    for k, c in ex[t]['cmp'].items():
        if k.endswith('_vs_scoreonly'):
            tot += 1; neg += c['mean'] <= 0; tost += c['p_tost'] < 0.05; allmean.append(c['mean'])
mac('NCmp', str(tot)); mac('NNeg', str(neg)); mac('NTost', str(tost)); mac('MaxMean', d(max(allmean))); mac('MinMean', d(min(allmean)))
for fr, nm in [('0.05', 'A'), ('0.1', 'B'), ('0.2', 'C'), ('0.5', 'D')]:
    r = lc['fake'][fr]; mac(f'FakeLow{nm}Recal', d(r['cmp']['score_only_vs_text']['mean'])); mac(f'FakeLow{nm}Emo', d(r['cmp']['raw_C1|isear_vs_scoreonly']['mean']))
    mac(f'FakeLow{nm}PEmo', p(r['cmp']['raw_C1|isear_vs_scoreonly']['p_corr'])); mac(f'FakeLow{nm}N', str(r['n_train']))
allemo = [lc[t][f]['cmp']['raw_C1|isear_vs_scoreonly'] for t in lc for f in lc[t]]
mac('LowMaxEmo', d(max(c['mean'] for c in allemo))); mac('LowMinP', p(min(c['p_corr'] for c in allemo)))
dm = pr['domain']
mac('ConfISEAR', f"{dm['isear_heldout']['mean_max_prob']:.2f}"); mac('ConfTweet', f"{dm['tweets']['mean_max_prob']:.2f}"); mac('ConfHead', f"{dm['headlines']['mean_max_prob']:.2f}")
mac('EntISEAR', f"{dm['isear_heldout']['mean_entropy']:.2f}"); mac('EntTweet', f"{dm['tweets']['mean_entropy']:.2f}"); mac('EntHead', f"{dm['headlines']['mean_entropy']:.2f}")
mac('HeldN', f"{pr['isear_heldout']['n']:,}"); mac('HeldAcc', f"{pr['isear_heldout']['acc']:.3f}")
hc = pr['hate_composition']; mac('NOff', str(hc['offensive'])); mac('NNei', str(hc['neither']))
b3 = pr['hate_by_class3']; mac('AngerOff', f"{b3['offensive']['anger']:.3f}"); mac('AngerHate', f"{b3['hate']['anger']:.3f}"); mac('AngerNei', f"{b3['neither']['anger']:.3f}")
mac('DupHate', str(pr['dups']['hate']['near'])); mac('DupFake', str(pr['dups']['fake']['near']))
for t, T in [('hate', 'Hate'), ('fake', 'Fake')]:
    m = mk[t]['cmp']
    mac(f'{T}MaskEmo', d(m['drop_text_emo']['mean'])); mac(f'{T}MaskRand', d(m['drop_text_rand']['mean']))
    mac(f'{T}MaskEmoCI', ci(m['drop_text_emo']))
    mac(f'{T}MaskRate', f"{100 * mk[t]['mask_stats']['emo']['mask_rate']:.0f}")

# --- margin sensitivity (equivalence at other margins) and 90% intervals
for dl, nm in [(0.015, 'B'), (0.02, 'C')]:
    n = 0
    for t in ex:
        for k, c in ex[t]['cmp'].items():
            if k.endswith('_vs_scoreonly'):
                m_, se_ = c['mean'], c['se']; pe = max(_st.t.sf((m_ + dl) / se_, 24), _st.t.sf((dl - m_) / se_, 24)); n += pe < .05
    mac(f'NTost{nm}', str(n))
# --- minimum detectable effect, low-data (80% power, two-sided .05: factor 1.41 x CI half-width)
hw = {(t, f): (lc[t][f]['cmp']['raw_C1|isear_vs_scoreonly']['ci_hi'] - lc[t][f]['cmp']['raw_C1|isear_vs_scoreonly']['ci_lo']) / 2 for t in lc for f in lc[t]}
small = [1.41 * hw[(t, '0.05')] for t in lc]; big = [1.41 * hw[(t, '0.5')] for t in lc]
mac('MdeSmallLo', f'{min(small):.2f}'); mac('MdeSmallHi', f'{max(small):.2f}'); mac('MdeBig', f'{max(big):.3f}'.replace('0.0', '.0'))
mac('HwSmallLo', f"{min(hw[(t, '0.05')] for t in lc):.2f}"); mac('HwSmallHi', f"{max(hw[(t, '0.05')] for t in lc):.2f}")
# --- extended metrics: 5 tasks x {raw_C1, std_C1} x 4 inputs = 40 comparisons per metric
allc = {m: [] for m in ('f1', 'auc', 'll')}  # brier is exported to CSV only
for t in TASKS5:
    for k, c in e5[t]['cmp'].items():
        if '_vs_scoreonly' in k and not k.startswith('xfit') and not k.startswith('score_only') and k.split('|')[-1] in allc: allc[k.split('|')[-1]].append(c)
mac('NExt', str(len(allc['auc'])))
mac('MaxAbsAUC', f"{max(abs(c['mean']) for c in allc['auc']):.3f}"); mac('MaxHwAUC', f"{max((c['ci_hi'] - c['ci_lo']) / 2 for c in allc['auc']):.3f}")
mac('MaxAbsLL', f"{max(abs(c['mean']) for c in allc['ll']):.3f}"); mac('MaxHwLL', f"{max((c['ci_hi'] - c['ci_lo']) / 2 for c in allc['ll']):.3f}")
mac('MaxHwF', f"{max((c['ci_hi'] - c['ci_lo']) / 2 for c in allc['f1']):.3f}")
mac('NSigExt', str(sum(c['p_corr'] < .05 for m in allc for c in allc[m]))); mac('NExtAll', str(sum(len(allc[m]) for m in allc)))
mac('NLLworse', str(sum(c['mean'] > 0 for c in allc['ll']))); mac('NAUCpos', str(sum(c['mean'] > 0 for c in allc['auc'])))
for t, T in [('hate', 'Hate'), ('fake', 'Fake')]:
    xf = e5[t]['cmp']['xfit|isear_small_vs_scoreonly|f1']; mac(f'{T}XfitF', d(xf['mean']))
mac('XfitMaxAUC', f"{max(abs(e5[t]['cmp'][f'xfit|{s_}_vs_scoreonly|auc']['mean']) for t in TASKS5 for s_ in ('isear_small', 'nrc')):.3f}")
mac('XfitMaxLL', f"{max(abs(e5[t]['cmp'][f'xfit|{s_}_vs_scoreonly|ll']['mean']) for t in TASKS5 for s_ in ('isear_small', 'nrc')):.3f}")
mac('CleanMaxChange', f"{max(abs(e5c[t]['cmp'][k]['mean'] - e5[t]['cmp'][k]['mean']) for t in e5c for k in e5c[t]['cmp'] if '_vs_scoreonly' in k and not k.startswith('xfit') and not k.startswith('score_only') and k.endswith('|f1')):.4f}")
rc = e5['hate_nei']['cmp']['score_only_vs_text|ll']; mac('RecalLLNei', f"{-rc['mean']:.3f}"); mac('RecalLLNeiP', p(rc['p_corr']))
rb = e5['fake']['cmp']['score_only_vs_text|brier']; mac('RecalBrierFake', f"{-rb['mean']:.3f}"); mac('RecalBrierFakeP', p(rb['p_corr']))
mac('CVsd', f"{ex['hate']['n']}")
# --- positive control (7 features at the scale of the real emotion block, one informative; raw second stage, C=1); exp7, optionally text-correlated
from scipy.stats import norm as _norm
def pck(t, dd, rho=0.0): return pc[t][f'rho{rho}|d{dd}']
afeat = lambda dd: _norm.cdf(dd / np.sqrt(2))
for t, T in [('hate', 'Hate'), ('fake', 'Fake')]:
    for m_, M_ in [('f1', 'F'), ('auc', 'A'), ('ll', 'L')]:
        ds_ = [x for x in (0.3, 0.5, 0.75, 1.0, 1.5) if pck(t, x)[m_]['detect'] >= 0.8]
        mac(f'Mde{T}{M_}', f"{afeat(ds_[0]):.2f}")
        mac(f'Pdet{T}{M_}', f"{100 * pck(t, 0.5)[m_]['detect']:.0f}"); mac(f'PdetCor{T}{M_}', f"{100 * pck(t, 0.5, 0.8)[m_]['detect']:.0f}")
    mac(f'Noise{T}', d(pck(t, 0.0)['f1']['gain'])); mac(f'GainMid{T}', d(pck(t, 0.5)['f1']['gain']))
    mac(f'CorAuc{T}', f"{pck(t, 0.5, 0.8)['marginal_auc']:.2f}")
mac('PosFalse', f"{100 * max(pck(t, 0.0, r_)[m_]['detect'] + pck(t, 0.0, r_)[m_]['false_alarm'] for t in pc for m_ in ('f1', 'auc', 'll') for r_ in (0.0, 0.5, 0.8)):.0f}")
# --- dense text models (exp8: static vectors, exp9: frozen transformer); exploratory family = {model} x 6 tasks x {ISEAR-1.5k, NRC} x {AUC, LL}, raw second stage
from common import holm as _holm
fam = []
for mdl, src_ in (('emb', em), ('trf', tr)):
    for t in T6:
        for s_ in ('isear_small', 'nrc'):
            for m_ in ('auc', 'll'):
                c = src_[t]['cmp'][f'{mdl}|raw_C1|{s_}_vs_scoreonly|{m_}']; fam.append((mdl, t, s_, m_, c, (c['mean'] > 0) if m_ == 'auc' else (c['mean'] < 0)))
adjp = _holm([f[4]['p_corr'] for f in fam]); FAMADJ = {(f[0], f[1], f[2], f[3]): a_ for f, a_ in zip(fam, adjp)}
mac('DenseN', str(len(fam))); mac('DenseImp', str(sum(f[5] for f in fam))); mac('DenseHolm', str(int(sum(a_ < .05 for a_ in adjp))))
mac('DenseRaw', str(sum(f[4]['p_corr'] < .05 for f in fam)))
_sv = {(f[0], f[1], f[2], f[3]): (f[4]['mean'], a_) for f, a_ in zip(fam, adjp)}
for nm_, key_ in (('HolmAucAll', ('trf', 'hate_all', 'nrc', 'auc')), ('HolmAucOff', ('trf', 'hate_off', 'nrc', 'auc')), ('HolmLLOff', ('trf', 'hate_off', 'nrc', 'll')), ('NomAucHate', ('trf', 'hate', 'nrc', 'auc'))):
    mac(nm_, d(abs(_sv[key_][0]) if key_[3] == 'll' else _sv[key_][0])); mac(nm_ + 'P', f"{_sv[key_][1]:.3f}".lstrip('0'))
mac('DenseHolmTrfNrc', str(sum(a_ < .05 and f[0] == 'trf' and f[2] == 'nrc' for f, a_ in zip(fam, adjp))))
allboth = [(src_[t]['cmp'][k], k) for src_ in (em, tr) for t in T6 for k in src_[t]['cmp'] if k.startswith('both')]
mac('BothN', str(len(allboth))); mac('BothSig', str(sum(c['p_corr'] < .05 for c, k in allboth)))
mac('BothMaxAUC', f"{max(abs(c['mean']) for c, k in allboth if k.endswith('|auc')):.3f}")
mac('BothLLworse', str(sum(c['mean'] > 0 for c, k in allboth if k.endswith('|ll') and 'raw_C1' in k and 'nrc' in k or (c['mean'] > 0 and k.endswith('|ll') and 'raw_C1' in k and 'isear' in k))))
mac('BothLLn', str(sum(1 for c, k in allboth if k.endswith('|ll') and 'raw_C1' in k)))
mac('EmbAucLo', f"{min(em[t]['means']['emb_text|auc'][0] for t in em):.2f}"); mac('EmbAucHi', f"{max(em[t]['means']['emb_text|auc'][0] for t in em):.2f}")
mac('TrfAucLo', f"{min(tr[t]['means']['trf_text|auc'][0] for t in tr):.2f}"); mac('TrfAucHi', f"{max(tr[t]['means']['trf_text|auc'][0] for t in tr):.2f}")
best = max((f for f in fam if f[3] == 'auc' and f[0] == 'trf' and f[2] == 'nrc'), key=lambda f: f[4]['mean'])
mac('TrfNrcAucMax', d(best[4]['mean'])); mac('TrfNrcAucMaxTask', best[1].replace('_', ' '))
mac('TrfNrcAucMin', d(min(f[4]['mean'] for f in fam if f[3] == 'auc' and f[0] == 'trf' and f[2] == 'nrc')))
mac('TrfNrcLLmax', f"{max(-f[4]['mean'] for f in fam if f[3] == 'll' and f[0] == 'trf' and f[2] == 'nrc'):.3f}")
mac('DenseImpAuc', str(sum(f[5] for f in fam if f[3] == 'auc'))); mac('DenseImpLL', str(sum(f[5] for f in fam if f[3] == 'll')))
# --- frequency-matched pseudo-lexicon control (exp10)
p10 = {t: J(f'exp10_{t}.json') for t in T6}
rows10 = [(mdl, t, m_, p10[t]['cmp'][f'{mdl}|nrc_vs_pseudo|{m_}']) for mdl in ('emb', 'trf') for t in T6 for m_ in ('auc', 'll')]
adj10 = _holm([r[3]['p_corr'] for r in rows10])
mac('PseudoN', str(len(rows10))); mac('PseudoHolm', str(int(sum(a_ < .05 for a_ in adj10)))); mac('PseudoRaw', str(sum(r[3]['p_corr'] < .05 for r in rows10)))
mac('PseudoMaxAUC', f"{max(abs(p10[t]['cmp'][f'{mdl}|pseudo_vs_none|auc']['mean']) for mdl in ('emb', 'trf') for t in T6):.3f}")
for t, T_ in [('hate', 'Hate'), ('hate_all', 'HateAll'), ('hate_off', 'HateOff')]:
    c_ = p10[t]['cmp']['trf|nrc_vs_pseudo|auc']; mac(f'PseudoAuc{T_}', d(c_['mean'])); mac(f'PseudoAuc{T_}P', p(c_['p_corr']))
_pa = {(r[0], r[1], r[2]): a_ for r, a_ in zip(rows10, adj10)}
mac('PseudoHolmAucAll', f"{_pa[('trf', 'hate_all', 'auc')]:.3f}".lstrip('0')); mac('PseudoHolmLLOff', f"{_pa[('trf', 'hate_off', 'll')]:.3f}".lstrip('0'))
mac('PseudoHolmAucOff', f"{_pa[('trf', 'hate_off', 'auc')]:.3f}".lstrip('0')); mac('PseudoHolmAucHate', f"{_pa[('trf', 'hate', 'auc')]:.3f}".lstrip('0'))
mac('PseudoShare', f"{100 * np.mean([p10[t]['token_share_real'] for t in T6]):.0f}")
# --- larger hate sample
ha = e5['hate_all']['cmp']['raw_C1|isear_small_vs_scoreonly|f1']; hb = e5['hate']['cmp']['raw_C1|isear_small_vs_scoreonly|f1']
mac('HateAllHw', f"{(ha['ci_hi'] - ha['ci_lo']) / 2:.3f}"); mac('HateHw', f"{(hb['ci_hi'] - hb['ci_lo']) / 2:.3f}"); mac('HateAllD', d(ha['mean']))
# --- masking (frequency-matched random words, direct paired test)
for t, T in [('hate', 'Hate'), ('fake', 'Fake')]:
    m = mk[t]['cmp']; mac(f'{T}MaskDiff', d(m['drop_emo_minus_rand']['mean'])); mac(f'{T}MaskDiffCI', ci(m['drop_emo_minus_rand'])); mac(f'{T}MaskDiffP', p(m['drop_emo_minus_rand']['p_corr']))
    mac(f'{T}MaskRandCI', ci(m['drop_text_rand'])); mac(f'{T}MaskEmoP', p(m['drop_text_emo']['p_corr']))

# ------------------------------------------------------------------ Table: six tasks, three metrics (AUC and log-loss first)
def flip(c): return dict(c, mean=-c['mean'], ci_lo=-c['ci_hi'], ci_hi=-c['ci_lo'])      # log-loss: report REDUCTION (positive = better)
NAMES = {'hate': 'Hate vs.\\ other (main)', 'hate_all': 'Hate vs.\\ other, all hate', 'hate_off': 'Hate vs.\\ offensive', 'hate_nei': 'Hate vs.\\ neither', 'fake': 'PolitiFact (main)', 'gossip': 'GossipCop'}
T = ('\\begin{tabular}{lcccccccc}\n\\toprule\n & \\multicolumn{2}{c}{Text only} & \\multicolumn{2}{c}{Score-only $-$ text} & \\multicolumn{3}{c}{ISEAR-1.5k emotion $-$ score-only [95\\% CI]} \\\\\n'
     '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\nTask & AUC & F1 & $\\Delta$LL & $\\Delta$F1 & $\\Delta$AUC & $\\Delta$LL & $\\Delta$F1 \\\\\n\\midrule\n')
for t in TASKS5:
    mm, cc = e5[t]['means'], e5[t]['cmp']; k = 'raw_C1|isear_small_vs_scoreonly'
    T += (f'{NAMES[t]} & {v(mm["text|auc"][0])} & {v(mm["text|f1"][0])} & {d(-cc["score_only_vs_text|ll"]["mean"])} & {d(cc["score_only_vs_text|f1"]["mean"])} & '
          f'{d(cc[k + "|auc"]["mean"])} {ci(cc[k + "|auc"])} & {d(-cc[k + "|ll"]["mean"])} {ci(flip(cc[k + "|ll"]))} & {d(cc[k + "|f1"]["mean"])} {ci(cc[k + "|f1"])} \\\\\n')
    if t == 'hate_nei': T += '\\midrule\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_tasks.tex', 'w').write(T)

# ------------------------------------------------------------------ Table: dense text-model stacks (static vectors, frozen transformer)
def mark(mdl, t, s_, m_):
    c = (em if mdl == 'emb' else tr)[t]['cmp'][f'{mdl}|raw_C1|{s_}_vs_scoreonly|{m_}']; a_ = FAMADJ[(mdl, t, s_, m_)]
    sgn = c['mean'] if m_ == 'auc' else -c['mean']
    return d(sgn) + ('$^{\\dagger}$' if a_ < .05 else ('$^{*}$' if c['p_corr'] < .05 else ''))
T = ('\\begin{tabular}{lccccccccccc}\n\\toprule\n & \\multicolumn{5}{c}{Static word vectors} & \\multicolumn{5}{c}{Frozen transformer (RoBERTa)} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n'
     ' & & \\multicolumn{2}{c}{$\\Delta$AUC} & \\multicolumn{2}{c}{$\\Delta$LL} & & \\multicolumn{2}{c}{$\\Delta$AUC} & \\multicolumn{2}{c}{$\\Delta$LL} \\\\\n'
     '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n'
     'Task & AUC & ISEAR & NRC & ISEAR & NRC & AUC & ISEAR & NRC & ISEAR & NRC \\\\\n\\midrule\n')
for t in T6:
    T += (f'{NAMES[t]} & {v(em[t]["means"]["emb_text|auc"][0])} & ' + ' & '.join(mark('emb', t, s_, m_) for m_ in ('auc', 'binary') if False) )
    T = T[:T.rindex(f'{NAMES[t]} &')]
    T += (f'{NAMES[t]} & {v(em[t]["means"]["emb_text|auc"][0])} & {mark("emb", t, "isear_small", "auc")} & {mark("emb", t, "nrc", "auc")} & {mark("emb", t, "isear_small", "ll")} & {mark("emb", t, "nrc", "ll")} & '
          f'{v(tr[t]["means"]["trf_text|auc"][0])} & {mark("trf", t, "isear_small", "auc")} & {mark("trf", t, "nrc", "auc")} & {mark("trf", t, "isear_small", "ll")} & {mark("trf", t, "nrc", "ll")} \\\\\n')
    if t == 'hate_nei': T += '\\midrule\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_emb.tex', 'w').write(T)

# ------------------------------------------------------------------ Table: positive control (exp7)
T = ('\\begin{tabular}{cccccccccc}\n\\toprule\n & & \\multicolumn{4}{c}{Hate (mixed)} & \\multicolumn{4}{c}{PolitiFact} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n'
     '$r$ & AUC & $\\Delta$F1 & F1 & AUC & LL & $\\Delta$F1 & F1 & AUC & LL \\\\\n\\midrule\n')
for rho, dd in [(0.0, 0.0), (0.0, 0.3), (0.0, 0.5), (0.0, 0.75), (0.0, 1.0), (0.5, 0.5), (0.5, 0.75), (0.8, 0.5), (0.8, 0.75)]:
    r1, r2 = pck('hate', dd, rho), pck('fake', dd, rho)
    pct = lambda r, m_: f"{100 * (r[m_]['detect'] + (r[m_]['false_alarm'] if dd == 0 else 0)):.0f}"
    T += (f"{rho:.1f} & {afeat(dd):.2f} & {d(r1['f1']['gain'])} & {pct(r1, 'f1')} & {pct(r1, 'auc')} & {pct(r1, 'll')} & "
          f"{d(r2['f1']['gain'])} & {pct(r2, 'f1')} & {pct(r2, 'auc')} & {pct(r2, 'll')} \\\\\n")
    if (rho, dd) in [(0.0, 0.0), (0.0, 1.0), (0.5, 0.75)]: T += '\\midrule\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_pos.tex', 'w').write(T)

# ------------------------------------------------------------------ Table: ALL 32 macro-F1 comparisons (mean +- CI half-width; dagger = equivalent within +-0.01)
CFS = [('raw_C1', 'Raw, $C{=}1$'), ('std_C1', 'Std., $C{=}1$'), ('std_C10', 'Std., $C{=}10$'), ('hgb', 'Boosting')]
SRS = [('isear_small', 'ISEAR-1.5k'), ('isear_full', 'ISEAR-7.7k'), ('nrc', 'NRC lexicon'), ('isear_small+nrc', 'ISEAR-1.5k + NRC')]
def cell(t, cfg, src):
    c = ex[t]['cmp'][f'{cfg}|{src}_vs_scoreonly']; return f'{d(c["mean"])}$\\pm${(c["ci_hi"] - c["ci_lo"]) / 2:.3f}'.replace('0.', '.') + ('$^{\\dagger}$' if c['p_tost'] < .05 else '')
T = ('\\begin{tabular}{lcccccccc}\n\\toprule\n & \\multicolumn{4}{c}{Hate (second stage)} & \\multicolumn{4}{c}{PolitiFact (second stage)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n'
     'Emotion input & ' + ' & '.join(l for _, l in CFS) + ' & ' + ' & '.join(l for _, l in CFS) + ' \\\\\n\\midrule\n')
for src, sl in SRS:
    T += f'{sl} & ' + ' & '.join(cell('hate', cfg, src) for cfg, _ in CFS) + ' & ' + ' & '.join(cell('fake', cfg, src) for cfg, _ in CFS) + ' \\\\\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_diff.tex', 'w').write(T)
_all = [c for t in ex for k, c in ex[t]['cmp'].items() if k.endswith('_vs_scoreonly')]
mac('GridMinP', p(min(c['p_corr'] for c in _all)))
shuf = {t: ex[t]['cmp']['raw_C1|real_vs_shuffled'] for t in ex}
mac('ShufHate', d(shuf['hate']['mean'])); mac('ShufFake', d(shuf['fake']['mean']))

# ------------------------------------------------------------------ Table: masking
T = '\\begin{tabular}{lcc}\n\\toprule\n$\\Delta$ macro-F1 [95\\% CI] & Hate & Fake \\\\\n\\midrule\n'
def mrow(lab, key):
    a, b = mk['hate']['cmp'][key], mk['fake']['cmp'][key]; return f'{lab} & {d(a["mean"])} {ci(a)} & {d(b["mean"])} {ci(b)} \\\\\n'
T += mrow('Mask emotion words (text model)', 'drop_text_emo') + mrow('Mask frequency-matched random words', 'drop_text_rand') + mrow('Emotion words $-$ random words (paired)', 'drop_emo_minus_rand') + '\\midrule\n'
T += mrow('Gain from ISEAR emotion, unmasked', 'none|isear_small_vs_scoreonly') + mrow('Gain from ISEAR emotion, emotion words masked', 'emo|isear_small_vs_scoreonly')
T += mrow('Gain from NRC features, emotion words masked', 'emo|nrc_vs_scoreonly') + '\\bottomrule\n\\end{tabular}\n'
open('paper/tab_mask.tex', 'w').write(T)

# ------------------------------------------------------------------ Table: emotion profiles (AUC)
def star(pv): return '$^{***}$' if pv < 0.001 else ('$^{**}$' if pv < 0.01 else ('$^{*}$' if pv < 0.05 else ''))
T = '\\begin{tabular}{lcc}\n\\toprule\nEmotion & Hate vs.\\ other & Fake vs.\\ real \\\\\n\\midrule\n'
for i, e in enumerate(EMO):
    a, b = pr['profiles']['hate'][i], pr['profiles']['fake'][i]
    T += f'{e.capitalize()} & {v(a["auc"])}{star(a["p_holm"])} & {v(b["auc"])}{star(b["p_holm"])} \\\\\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_prof.tex', 'w').write(T)

# ------------------------------------------------------------------ Figures (static, print: direct labels, one mode)
BLUE, ORANGE, AQUA, INK, MUTE = '#257de0', '#f47230', '#00b894', '#191919', '#666666'
plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.edgecolor': MUTE, 'axes.linewidth': 0.6, 'xtick.color': MUTE, 'ytick.color': INK,
                     'axes.labelcolor': INK, 'text.color': INK})
with open('paper/numbers.tex', 'w') as f:
    for k, val in M.items(): f.write(f'\\newcommand{{\\{k}}}{{{val}}}\n')
print('ok', len(M), 'macros'); print(open('paper/numbers.tex').read()[:1500])

# ------------------------------------------------------------------ Appendix table: full 32-comparison grid
CF = [('raw_C1', 'Raw, $C{=}1$'), ('std_C1', 'Std., $C{=}1$'), ('std_C10', 'Std., $C{=}10$'), ('hgb', 'Boosting')]
SR = [('isear_small', 'ISEAR-1.5k'), ('isear_full', 'ISEAR-7.7k'), ('nrc', 'NRC'), ('isear_small+nrc', 'ISEAR-1.5k + NRC')]
T = ('\\begin{tabular}{llcccccc}\n\\toprule\n & & \\multicolumn{3}{c}{Hate} & \\multicolumn{3}{c}{Fake} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n'
     'Second stage & Emotion input & $\\Delta$ [95\\% CI] & $p_{\\mathrm{corr}}$ & $p_{\\mathrm{eq}}$ & $\\Delta$ [95\\% CI] & $p_{\\mathrm{corr}}$ & $p_{\\mathrm{eq}}$ \\\\\n\\midrule\n')
for ci_, (cfg, cl) in enumerate(CF):
    for si, (src, sl) in enumerate(SR):
        a, b = ex['hate']['cmp'][f'{cfg}|{src}_vs_scoreonly'], ex['fake']['cmp'][f'{cfg}|{src}_vs_scoreonly']
        dag = '$^{\\dagger}$' if (cfg == 'raw_C1' and src != 'isear_small+nrc') else ''
        T += (f'{cl if si == 0 else ""} & {sl}{dag} & {d(a["mean"])} {ci(a)} & {p(a["p_corr"])} & {p(a["p_tost"])} & {d(b["mean"])} {ci(b)} & {p(b["p_corr"])} & {p(b["p_tost"])} \\\\\n')
    if ci_ < len(CF) - 1: T += '\\midrule\n'
T += '\\bottomrule\n\\end{tabular}\n'; open('paper/tab_all.tex', 'w').write(T)

# ------------------------------------------------------------------ full 32-comparison grid as CSV (supplementary archive)
import csv
os.makedirs('results', exist_ok=True)
with open('results/full_grid.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'second_stage', 'emotion_input', 'delta_macro_f1', 'ci_lo', 'ci_hi', 'p_corrected', 'p_equivalence_tost_0.01', 'p_wilcoxon_uncorrected', 'in_holm_family'])
    for t in ['hate', 'fake']:
        for cfg in ['raw_C1', 'std_C1', 'std_C10', 'hgb']:
            for src in ['isear_small', 'isear_full', 'nrc', 'isear_small+nrc']:
                c = ex[t]['cmp'][f'{cfg}|{src}_vs_scoreonly']
                w.writerow([t, cfg, src, round(c['mean'], 5), round(c['ci_lo'], 5), round(c['ci_hi'], 5), round(c['p_corr'], 4), round(c['p_tost'], 4), round(c['p_wilcoxon'], 4),
                            int(cfg == 'raw_C1' and src != 'isear_small+nrc')])

# ------------------------------------------------------------------ extended metrics and positive control as CSV (supplementary archive)
with open('results/extended_metrics.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'comparison', 'metric', 'mean_diff', 'ci_lo', 'ci_hi', 'p_corrected'])
    for t in TASKS5:
        for k, c in e5[t]['cmp'].items():
            cmpn, met = k.rsplit('|', 1); w.writerow([t, cmpn, met, round(c['mean'], 5), round(c['ci_lo'], 5), round(c['ci_hi'], 5), round(c['p_corr'], 4)])
with open('results/positive_control.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'corr_with_text_score', 'incremental_cohen_d', 'incremental_auc', 'marginal_auc', 'metric', 'mean_gain', 'detection_rate', 'wrong_sign_rate'])
    for t in pc:
        for key, r in pc[t].items():
            for m_ in ('f1', 'auc', 'll'):
                w.writerow([t, r['rho'], r['d'], round(afeat(r['d']), 3), round(r['marginal_auc'], 3), m_, round(r[m_]['gain'], 5), r[m_]['detect'], r[m_]['false_alarm']])
with open('results/embedding_stacks.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'stack', 'second_stage', 'emotion_input', 'metric', 'mean_diff', 'ci_lo', 'ci_hi', 'p_corrected_uncorrected_for_multiplicity'])
    for t in em:
        for k, c in em[t]['cmp'].items():
            stk, cfg, rest, met = k.split('|'); w.writerow([t, stk, cfg, rest.replace('_vs_scoreonly', ''), met, round(c['mean'], 5), round(c['ci_lo'], 5), round(c['ci_hi'], 5), round(c['p_corr'], 4)])

with open('results/pseudo_lexicon.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'text_model', 'comparison', 'metric', 'mean_diff', 'ci_lo', 'ci_hi', 'p_corrected'])
    for t in T6:
        for k, c in p10[t]['cmp'].items():
            mdl, cm_, m_ = k.split('|'); w.writerow([t, mdl, cm_, m_, round(c['mean'], 5), round(c['ci_lo'], 5), round(c['ci_hi'], 5), round(c['p_corr'], 4)])
