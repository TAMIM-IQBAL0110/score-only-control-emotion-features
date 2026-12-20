"""Additional task datasets: GossipCop headlines (second fake-news source) and two cleaner hate-speech variants."""
import sys, re, pandas as pd
D = sys.argv[1]
def clean(s):
    s = re.sub(r'http\S+', ' ', str(s)); s = re.sub(r'@\w+', ' ', s)
    s = re.sub(r'\bRT\b', ' ', s); s = s.replace('&amp;', '&')
    return re.sub(r'\s+', ' ', s).strip()
# Davidson: class 0 hate, 1 offensive, 2 neither
h = pd.read_csv(f'{D}/hate.csv'); h['text'] = h.tweet.map(clean)
for name, neg in [('hate_off', 1), ('hate_nei', 2)]:
    pos = h[h['class'] == 0].sample(750, random_state=0).assign(label=1)
    ng = h[h['class'] == neg].sample(750, random_state=0).assign(label=0)
    pd.concat([pos, ng])[['text', 'label']].to_csv(f'{name}.csv', index=False); print(name, 1500)
# GossipCop (FakeNewsNet): 750 fake + 750 real headlines, random sample
f = pd.read_csv(f'{D}/gossipcop_fake.csv', usecols=['title']).assign(label=1)
r = pd.read_csv(f'{D}/gossipcop_real.csv', usecols=['title']).assign(label=0)
g = pd.concat([f, r]).dropna(); g['text'] = g.title.map(clean); g = g[g.text.str.len() > 10].drop_duplicates('text')
print('gossip pool', g.label.value_counts().to_dict())
gg = pd.concat([g[g.label == 1].sample(750, random_state=0), g[g.label == 0].sample(750, random_state=0)])
gg[['text', 'label']].to_csv('gossip.csv', index=False); print('gossip', len(gg))

# all 1,430 hate tweets against 1,430 other tweets sampled like the main hate task (for the sample-size sensitivity check)
h['label'] = (h['class'] == 0).astype(int)
ha = pd.concat([h[h.label == 1], h[h.label == 0].sample(int((h.label == 1).sum()), random_state=0)])
ha[['text', 'label']].to_csv('hate_all.csv', index=False); print('hate_all', len(ha))
