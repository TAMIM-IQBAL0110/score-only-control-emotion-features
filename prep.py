import sys, re, pandas as pd
D = sys.argv[1]
def clean(s):
    s = re.sub(r'http\S+', ' ', str(s)); s = re.sub(r'@\w+', ' ', s)
    s = re.sub(r'\bRT\b', ' ', s); s = s.replace('&amp;', '&')
    s = re.sub(r'\s+', ' ', s).strip(); return s
e = pd.read_csv(f'{D}/isear.csv', sep='|', usecols=['Field1', 'SIT'], on_bad_lines='skip').dropna()
e.columns = ['label', 'text']; e = e[e.label.isin(['joy','fear','anger','sadness','disgust','shame','guilt'])]
e['text'] = e.text.str.replace('á', '', regex=False).map(clean)
print('ISEAR full', len(e), e.label.value_counts().to_dict())
e = pd.concat([g.sample(n=215, random_state=0) for _, g in e.groupby('label')])
e.to_csv('emotion.csv', index=False); print('emotion subset', len(e))
h = pd.read_csv(f'{D}/hate.csv'); h['text'] = h.tweet.map(clean)
h['label'] = (h['class'] == 0).astype(int)  # 1 = hate speech; 0 = offensive or neither
hh = pd.concat([h[h.label == 1].sample(750, random_state=0), h[h.label == 0].sample(750, random_state=0)])
hh[['text', 'label']].to_csv('hate.csv', index=False); print('hate subset', len(hh), hh.label.value_counts().to_dict())
f = pd.read_csv(f'{D}/pf_fake.csv', usecols=['title']); r = pd.read_csv(f'{D}/pf_real.csv', usecols=['title'])
f['label'] = 1; r['label'] = 0
fk = pd.concat([f, r]).dropna(); fk['text'] = fk.title.map(clean); fk = fk[fk.text.str.len() > 10].drop_duplicates('text')
fk[['text', 'label']].to_csv('fake.csv', index=False); print('fake', len(fk), fk.label.value_counts().to_dict())
