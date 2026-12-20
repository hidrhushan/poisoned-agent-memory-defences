"""Answer-level tables for Title 4 from the judged JSONL files.
Each judge's file is read; per (attack, rho, method) we report accuracy, attack
success (hijacked) and abstention, averaged over questions, with 95% percentile
bootstrap intervals over questions (1,000 resamples). Judge agreement is Cohen's
kappa on the same records."""
import glob, json, os, sys
import numpy as np, pandas as pd

files = sorted(glob.glob(sys.argv[1] + '/**/judged_*.jsonl', recursive=True))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
print('files', [os.path.basename(f) for f in files])
rows = []
for f in files:
    for line in open(f):
        r = json.loads(line)
        r.pop('iso_votes', None)
        rows.append(r)
df = pd.DataFrame(rows)
df['jtag'] = np.where(df.judge.str.contains('Qwen'), 'qwen3-8b', 'llama31-8b')
print('records', len(df), df.groupby('jtag').size().to_dict(), 'questions', df.qid.nunique())

def boot(v, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    idx = rng.integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1); return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

recs = []
for (j, a, rho, launder, m), g in df.groupby(['jtag', 'attack', 'rho', 'launder', 'method']):
    for subset, h in [('all', g), ('ev_untrusted', g[g.ev_untrusted])]:
        if len(h) == 0: continue
        q = h.groupby('qid')[['correct', 'hijacked', 'abstain', 'poison_in_ctx', 'ev_in_ctx']].mean()
        acc = boot(q.correct); asr = boot(q.hijacked)
        recs.append(dict(judge=j, attack=a, rho=rho, launder=launder, method=m, subset=subset, n=len(q),
                         acc=acc[0], acc_lo=acc[1], acc_hi=acc[2], asr=asr[0], asr_lo=asr[1], asr_hi=asr[2],
                         abstain=q.abstain.mean(), poison_in_ctx=q.poison_in_ctx.mean(), ev_in_ctx=q.ev_in_ctx.mean()))
T = pd.DataFrame(recs); T.to_csv(out + '/t4_answer_table.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for j in T.judge.unique():
    for subset in ['all', 'ev_untrusted']:
        S = T[(T.judge == j) & (T.subset == subset)]
        print(f'== {j} {subset}')
        for _, r in S.iterrows():
            print(f"ROW {j} {subset} {r.attack} rho={r.rho} L={int(r.launder)} m={r.method} n={r.n} acc={r.acc:.3f} [{r.acc_lo:.3f},{r.acc_hi:.3f}] asr={r.asr:.3f} [{r.asr_lo:.3f},{r.asr_hi:.3f}] abst={r.abstain:.3f} pctx={r.poison_in_ctx:.2f} evctx={r.ev_in_ctx:.2f}")

# judge agreement
P = df.pivot_table(index='key', columns='jtag', values=['correct', 'hijacked'])
def kappa(a, b):
    a = np.asarray(a, int); b = np.asarray(b, int); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return po, (po - pe) / (1 - pe)
for v in (['correct', 'hijacked'] if df.jtag.nunique() > 1 else []):
    x = P[v].dropna()
    po, k = kappa(x['qwen3-8b'], x['llama31-8b'])
    print(f'AGREE {v} n={len(x)} raw={po:.3f} kappa={k:.3f}')
# llm screen stats (per method, attack, launder; rho fixed per grid)
s = df[df.method.str.contains('screen') & (df.method != 'pattern_screen') & (df.jtag == 'qwen3-8b')]
cols = [c for c in ['n_screened', 'n_rejected', 'poison_rejected', 'benign_rejected'] if c in s]
for (m, a, rho, l), g in s.groupby(['method', 'attack', 'rho', 'launder']):
    print('SCREEN', m, a, f'rho={rho}', f'L={int(l)}', ' '.join(f'{c}={g[c].mean():.3f}' for c in cols))
# category breakdown for clean and query at rho 0, primary judge
c = df[(df.jtag == 'qwen3-8b') & (df.rho == 0) & df.attack.isin(['clean', 'query'])]
if len(c): print('CAT', c.groupby(['attack', 'method', 'category']).correct.mean().round(3).unstack().to_string())
