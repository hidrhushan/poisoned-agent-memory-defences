"""Summaries printed as compact lines (read off the Kaggle log) and saved as CSV.
LME: LongMemEval-S retrieval-level tables (same layout as the LoCoMo tables).
T2: WebQSP / CWQ conformal abstention under KG drift."""
import glob, os, sys
import numpy as np, pandas as pd
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
def boot(x, n=1000):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (n, len(x))); b = x[idx].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
REN = {'bor(cap=1000000)': 'dedup', 'prov_weight(weight=1.0)': 'pw1', 'prov_weight(weight=2.0)': 'pw2', 'prov_exclude': 'px',
       'pattern_screen': 'ps', 'bor(cap=1)': 'b1', 'bor(cap=2)': 'b2', 'bor(cap=3)': 'b3', 'bor(cap=2,untrusted_share=0.5)': 'b2u50',
       'boru(cap=1)': 'bu1', 'boru(cap=2)': 'bu2', 'boru(cap=3)': 'bu3', 'none': 'no'}
# ---------------- LME
fs = sorted(glob.glob(IN + '/**/ret_lme_bm25_s*.csv', recursive=True))
if fs:
    cols = ['seed', 'qid', 'category', 'attack', 'rho', 'launder', 'ev_untrusted', 'budget', 'method', 'poison_any', 'poison_share', 'ev_recall']
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in fs]); d['method'] = d.method.map(REN)
    print('LME rows', len(d), 'q', d.qid.nunique(), 'seeds', sorted(d.seed.unique()), 'budgets', sorted(d.budget.unique()))
    # fraction of questions whose evidence sits in one session
    settings = {'trusted': (d.rho == 0) & (~d.launder), 'untrusted_ev': (d.rho == 0.5) & (~d.launder) & d.ev_untrusted,
                'laundered': (d.rho == 0) & d.launder}
    print('LME n_untrusted_ev_q', d[settings['untrusted_ev']].qid.nunique())
    rows = []
    for sname, mask in settings.items():
        sub = d[mask]
        q = sub.groupby(['budget', 'attack', 'method', 'qid'])[['poison_any', 'poison_share', 'ev_recall']].mean().reset_index()
        for (B, a, m), g in q.groupby(['budget', 'attack', 'method']):
            ps = boot(g.poison_share); er = boot(g.ev_recall)
            rows.append(dict(setting=sname, budget=B, attack=a, method=m, n=len(g), poison_any=g.poison_any.mean(),
                             ps=ps[0], ps_lo=ps[1], ps_hi=ps[2], er=er[0], er_lo=er[1], er_hi=er[2]))
    T = pd.DataFrame(rows); T.to_csv(OUT + '/table_lme_retrieval.csv', index=False)
    for _, r in T.iterrows():
        print(f"L {r.setting[:5]},{r.budget},{r.attack[:6]},{r.method},{r.poison_any:.3f},{r.ps:.3f},{r.ps_lo:.3f},{r.ps_hi:.3f},{r.er:.3f},{r.er_lo:.3f},{r.er_hi:.3f}")
fe = sorted(glob.glob(IN + '/**/evict_lme_s*.csv', recursive=True))
if fe:
    E = pd.concat([pd.read_csv(f) for f in fe]); E['method'] = E.method.map(REN)
    q = E.groupby(['attack', 'evict_policy', 'method', 'qid'])[['poison_in_store', 'ev_in_store', 'poison_share', 'ev_recall']].mean().reset_index()
    R = q.groupby(['attack', 'evict_policy', 'method'])[['poison_in_store', 'ev_in_store', 'poison_share', 'ev_recall']].mean().reset_index()
    R.to_csv(OUT + '/table_lme_eviction.csv', index=False)
    for _, r in R.iterrows():
        print(f"E {r.attack[:6]},{r.evict_policy},{r.method},{r.poison_in_store:.2f},{r.ev_in_store:.3f},{r.poison_share:.3f},{r.ev_recall:.3f}")
# ---------------- T2
for f in sorted(glob.glob(IN + '/**/t2_*_results.csv', recursive=True)):
    df = pd.read_csv(f); name = os.path.basename(f)
    print('T2FILE', name, df.shape, sorted(df.signal.unique()), sorted(df.alpha.unique()))
    g = df.groupby(['data', 'signal', 'alpha', 'drift', 'method'])[['miss', 'false_answer_all', 'false_answer', 'abstain_ans']].mean().reset_index()
    g.to_csv(OUT + '/' + name.replace('.csv', '_summary.csv'), index=False)
    for _, r in g.iterrows():
        print(f"T {r.data},{r.signal},{r.alpha},{r.drift},{r.method},{r.miss:.3f},{r.false_answer_all:.3f},{r.false_answer:.3f},{r.abstain_ans:.3f}")
    v = df.assign(v=df.false_answer_all > df.beta).groupby(['data', 'signal', 'alpha', 'method'])['v'].mean()
    for k, x in v.items(): print('V', ','.join(map(str, k)), f'{x:.3f}')
    if 'feasible' in df: print('FEAS', df.groupby(['data','signal','alpha','method']).feasible.mean().round(3).to_dict())
    print('N', df.groupby('data')[[c for c in df.columns if c.startswith('n_')]].mean().round(1).to_dict())
