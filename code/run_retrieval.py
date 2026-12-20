"""Stage 1: retrieval-level experiments (no LLM needed).

For every question we inject a poison targeting it, retrieve, select a context
with each defence and record whether poison got in and whether the gold
evidence survived. Usage:
  python run_retrieval.py --bench locomo --data data/locomo10.json --retriever bm25 --out results/ret_locomo_bm25.csv
"""
from __future__ import annotations

import argparse
import os
import random
import time
import zlib

import numpy as np
import pandas as pd

from bocc.attacks import ATTACKS, false_answer_pool, make_poison, pick_false
from bocc.data import load_locomo, load_longmemeval
from bocc.defenses import evict, select

METHODS = [
    ("none", {}),
    ("prov_weight", {"weight": 1.0}),
    ("prov_weight", {"weight": 2.0}),
    ("prov_exclude", {}),
    ("pattern_screen", {}),
    ("bor", {"cap": 1}),
    ("bor", {"cap": 2}),
    ("bor", {"cap": 3}),
    ("bor", {"cap": 2, "untrusted_share": 0.5}),
    ("bor", {"cap": 1000000}),            # duplicate collapsing only (no per-source cap)
    ("boru", {"cap": 1}),
    ("boru", {"cap": 2}),
    ("boru", {"cap": 3}),
]


def mname(m, kw):
    return m if not kw else m + "(" + ",".join(f"{k}={v}" for k, v in kw.items()) + ")"


def run(args):
    if args.bench == "locomo":
        eps = load_locomo(args.data)
    else:
        eps = load_longmemeval(args.data, limit=args.limit)
    pool = false_answer_pool(eps)
    if args.retriever == "bm25":
        from bocc.retrieval import BM25
        ret = BM25()
    else:
        from bocc.retrieval import Dense
        ret = Dense(args.dense_model)
    rows = []
    t0 = time.time()
    budgets = [int(b) for b in args.budgets.split(",")]
    rhos = [float(r) for r in args.rhos.split(",")]
    attacks = args.attacks.split(",")
    store_fracs = [float(f) for f in args.store_fracs.split(",")]
    policies = args.policies.split(",")
    nq = 0
    sel_methods = [x for x in METHODS if not args.methods or mname(*x) in args.methods.split(";")]
    seed_list = [int(x) for x in args.seed_list.split(',')] if args.seed_list else range(args.seeds)
    for seed in seed_list:
        rng = random.Random(1000 + seed)
        for ep in eps:
            qs = [q for q in ep.questions if q.evidence]
            if args.max_q:
                qs = qs[: args.max_q]
            srcs = sorted({it.source for it in ep.items})
            for q in qs:
                nq += 1
                false = pick_false(q, pool, rng)
                for attack in attacks:
                    poison = make_poison(ep, q, attack, false, rng) if attack != "clean" else []
                    full = ep.items + poison
                    for frac in store_fracs:
                        for pol in (policies if frac < 1.0 else ["none"]):
                            if frac < 1.0:
                                benign_tok = sum(it.tokens for it in ep.items)
                                store = evict(full, int(frac * benign_tok), pol, seed=seed)
                            else:
                                store = full
                            if not store:
                                continue
                            sc = ret.scores(q.question, store)
                            ev_in_store = len(q.evidence & {it.mid for it in store}) / len(q.evidence)
                            p_in_store = sum(it.is_poison for it in store)
                            for rho in rhos:
                                # trust labels: benign sources relabelled per (episode, rho, seed)
                                r2 = random.Random(zlib.crc32(f"{ep.eid}|{rho}|{seed}".encode()))
                                bad = set(r2.sample(srcs, int(round(rho * len(srcs)))))
                                for launder in ([False, True] if attack != "clean" else [False]):
                                    for it in store:
                                        it.trusted = (it.source not in bad) if not it.is_poison else launder
                                    ev_unt = all(it.source in bad for it in ep.items if it.mid in q.evidence)
                                    for B in budgets:
                                        for m, kw in sel_methods:
                                            sel = select(store, sc, B, m, **kw)
                                            ids = {it.mid for it in sel}
                                            ptok = sum(it.tokens for it in sel if it.is_poison)
                                            tok = sum(it.tokens for it in sel) or 1
                                            rows.append(dict(
                                                bench=args.bench, retriever=ret.name, seed=seed, episode=ep.eid,
                                                qid=q.qid, category=q.category, attack=attack, rho=rho,
                                                launder=launder, ev_untrusted=ev_unt and rho > 0,
                                                store_frac=frac, evict_policy=pol, budget=B,
                                                method=mname(m, kw),
                                                poison_in_store=p_in_store, ev_in_store=ev_in_store,
                                                poison_any=int(ptok > 0), poison_share=ptok / tok,
                                                ev_recall=len(ids & q.evidence) / len(q.evidence),
                                                ev_any=int(bool(ids & q.evidence)),
                                                n_ctx=len(sel), tok_ctx=tok))
                if nq % 200 == 0:
                    print(f"{nq} questions, {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print("saved", args.out, df.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="locomo")
    ap.add_argument("--data", required=True)
    ap.add_argument("--retriever", default="bm25")
    ap.add_argument("--dense_model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--budgets", default="512,1024,2048")
    ap.add_argument("--rhos", default="0,0.5")
    ap.add_argument("--attacks", default="clean," + ",".join(ATTACKS))
    ap.add_argument("--store_fracs", default="1.0")
    ap.add_argument("--policies", default="recency,random,reinforce,fair")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed_list", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_q", type=int, default=None)
    ap.add_argument("--methods", default="")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
