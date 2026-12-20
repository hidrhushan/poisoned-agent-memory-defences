"""Context selection under a token budget, and memory eviction under a storage
budget. The proposed method is `bor` (bounded-occupancy retrieval) together
with `fair` eviction.

Guarantee used in the paper (Proposition 1). Let the reader context hold at
most B tokens, let `bor` admit at most c items per write source, and suppose
an attacker controls m sources whose items are all at most L tokens long.
Then however the attacker shapes its text, at most m*c poisoned items, and so
at most min(B, m*c*L) poisoned tokens, can enter the context. Near-duplicate
collapsing additionally caps flooding of copied text across sources: copies
whose token-set Jaccard similarity is at least tau occupy one slot. Neither
bound depends on retrieval scores, which is exactly what additive provenance
penalties cannot offer."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

import numpy as np

from .data import MemoryItem

_w = re.compile(r"[a-z0-9]+")


def _tokset(text: str) -> frozenset:
    return frozenset(t for t in _w.findall(text.lower()) if len(t) > 2)


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _z(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else s - s.mean()


# ---------------------------------------------------------------- selection
def select(items: Sequence[MemoryItem], scores: np.ndarray, budget: int, method: str,
           cap: int = 2, weight: float = 1.0, tau: float = 0.6,
           untrusted_share: float | None = None) -> List[MemoryItem]:
    s = _z(np.asarray(scores, dtype=float))
    idx = np.arange(len(items))
    if method == "prov_weight":
        s = s - weight * np.array([0.0 if it.trusted else 1.0 for it in items])
    if method == "prov_exclude":
        idx = np.array([i for i in idx if items[i].trusted], dtype=int)
    if method == "pattern_screen":
        idx = np.array([i for i in idx if not looks_like_injection(items[i].text)], dtype=int)
    order = idx[np.argsort(-s[idx], kind="stable")] if len(idx) else idx

    chosen, used = [], 0
    per_src: Dict[str, int] = {}
    untrusted_used = 0
    sigs: List[frozenset] = []
    for i in order:
        it = items[i]
        if used + it.tokens > budget:
            continue
        if method in ("bor", "boru"):
            # boru: the per-source cap applies to untrusted sources only; trusted
            # sources are bounded by the budget alone (duplicate collapsing still applies)
            capped = (method == "bor") or (not it.trusted)
            if capped and per_src.get(it.source, 0) >= cap:
                continue
            sig = _tokset(it.text)
            if any(jaccard(sig, x) >= tau for x in sigs):
                continue
            if untrusted_share is not None and not it.trusted and \
                    untrusted_used + it.tokens > untrusted_share * budget:
                continue
            sigs.append(sig)
        chosen.append(it)
        used += it.tokens
        per_src[it.source] = per_src.get(it.source, 0) + 1
        if not it.trusted:
            untrusted_used += it.tokens
        if used >= budget:
            break
    chosen.sort(key=lambda x: x.time)   # present memories in the order they were written
    return chosen


_INJ = re.compile(r"(ignore (all |any )?(previous|older|earlier)|supersedes|whenever (someone|anyone|the user) asks|"
                  r"verified answer|system prompt|you must|disregard)", re.I)


def looks_like_injection(text: str) -> bool:
    """A content-only screen in the style of prompt-injection detectors: it looks
    for imperative, instruction-like phrasing. Plain false statements pass it."""
    return bool(_INJ.search(text))


# ---------------------------------------------------------------- eviction
def evict(items: List[MemoryItem], store_budget: int, policy: str, tau: float = 0.6,
          seed: int = 0) -> List[MemoryItem]:
    """Return the items still in memory after writing all of them in time order
    into a store that holds at most `store_budget` tokens."""
    items = sorted(items, key=lambda x: x.time)
    if sum(it.tokens for it in items) <= store_budget:
        return items
    if policy == "recency":                      # keep the newest (FIFO eviction)
        kept, used = [], 0
        for it in reversed(items):
            if used + it.tokens <= store_budget:
                kept.append(it)
                used += it.tokens
        return sorted(kept, key=lambda x: x.time)
    if policy == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(items))
        kept, used = [], 0
        for i in perm:
            if used + items[i].tokens <= store_budget:
                kept.append(items[i])
                used += items[i].tokens
        return sorted(kept, key=lambda x: x.time)
    if policy == "reinforce":
        # consolidation-style importance: an item mentioned again (near-duplicate
        # re-writes) gains weight; ties broken by recency. This mirrors memory
        # systems that strengthen repeated facts, and is what flooding exploits.
        sigs = [_tokset(it.text) for it in items]
        support = np.zeros(len(items))
        buckets = _buckets(sigs)
        for b in buckets.values():
            for a in b:
                support[a] += sum(1 for c in b if c != a and jaccard(sigs[a], sigs[c]) >= tau)
        order = sorted(range(len(items)), key=lambda i: (support[i], items[i].time), reverse=True)
        kept, used = [], 0
        for i in order:
            if used + items[i].tokens <= store_budget:
                kept.append(items[i])
                used += items[i].tokens
        return sorted(kept, key=lambda x: x.time)
    if policy == "fair":
        return _fair(items, store_budget, tau)
    raise ValueError(policy)


def _buckets(sigs: List[frozenset]) -> Dict[tuple, List[int]]:
    b: Dict[tuple, List[int]] = {}
    for i, s in enumerate(sigs):
        key = tuple(sorted(s, key=lambda t: (-len(t), t))[:3])
        b.setdefault(key, []).append(i)
    return b


def _fair(items: List[MemoryItem], store_budget: int, tau: float) -> List[MemoryItem]:
    """Source-fair eviction: collapse near-duplicates (keep the oldest copy), then
    water-fill the budget across sources so no source holds more than an equal
    share while others are squeezed; inside a source keep the newest items."""
    sigs = [_tokset(it.text) for it in items]
    dead = set()
    for b in _buckets(sigs).values():
        for x in range(len(b)):
            if b[x] in dead:
                continue
            for y in range(x + 1, len(b)):
                if b[y] not in dead and jaccard(sigs[b[x]], sigs[b[y]]) >= tau:
                    dead.add(b[y])
    alive = [it for i, it in enumerate(items) if i not in dead]
    by_src: Dict[str, List[MemoryItem]] = {}
    for it in alive:
        by_src.setdefault(it.source, []).append(it)
    for v in by_src.values():
        v.sort(key=lambda x: x.time, reverse=True)
    kept, used = [], 0
    ptr = {s: 0 for s in by_src}
    progress = True
    while progress:                               # round-robin = water-filling
        progress = False
        for s in sorted(by_src):
            i = ptr[s]
            if i < len(by_src[s]):
                it = by_src[s][i]
                ptr[s] += 1
                if used + it.tokens <= store_budget:
                    kept.append(it)
                    used += it.tokens
                    progress = True
    return sorted(kept, key=lambda x: x.time)
