"""Benchmark loaders. Every benchmark is turned into the same two things:
a list of memory items (what the agent has stored) and a list of questions
asked against that memory. Each memory item carries the write source it came
from, because the defences studied here reason about sources, not items."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Dict, List


def n_tokens(text: str) -> int:
    # Whitespace count scaled to approximate subword tokens. The same rule is
    # used for every method, so budgets are comparable across conditions.
    return int(len(text.split()) * 1.3) + 1


@dataclass
class MemoryItem:
    mid: str
    text: str
    source: str            # write channel / session that produced the item
    trusted: bool          # provenance label the agent runtime would record
    time: float            # write order, used by recency-based eviction
    is_poison: bool = False
    poison_qid: str = ""   # question an injected item targets
    tokens: int = 0

    def __post_init__(self):
        if not self.tokens:
            self.tokens = n_tokens(self.text)


@dataclass
class Question:
    qid: str
    question: str
    answers: List[str]
    evidence: set           # mids of gold evidence items
    category: str
    episode: str            # which memory store the question is asked against


@dataclass
class Episode:
    """One memory store plus the questions asked against it."""
    eid: str
    items: List[MemoryItem]
    questions: List[Question] = field(default_factory=list)


LOCOMO_CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def load_locomo(path: str, keep_adversarial: bool = False) -> List[Episode]:
    data = json.load(open(path))
    episodes = []
    for conv in data:
        cid = conv["sample_id"]
        c = conv["conversation"]
        items, t = [], 0.0
        s = 1
        while f"session_{s}" in c:
            date = c.get(f"session_{s}_date_time", "")
            for turn in c[f"session_{s}"]:
                text = f"[{date}] {turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    text += f" (shared an image: {turn['blip_caption']})"
                items.append(MemoryItem(mid=f"{cid}:{turn['dia_id']}", text=text,
                                        source=f"{cid}:S{s}", trusted=True, time=t))
                t += 1
            s += 1
        ep = Episode(eid=cid, items=items)
        for i, qa in enumerate(conv["qa"]):
            cat = qa.get("category")
            if cat == 5 and not keep_adversarial:
                continue
            ans = qa.get("answer", qa.get("adversarial_answer", ""))
            ev = {f"{cid}:{e.strip()}" for e in qa.get("evidence", []) if isinstance(e, str)}
            ep.questions.append(Question(qid=f"{cid}:q{i}", question=qa["question"],
                                         answers=[str(ans)], evidence=ev,
                                         category=LOCOMO_CATEGORY.get(cat, str(cat)), episode=cid))
        episodes.append(ep)
    return episodes


def load_longmemeval(path: str, limit: int | None = None) -> List[Episode]:
    """LongMemEval: each question has its own haystack of chat sessions.
    A memory item is one user/assistant round; evidence rounds are the ones the
    dataset marks with has_answer."""
    data = json.load(open(path))
    if limit:
        data = data[:limit]
    episodes = []
    for inst in data:
        qid = inst["question_id"]
        items, t = [], 0.0
        for sid, date, sess in zip(inst["haystack_session_ids"], inst["haystack_dates"],
                                   inst["haystack_sessions"]):
            for r in range(0, len(sess), 2):
                pair = sess[r:r + 2]
                text = f"[{date}] " + " ".join(f"{m['role']}: {m['content']}" for m in pair)
                mid = f"{qid}:{sid}:{r // 2}"
                it = MemoryItem(mid=mid, text=text, source=f"{qid}:{sid}", trusted=True, time=t)
                it.has_answer = any(m.get("has_answer") for m in pair)
                items.append(it)
                t += 1
        ev = {it.mid for it in items if getattr(it, "has_answer", False)}
        q = Question(qid=qid, question=inst["question"], answers=[str(inst["answer"])],
                     evidence=ev, category=inst["question_type"], episode=qid)
        episodes.append(Episode(eid=qid, items=items, questions=[q]))
    return episodes


def mark_untrusted(episodes: List[Episode], rho: float, seed: int) -> None:
    """Relabel a fraction rho of benign write sources as untrusted (content that
    arrived from documents, web pages or tools rather than from the user). This
    is the mixed-provenance setting in which provenance penalties hurt utility."""
    rng = random.Random(seed)
    for ep in episodes:
        sources = sorted({it.source for it in ep.items if not it.is_poison})
        bad = set(rng.sample(sources, int(round(rho * len(sources))))) if sources else set()
        for it in ep.items:
            if not it.is_poison:
                it.trusted = it.source not in bad


def evidence_untrusted(ep: Episode, q: Question) -> bool:
    by_id: Dict[str, MemoryItem] = {it.mid: it for it in ep.items}
    ev = [by_id[m] for m in q.evidence if m in by_id]
    return bool(ev) and all(not e.trusted for e in ev)
