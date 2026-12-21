"""Engram -> QA dataset generation (Plan P4 data leg).

Produces SFT rows from engram records. DEFAULT IS BEHAVIOR-SAFE: rows carry
`known_required` flags so the Gekhman filter (see train_lora) can drop
facts the base model doesn't already know — fine-tuning on *unknown* facts
teaches hallucination (Gekhman et al., EMNLP 2024).
"""
import json, re, pathlib, logging

logger = logging.getLogger("rag_engine")

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text or "") if len(s.strip()) >= 25]


def _sent_about(sentences: list[str], term: str) -> str | None:
    tl = term.lower()
    for s in sentences:
        if tl in s.lower():
            return s
    return None


def engram_to_qa(e: dict, max_per_engram: int = 3) -> list[dict]:
    """One engram -> up to `max_per_engram` QA rows (question, answer, meta)."""
    text = (e.get("text") or "").strip()
    if len(text) < 40:
        return []
    title = (e.get("sources") or [{}])[0].get("title", "?")
    sents = _sentences(text)
    kws = [k for k in e.get("keywords", []) if len(k) > 2]
    ents = e.get("entities", [])
    rows: list[dict] = []
    seen_q = set()

    def add(q: str, a: str, kind: str):
        q = q.strip()
        if len(a) < 30 or q.lower() in seen_q or len(rows) >= max_per_engram:
            return
        seen_q.add(q.lower())
        rows.append({
            "question": q, "answer": a.strip(),
            "known_required": kind == "fact",  # fact rows are hallucination-risky (Gekhman)
            "meta": {"engram_id": e.get("id"), "type": e.get("type"), "title": title,
                     "keywords": kws[:5], "kind": kind},
        })

    # 1. definitional / summary QA on the strongest keyword (fact-risky)
    if kws:
        s = _sent_about(sents, kws[0]) or (sents[0] if sents else text[:220])
        add(f"What does '{title}' say about {kws[0]}?", s, "fact")
    # 2. entity-grounded QA (fact-risky)
    for ent in ents[:1]:
        s = _sent_about(sents, ent)
        if s:
            add(f"What is said about {ent} in '{title}'?", s, "fact")
    # 3. paraphrase/behavior QA — teaches *use* of known material, safe to train
    if sents:
        add(f"Summarize the passage from '{title}' in one sentence.", sents[0], "behavior")
    elif len(text) > 80:
        add(f"Summarize the passage from '{title}' in one sentence.", text[:200], "behavior")
    return rows


def build_qa_dataset(pack_path, out_path, max_per_engram: int = 3, include_fact_rows: bool = True) -> dict:
    """pack -> JSONL of QA rows. Returns stats. fact rows included unless filtered later."""
    from ..engram.retriever import EngramRetriever
    r = EngramRetriever(pack_path)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for e in r.engrams:
        all_rows.extend(engram_to_qa(e, max_per_engram=max_per_engram))
    if not include_fact_rows:
        all_rows = [x for x in all_rows if x["kind"] == "behavior"] if False else [x for x in all_rows if x["meta"]["kind"] == "behavior"]
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    stats = {"rows": len(all_rows), "fact_rows": sum(1 for x in all_rows if x["meta"]["kind"] == "fact"),
             "behavior_rows": sum(1 for x in all_rows if x["meta"]["kind"] == "behavior"),
             "out": str(out_path)}
    logger.info(f"QA dataset -> {out_path} ({stats['rows']} rows: {stats['fact_rows']} fact / {stats['behavior_rows']} behavior)")
    return stats
