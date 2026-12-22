"""Engram-in-context — activation-weighted context assembly (Plan P1).

Turns EngramRetriever.recall() hits into a budgeted, deduplicated,
system-prompt-ready context block: strongest activation first, near-duplicates
collapsed, per-engram text capped, global token budget enforced.
"""
import json, re, pathlib, logging
from ..utils.helpers import estimate_tokens, content_hash

logger = logging.getLogger("rag_engine")

DEFAULT_ITEM_CAP = 900       # chars per engram inside context
MIN_ACTIVATION = 0.05        # below this, an engram is noise for context


def _fmt_source(e: dict) -> str:
    src = e.get("sources") or []
    if not src:
        return "?"
    s = src[0]
    page = s.get("page")
    base = f"{s.get('title') or s.get('source') or '?'}"
    if page is not None:
        base += f" p.{page}"
    return base


def build_context(recall_hits: list, budget_tokens: int = 1500, item_cap: int = DEFAULT_ITEM_CAP,
                  title: str = "Recalled memory (Novium engrams)", min_activation: float = MIN_ACTIVATION,
                  order: str = "activation", query: str | None = None, compress: bool = False,
                  compress_sents: int = 2, template: str = "default") -> tuple[str, dict]:
    """recall_hits: [{'engram': e, 'activation': s}] → (context_block, stats).

    Context-utilization mechanics (lost-in-the-middle countermeasures):
    - order="u-shape": best engram FIRST, second-best LAST (primacy + recency);
      models reliably miss the middle (Liu et al. 2023)
    - compress=True: keep only the `compress_sents` sentences per engram that
      overlap the query most (context rot: utilization collapses with length)
    - template="minimal": terse framing for small models (no verbose instructions)
    """
    stats = {"candidates": len(recall_hits), "used": 0, "skipped_dedup": 0,
             "skipped_low_activation": 0, "skipped_budget": 0, "tokens": 0, "positions": []}
    ranked = sorted(recall_hits, key=lambda h: -float(h.get("activation", 0.0)))
    seen_hashes = set()
    if template == "minimal":
        parts = ["Notes:"]
        footer = "\nAnswer from the notes only. Absent -> say not in notes."
    else:
        parts = [f"### {title}\nUse these recalled memory traces when relevant; cite the source file when you do.\n"]
        footer = "\nIf the recalled memory does not contain the answer, say so — do not invent facts.\n"
    used_tokens = estimate_tokens(parts[0])

    def _emit(slot: int, h: dict):
        nonlocal used_tokens, stats
        e = h.get("engram") or {}
        act = float(h.get("activation", 0.0))
        text = (e.get("text") or "").strip()
        if compress and query:
            text = _compress_text(text, query, compress_sents)
        if len(text) > item_cap:
            text = text[:item_cap].rstrip() + " …"
        if template == "minimal":
            block = f"[{slot}] {text}\n"
        else:
            header = f"[{slot}] ({e.get('type', '?')}, act={act:.2f}, imp={float(e.get('importance', 0)):.2f}, src: {_fmt_source(e)})"
            block = f"{header}\n{text}\n"
        cost = estimate_tokens(block)
        if used_tokens + cost > budget_tokens and stats["used"] > 0:
            stats["skipped_budget"] += 1
            return False
        parts.append(block)
        used_tokens += cost
        stats["used"] += 1
        stats["positions"].append({"slot": slot, "id": e.get("id"), "activation": act,
                                   "tokens": cost, "chars": len(text)})
        return True

    if order == "u-shape" and len(ranked) > 2:
        # primacy: best first; recency: second-best last; middle keeps descending
        seq = [ranked[0]] + ranked[2:] + [ranked[1]]
    else:
        seq = ranked
    slot = 0
    for h in seq:
        e = h.get("engram") or {}
        act = float(h.get("activation", 0.0))
        if act < min_activation:
            stats["skipped_low_activation"] += 1
            continue
        text_raw = (e.get("text") or "").strip()
        if not text_raw:
            stats["skipped_dedup"] += 1
            continue
        ch = content_hash(text_raw)
        if ch in seen_hashes:
            stats["skipped_dedup"] += 1
            continue
        seen_hashes.add(ch)
        slot += 1
        if not _emit(slot, h):
            continue
    parts.append(footer)
    used_tokens += estimate_tokens(footer)
    stats["tokens"] = used_tokens
    return "\n".join(parts), stats


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _compress_text(text: str, query: str, max_sents: int) -> str:
    """Keep the max_sents sentences overlapping the query most (context rot defense)."""
    qtok = {t.lower() for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 1}
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) >= 20]
    if len(sents) <= max_sents:
        return text
    def score(s):
        st = {t.lower() for t in re.findall(r"[a-z0-9]+", s.lower())}
        return len(st & qtok) / max(len(st | qtok), 1)
    best = sorted(sents, key=score, reverse=True)[:max_sents]
    return " ".join(best)


def context_for_query(pack, query: str, k: int = 6, budget_tokens: int = 1500, decay_days: float | None = None,
                      save: bool = True, order: str = "activation", compress: bool = False,
                      template: str = "default") -> tuple[str, dict]:
    """One-call convenience: recall from a pack (path or EngramRetriever) then build context."""
    if isinstance(pack, (str, pathlib.Path)):
        from .retriever import EngramRetriever
        kw = {"decay_days": decay_days} if decay_days else {}
        r = EngramRetriever(pack, **kw)
    else:
        r = pack
    hits = r.recall(query, k=k)
    ctx, stats = build_context(hits, budget_tokens=budget_tokens, order=order,
                               query=query, compress=compress, template=template)
    stats["query"] = query
    if save and isinstance(pack, (str, pathlib.Path)):
        r.save()  # RL loop: persist touch + reward signal
    return ctx, stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Engram context assembly — recall → budgeted context block")
    ap.add_argument("pack", help="engram_pack.jsonl or its directory")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--budget", type=int, default=1500, help="token budget")
    args = ap.parse_args()
    p = pathlib.Path(args.pack)
    if p.is_dir():
        p = p / "engram_pack.jsonl"
    ctx, stats = context_for_query(p, args.query, k=args.k, budget_tokens=args.budget)
    print(ctx)
    print(f"\n# stats: {json.dumps(stats)}")
