"""Engram-in-context — activation-weighted context assembly (Plan P1).

Turns EngramRetriever.recall() hits into a budgeted, deduplicated,
system-prompt-ready context block: strongest activation first, near-duplicates
collapsed, per-engram text capped, global token budget enforced.
"""
import json, pathlib, logging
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
                  title: str = "Recalled memory (Novium engrams)", min_activation: float = MIN_ACTIVATION) -> tuple[str, dict]:
    """recall_hits: [{'engram': e, 'activation': s}] → (context_block, stats)."""
    stats = {"candidates": len(recall_hits), "used": 0, "skipped_dedup": 0,
             "skipped_low_activation": 0, "skipped_budget": 0, "tokens": 0}
    ranked = sorted(recall_hits, key=lambda h: -float(h.get("activation", 0.0)))
    seen_hashes = set()
    parts = [f"### {title}\nUse these recalled memory traces when relevant; cite the source file when you do.\n"]
    used_tokens = estimate_tokens(parts[0])
    for h in ranked:
        e = h.get("engram") or {}
        act = float(h.get("activation", 0.0))
        if act < min_activation:
            stats["skipped_low_activation"] += 1
            continue
        text = (e.get("text") or "").strip()
        if not text:
            stats["skipped_dedup"] += 1
            continue
        ch = content_hash(text)
        if ch in seen_hashes:
            stats["skipped_dedup"] += 1
            continue
        seen_hashes.add(ch)
        if len(text) > item_cap:
            text = text[:item_cap].rstrip() + " …"
        header = f"[{stats['used'] + 1}] ({e.get('type', '?')}, act={act:.2f}, imp={float(e.get('importance', 0)):.2f}, src: {_fmt_source(e)})"
        block = f"{header}\n{text}\n"
        cost = estimate_tokens(block)
        if used_tokens + cost > budget_tokens and stats["used"] > 0:
            stats["skipped_budget"] += 1
            continue
        parts.append(block)
        used_tokens += cost
        stats["used"] += 1
    parts.append("\nIf the recalled memory does not contain the answer, say so — do not invent facts.\n")
    stats["tokens"] = used_tokens
    return "\n".join(parts), stats


def context_for_query(pack, query: str, k: int = 6, budget_tokens: int = 1500, decay_days: float | None = None,
                      save: bool = True) -> tuple[str, dict]:
    """One-call convenience: recall from a pack (path or EngramRetriever) then build context."""
    if isinstance(pack, (str, pathlib.Path)):
        from .retriever import EngramRetriever
        kw = {"decay_days": decay_days} if decay_days else {}
        r = EngramRetriever(pack, **kw)
    else:
        r = pack
    hits = r.recall(query, k=k)
    ctx, stats = build_context(hits, budget_tokens=budget_tokens)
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
