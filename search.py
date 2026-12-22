"""Search over built outputs — all kinds of RAG + engram via the strategy registry.

Usage:
  python search.py "query"                       # adaptive routing (default)
  python search.py --strategy hipporag "query"   # pick a strategy
  python search.py --list                        # show available strategies
Falls back to legacy behavior (engram recall / hybrid) when only one artifact exists.
"""
import json, pathlib, sys

OUT = pathlib.Path("output")


def _registry():
    try:
        from rag_engine.retrieval.strategies import RagRegistry
        reg = RagRegistry(OUT, resource_mode="low")
        if len(reg.available()) > 1:
            return reg
    except Exception:
        pass
    return None


def _find_pack():
    from rag_engine.engram.retriever import find_pack
    return find_pack(OUT)


def _print_hits(hits, header):
    print(header)
    for h in hits:
        src = h.get("title", "?")
        extra = ""
        if h.get("routed_to"):
            extra = f" → {h['routed_to']}"
        if h.get("engram_type"):
            extra = f" [{h['engram_type']} imp={h.get('importance', 0):.2f}]"
        print(f"\n[{h.get('score', 0):.4f}] {src} ({h.get('doc_type', '?')}){extra}")
        print("  " + h.get("text", "")[:500].replace("\n", "\n  "))


if __name__ == "__main__":
    args = sys.argv[1:]
    strategy = None
    if args and args[0] == "--strategy":
        strategy = args[1]
        args = args[2:]
    reg = _registry()
    if reg is not None:
        if args and args[0] == "--list":
            print("available strategies:", ", ".join(reg.available()))
            sys.exit(0)
        if not args:
            sys.exit("usage: python search.py [--strategy name] \"query\"  |  python search.py --list")
        name = strategy or "adaptive"
        if name not in reg.available():
            sys.exit(f"strategy '{name}' unavailable; have: {', '.join(reg.available())}")
        q = " ".join(args)
        _print_hits(reg.retrieve(name, q, k=5), f"[{name}] {q}")
        sys.exit(0)
    # legacy fallback: single artifact, use the direct retrievers
    pack = _find_pack()
    ds = OUT / "rag_dataset.jsonl"
    if pack.exists():
        from rag_engine.engram.retriever import EngramRetriever
        r = EngramRetriever(pack)
        mode = "engram"
    elif ds.exists():
        from rag_engine.retrieval.hybrid import HybridSearcher
        r = HybridSearcher.from_jsonl(ds)
        mode = "hybrid"
    else:
        sys.exit("No output found — run cli.py first (e.g. python cli.py -i ingest --formats engram)")
    if not args:
        sys.exit(f"[{mode}] retriever ready — pass a query, e.g. python search.py \"how does X work\"")
    q = " ".join(args)
    hits = r.recall(q, k=5) if mode == "engram" else r.search(q, k=5)
    for h in hits:
        e = h.get("engram", h)
        print(f"\n[{h.get('activation', h.get('score', 0)):.3f}] {(e.get('sources') or [{}])[0].get('title', '?')}")
        print("  " + (e.get("text", h.get("text", "")))[:500].replace("\n", "\n  "))
