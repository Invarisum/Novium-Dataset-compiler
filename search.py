"""Search over built outputs — engram recall or hybrid (BM25+vector+RRF) search.

Priority: output/engram_pack.jsonl (EngramRetriever) -> output/rag_dataset.jsonl
(HybridSearcher). If the dataset carries embeddings and manifest says a neural
embedder was used, queries are embedded for the vector leg (lazy import).
"""
import json, pathlib, sys

OUT = pathlib.Path("output")


def _query_embed_fn():
    """Build a query embedder from manifest config if a neural model was used."""
    try:
        m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        model = (m.get("config") or {}).get("embedding_model", "tfidf")
    except Exception:
        return None
    if model in ("bge", "minilm", "sentence-transformers"):
        try:
            from rag_engine.embeddings.embedder import Embedder
            emb = Embedder(model=model, cache=False)
            if emb._st_model is not None:
                return emb.embed_query
        except Exception:
            return None
    return None


def _load_retriever():
    pack = OUT / "engram_pack.jsonl"
    if pack.exists():
        from rag_engine.engram.retriever import EngramRetriever
        try:
            m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
            decay = float(m.get("engram_decay_days", 30.0))
        except Exception:
            decay = 30.0
        r = EngramRetriever(pack, decay_days=decay)
        return ("engram", r)
    ds = OUT / "rag_dataset.jsonl"
    if ds.exists():
        from rag_engine.retrieval.hybrid import HybridSearcher
        return ("hybrid", HybridSearcher.from_jsonl(ds, query_embed_fn=_query_embed_fn()))
    return (None, None)


def _print_hits(mode, hits):
    for h in hits:
        if mode == "engram":
            e = h["engram"]
            print(f"\n[{h['activation']:.3f}] {e['type']} imp={e['importance']:.2f} :: {e['sources'][0]['title'] if e['sources'] else '?'}")
            if e.get("keywords"):
                print("  kw:", ", ".join(e["keywords"][:6]))
            txt = e["text"]
        else:
            print(f"\n[{h['score']:.3f}] {h.get('title','?')} ({h.get('doc_type','?')}) :: {h.get('source','?')}  (bm25={h['bm25']}, vec={h['vector_sim']})")
            txt = h["text"]
        print("  " + txt[:500].replace("\n", "\n  "))


if __name__ == "__main__":
    mode, r = _load_retriever()
    if r is None:
        sys.exit("No output found — run cli.py first (e.g. python cli.py -i ingest --formats engram)")
    print(f"[{mode}] retriever ready — {r.stats()['engrams']} engrams" if mode == "engram" else f"[hybrid] searcher ready — {r.stats() if hasattr(r,'stats') else len(r.records)} records")
    args = sys.argv[1:]
    if args:
        q = " ".join(args)
        hits = r.recall(q, k=5) if mode == "engram" else r.search(q, k=5)
        if mode == "engram":
            r.save()  # persist touch + reward signal for the scheduler's RL cycle
        _print_hits(mode, hits)
        sys.exit(0)
    while True:
        q = input("\nQuery (or 'exit'): ").strip()
        if q.lower() in ("exit", "quit", ""):
            break
        hits = r.recall(q, k=5) if mode == "engram" else r.search(q, k=5)
        if mode == "engram":
            r.save()
        _print_hits(mode, hits)
