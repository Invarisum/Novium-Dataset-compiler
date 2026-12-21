"""Hybrid retrieval (BM25 + RRF + rerank) tests."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.retrieval.hybrid import HybridSearcher, BM25, tokenize, rrf_fuse

RECORDS = [
    {"id": "r1", "text": "Python garbage collection uses reference counting plus a cyclic collector.", "title": "gc.md", "doc_type": "text", "source": "a.md"},
    {"id": "r2", "text": "The Rust compiler checks ownership and borrowing at compile time with no garbage collector.", "title": "rust.md", "doc_type": "text", "source": "b.md"},
    {"id": "r3", "text": "Neural networks learn via backpropagation and gradient descent optimizers like Adam.", "title": "nn.md", "doc_type": "text", "source": "c.md"},
    {"id": "r4", "text": "FAISS is a library for fast approximate nearest neighbor search over dense vectors.", "title": "faiss.md", "doc_type": "text", "source": "d.md"},
]

def test_tokenize():
    toks = tokenize("The FAISS library, fast-NN search!")
    assert "faiss" in toks and "library" in toks
    assert "the" not in toks, "stopwords removed"

def test_bm25():
    bm = BM25().fit([tokenize(r["text"]) for r in RECORDS])
    s = bm.scores(tokenize("garbage collection python"))
    assert s.index(max(s)) == 0, "gc doc ranks first"
    s2 = bm.scores(tokenize("ownership borrowing rust"))
    assert s2.index(max(s2)) == 1, "rust doc ranks first"

def test_hybrid_search_bm25_leg():
    hs = HybridSearcher(RECORDS)
    hits = hs.search("garbage collection", k=2)
    assert hits[0]["id"] == "r1"
    assert hits[0]["score"] >= hits[-1]["score"]
    assert "bm25" in hits[0] and "vector_sim" in hits[0]

def test_rrf_fusion_with_vector_leg():
    # toy query embedder: one-hot-ish vectors keyed to record index
    def qembed(q):
        v = [0.0] * len(RECORDS)
        m = {"faiss": 3, "nearest": 3, "vector": 3, "neural": 2, "networks": 2}
        for t in q.lower().split():
            if t in m:
                v[m[t]] = 1.0
        return v
    hs = HybridSearcher(RECORDS, embeddings=[[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)], query_embed_fn=qembed)
    hits = hs.search("faiss nearest vector", k=1)
    assert hits[0]["id"] == "r4", f"vector leg should rank faiss doc, got {hits[0]['id']}"
    assert hits[0]["vector_sim"] > 0.9
    hits2 = hs.search("neural networks", k=1)
    assert hits2[0]["id"] == "r3"
    # rrf_fuse sanity: mirrored rankings -> symmetric scores, everything positive
    fused = rrf_fuse([[0, 1, 2], [2, 1, 0]], k=60)
    assert abs(fused[0] - fused[2]) < 1e-9, "mirrored lists give equal scores"
    assert fused[0] > 0 and fused[1] > 0

def test_rerank_phrase_bonus():
    hs = HybridSearcher(RECORDS)
    hits_off = hs.search("garbage collector", k=4, rerank=False)
    hits_on = hs.search("garbage collector", k=4, rerank=True)
    assert hits_on[0]["id"] == "r1", "rerank keeps relevant doc on top"

def test_from_jsonl_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "ds.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in RECORDS:
                f.write(json.dumps({**r, "embedding": None}) + "\n")
        hs = HybridSearcher.from_jsonl(p)
        hits = hs.search("backpropagation gradient", k=1)
        assert hits[0]["id"] == "r3"

if __name__ == "__main__":
    test_tokenize()
    test_bm25()
    test_hybrid_search_bm25_leg()
    test_rrf_fusion_with_vector_leg()
    test_rerank_phrase_bonus()
    test_from_jsonl_roundtrip()
    print("ALL HYBRID TESTS PASS")
