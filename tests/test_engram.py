"""Engram compiler + retriever tests."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever

def mk(cid, text, doc_type="text", title="doc.md", idx=0, src="ingest/doc.md"):
    return Chunk(id=cid, text=text, source=src, doc_type=doc_type, title=title, chunk_index=idx, metadata={"ingested_at": "2026-12-20T00:00:00Z"})

DOCS = [
    mk("c1", "Neural networks are trained with gradient descent. The optimizer updates weights to minimize the loss function over many epochs.", idx=0),
    mk("c2", "Gradient descent optimizes neural network weights by minimizing the loss. Backpropagation computes gradients efficiently through the layers.", idx=1),
    mk("c3", "Quantum computing uses qubits which can exist in superposition. Shor's algorithm factors integers exponentially faster than classical computers. The Novium SDK includes a qubit simulator.", idx=2),
    mk("c4", "def train_model(model, data):\n    optimizer = Adam(model.parameters())\n    for epoch in range(epochs):\n        loss = step(model, data)\n        loss.backward()\n    return model", doc_type="code", title="train.py", src="ingest/train.py", idx=0),
    mk("c5", "Project Novium launched in 2024. The Novium SDK ships with the Runtime and the Universal Package Manager.", idx=3),
]

def test_compile_pack_and_brain():
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        stats = compile_engram(DOCS, None, out)
        assert stats["engrams"] > 0
        pack = out / "engram_pack.jsonl"
        brain = out / "brain.json"
        assert pack.exists() and brain.exists()
        rows = [json.loads(l) for l in pack.read_text(encoding="utf-8").splitlines() if l.strip()]
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), "engram ids must be unique"
        for r in rows:
            assert r["type"] in ("semantic", "episodic", "procedural")
            assert 0.0 <= r["importance"] <= 1.0
            assert 0.0 <= r["strength"] <= 1.0
            assert r["keywords"] or r["entities"] or r["text"]
            assert r["sources"]
        b = json.loads(brain.read_text(encoding="utf-8"))
        assert b["stats"]["engrams"] == len(rows)
        assert isinstance(b["concepts"], list) and isinstance(b["edges"], list)
        names = " ".join(c["name"].lower() for c in b["concepts"])
        assert "novium" in names, f"shared entity should become a brain concept, got: {sorted(names.split())[:10]}"
        print(f"pack: {len(rows)} engrams, brain concepts: {len(b['concepts'])}, topics: {len(b['topics'])}")

def test_type_classification():
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        compile_engram(DOCS, None, out, consolidate=False)
        rows = {json.loads(l)["id"]: json.loads(l) for l in (out / "engram_pack.jsonl").read_text(encoding="utf-8").splitlines()}
        by_text = {r["text"][:30]: r["type"] for r in rows.values()}
        assert by_text[DOCS[3].text[:30]] == "procedural", "code -> procedural"
        assert by_text[DOCS[0].text[:30]] == "semantic"

def test_consolidation_merges_duplicates():
    dups = DOCS[:2] + [mk("d1", DOCS[0].text + " Extra sentence about gradient descent.", idx=4)]
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        stats = compile_engram(dups, None, out)
        rows = [json.loads(l) for l in (out / "engram_pack.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) < len(dups), "near-duplicates should consolidate"
        merged = [r for r in rows if r.get("consolidated", 1) > 1]
        assert merged, "consolidation happened"
        assert merged[0]["strength"] > 0.5
        print(f"consolidation: {len(dups)} chunks -> {len(rows)} engrams")

def test_retriever_recall():
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        compile_engram(DOCS, None, out, consolidate=False)
        r = EngramRetriever(out / "engram_pack.jsonl")
        hits = r.recall("quantum qubits superposition", k=2)
        assert hits, "recall returns hits"
        top = hits[0]["engram"]
        assert "Quantum" in top["text"], f"top hit should be the quantum engram, got: {top['text'][:50]}"
        assert top["access_count"] == 1, "touch() on recall"
        assert top["last_accessed"]
        # association navigation + stats + save
        if top.get("associations"):
            nb = r.neighbors(top["id"])
            assert nb
        st = r.stats()
        assert st["touched"] >= 1
        r.save()
        rows2 = [json.loads(l) for l in (out / "engram_pack.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(x["access_count"] >= 1 for x in rows2), "save persisted access stats"
        print(f"recall ok: top activation={hits[0]['activation']}")

def test_with_embeddings_assoc():
    from rag_engine.embeddings.embedder import Embedder
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        texts = [c.text for c in DOCS]
        embs = Embedder(model="tfidf", cache=False).embed(texts)
        stats = compile_engram(DOCS, embs, out)
        rows = [json.loads(l) for l in (out / "engram_pack.jsonl").read_text(encoding="utf-8").splitlines()]
        assert any(r["associations"] for r in rows), "semantic associations exist with embeddings"
        assert all("embedding" in r for r in rows)
        print(f"embedding assoc ok: {stats['associations']} associations")

if __name__ == "__main__":
    test_compile_pack_and_brain()
    test_type_classification()
    test_consolidation_merges_duplicates()
    test_retriever_recall()
    test_with_embeddings_assoc()
    print("ALL ENGRAM TESTS PASS")
