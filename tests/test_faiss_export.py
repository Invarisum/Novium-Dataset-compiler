"""FAISS ANN export test (skips cleanly if faiss-cpu not installed)."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.vectorstore.exporter import export_faiss

def _chunks(n=5):
    return [Chunk(id=f"c{i}", text=f"document {i} about topic {i}", source=f"f{i}.md",
                  doc_type="text", title=f"f{i}.md", chunk_index=0, metadata={}) for i in range(n)]

def _embeddings(n=5, d=8):
    # simple unit vectors, one-hot per doc
    return [[1.0 if j == i % d else 0.0 for j in range(d)] for i in range(n)]

def test_faiss_export_and_query():
    try:
        import faiss, numpy as np
    except ImportError:
        print("SKIP: faiss not installed")
        return
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        chunks = _chunks()
        export_faiss(chunks, _embeddings(), out)
        idx_path = out / "rag_dataset.faiss"
        meta_path = out / "rag_dataset.faiss.meta.jsonl"
        assert idx_path.exists() and meta_path.exists()
        index = faiss.read_index(str(idx_path))
        assert index.ntotal == 5
        meta = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines()]
        assert len(meta) == 5 and meta[2]["id"] == "c2"
        # query with the doc-2 vector -> should hit row 2
        q = np.asarray([_embeddings()[2]], dtype="float32")
        faiss.normalize_L2(q)
        scores, ids = index.search(q, 1)
        assert int(ids[0][0]) == 2
        print(f"faiss ok: ntotal={index.ntotal}, top hit row {int(ids[0][0])}")

if __name__ == "__main__":
    test_faiss_export_and_query()
    print("FAISS EXPORT TEST PASS")
