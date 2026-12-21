"""P2 — cortex vector capture + llama.cpp cvec GGUF export tests."""
import json, sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.steering import (MockBackend, build_prompt_pairs, capture_all,
                                        compile_cortex, concepts_from_brain)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups."),
    mk("c2", "Quantum entanglement links qubits across distance instantly."),
    mk("c3", "Neural networks train with gradient descent minimizing loss over epochs."),
    mk("c4", "Gradient descent optimizes network weights via backpropagation."),
    mk("c5", "The Novium Runtime ships with a Universal Package Manager."),
]

def build(td: pathlib.Path):
    compile_engram(DOCS, None, td, consolidate=False)
    return td / "engram_pack.jsonl", td / "brain.json"

def test_prompt_pairs_clean_split():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        from rag_engine.engram.retriever import EngramRetriever
        engrams = EngramRetriever(pack).engrams
        pos, neg = build_prompt_pairs(engrams, "quantum")
        assert pos and neg, f"pos={len(pos)} neg={len(neg)}"
        assert all("quantum" in p.lower() for p in pos)
        assert all("quantum" not in n.lower() for n in neg), "negatives must not contain the concept"
        assert all("qubit" not in n.lower() for n in neg), "shared-token negatives filtered"
        print(f"pairs ok: pos={len(pos)} neg={len(neg)}")

def test_capture_separates_concepts():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        from rag_engine.engram.retriever import EngramRetriever
        engrams = EngramRetriever(pack).engrams
        be = MockBackend(n_embd=64, n_layers=8)
        vecs = capture_all(be, engrams, ["quantum", "gradient"], method="mean-diff")
        assert set(vecs) == {"quantum", "gradient"}
        d = vecs["quantum"]
        assert d.shape == (8, 64) and np.isfinite(d).all()
        # unit-normalized per layer
        assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
        # distinct concepts -> distinct directions (cosine well below 1)
        for L in range(8):
            cos = float(vecs["quantum"][L] @ vecs["gradient"][L])
            assert cos < 0.99, f"concepts should differ (layer {L}: cos={cos:.3f})"
        # PCA method also runs and stays normalized
        vecs_pca = capture_all(be, engrams, ["quantum"], method="pca")
        assert np.allclose(np.linalg.norm(vecs_pca["quantum"], axis=1), 1.0, atol=1e-5)
        print("capture ok: quantum vs gradient separated")

def test_cvec_gguf_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        stats = compile_cortex(pack, brain, td, backend=MockBackend(n_embd=64, n_layers=8),
                               concepts=["quantum", "gradient"], model_hint="qwen3")
        assert stats["concepts"], f"no concepts: {stats}"
        import gguf, gc

        def read_cvec(path):
            """Extract plain values, then release the np.memmap (Windows locks it)."""
            reader = gguf.GGUFReader(str(path))
            dt = [t for t in reader.tensors if "direction." in t.name]
            res = {"names": [t.name for t in reader.tensors],
                   "n_dirs": len(dt), "n_embd": int(dt[0].shape[-1]) if dt else 0}
            del reader, dt
            gc.collect()
            return res

        for g in stats["ggufs"]:
            info = read_cvec(g)
            assert any("direction.0" in n for n in info["names"]), f"direction tensors missing: {info['names']}"
            assert info["n_dirs"] == stats["n_layers"], f"{info['n_dirs']} != {stats['n_layers']}"
            assert info["n_embd"] == stats["n_embd"]
        side = json.loads((pathlib.Path(td) / "cortex_vectors.json").read_text(encoding="utf-8"))
        assert side["model_hint"] == "qwen3" and side["layers"] == list(range(stats["n_layers"]))
        print(f"cvec gguf ok: {len(stats['ggufs'])} files, concepts={stats['concepts']}")

def test_brain_concepts_source():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        concepts = concepts_from_brain(brain, top=6)
        assert isinstance(concepts, list)
        # compile with explicit concepts when brain lacks entities
        stats = compile_cortex(pack, brain, td, backend=MockBackend(), concepts=["gradient"], model_hint="m")
        assert "gradient" in stats["concepts"]
        print(f"concepts ok: brain={concepts}")

if __name__ == "__main__":
    test_prompt_pairs_clean_split()
    test_capture_separates_concepts()
    test_cvec_gguf_roundtrip()
    test_brain_concepts_source()
    print("ALL STEERING TESTS PASS")
