"""P3 — kNN-LM datastore, entropy gate, blending tests."""
import sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.knnlm import (KNNDatastore, EntropyGate, TokenVocab, KnnDecoder,
                                     blend_probs, build_store_from_pack)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups."),
    mk("c2", "Quantum entanglement links qubits across distance instantly."),
    mk("c3", "Neural networks train with gradient descent minimizing loss over epochs."),
    mk("c4", "Gradient descent optimizes network weights via backpropagation."),
]

def build_with_embeddings(td: pathlib.Path):
    from rag_engine.embeddings.embedder import Embedder
    embs = Embedder(model="tfidf", cache=False).embed([c.text for c in DOCS])
    compile_engram(DOCS, embs, td, consolidate=False)
    r = EngramRetriever(td / "engram_pack.jsonl")
    engrams = r.engrams
    vecs = [e["embedding"] for e in engrams]
    return engrams, vecs

def test_vocab_and_datastore_build():
    with tempfile.TemporaryDirectory() as td:
        engrams, vecs = build_with_embeddings(pathlib.Path(td))
        store = KNNDatastore.build(engrams, vecs, min_count=1)
        assert len(store.keys) == len(engrams)
        assert np.allclose(np.linalg.norm(store.keys, axis=1), 1.0, atol=1e-5)
        assert len(store.vocab) > 5
        assert store.indptr[-1] == len(store.token_ids) == len(store.counts)
        print(f"build ok: {len(store.keys)} keys, vocab={len(store.vocab)}")

def test_query_returns_distribution_favoring_concept_tokens():
    with tempfile.TemporaryDirectory() as td:
        engrams, vecs = build_with_embeddings(pathlib.Path(td))
        store = KNNDatastore.build(engrams, vecs, min_count=1)
        q = np.asarray(vecs[0], dtype="float32")  # the quantum engram
        ids, wts = store.query(q, k=4)
        assert len(ids) > 0 and abs(wts.sum() - 1.0) < 1e-4
        toks = {store.vocab.id2token[int(i)] for i in ids}
        assert "quantum" in toks or "qubits" in toks, f"concept tokens should dominate: {sorted(toks)[:12]}"
        # concept tokens carry the most mass
        mass = {store.vocab.id2token[int(i)]: float(w) for i, w in zip(ids, wts)}
        top = max(mass, key=mass.get)
        assert top in ("quantum", "qubits", "computing", "entanglement"), f"top token: {top}"
        print(f"query ok: top tokens {sorted(mass, key=mass.get, reverse=True)[:5]}")

def test_blend_flips_argmax_when_lam_high():
    vocab = TokenVocab({"apple": 0, "banana": 1, "cherry": 2})
    p_model = np.array([0.1, 0.8, 0.1])
    ids = np.array([0], dtype="int32")   # apple
    wts = np.array([1.0], dtype="float32")
    out_low = blend_probs(p_model, ids, wts, lam=0.1)
    assert out_low.argmax() == 1, "weak kNN keeps model argmax"
    out_high = blend_probs(p_model, ids, wts, lam=0.7)
    assert out_high.argmax() == 0, "strong kNN flips to retrieved token"
    assert abs(out_high.sum() - 1.0) < 1e-9
    # out-of-range ids ignored safely
    out_safe = blend_probs(p_model, np.array([999]), np.array([1.0]), lam=0.5)
    assert abs(out_safe.sum() - 1.0) < 1e-9
    print("blend ok: argmax flips with lam")

def test_entropy_gate_and_decoder():
    with tempfile.TemporaryDirectory() as td:
        engrams, vecs = build_with_embeddings(pathlib.Path(td))
        store = KNNDatastore.build(engrams, vecs, min_count=1)
        V = len(store.vocab) + 2  # a couple of model-only tokens
        gate = EntropyGate(top_prob_tau=0.6)
        dec = KnnDecoder(store, lam=0.5, k=4, gate=gate)
        q = np.asarray(vecs[0], dtype="float32")
        # confident step: gate closed
        conf = np.full(V, -10.0); conf[store.vocab.token2id["banana"] if "banana" in store.vocab.token2id else 0] = 10.0
        out, blended = dec.step(conf, q)
        assert not blended and np.allclose(out, conf)
        # uncertain step: gate opens, kNN mass lands on concept tokens
        unc = np.full(V, -0.5)
        out2, blended2 = dec.step(unc, q)
        assert blended2, "uncertain step should blend"
        p = np.exp(out2 - out2.max()); p /= p.sum()
        top_ids = set(int(i) for i in np.argsort(-p)[:4])
        tok_names = {store.vocab.id2token[i] for i in top_ids if i in store.vocab.id2token}
        assert tok_names, "blended mass should include datastore tokens"
        assert dec.stats["steps"] == 2 and dec.stats["retrieved"] == 1 and dec.stats["blended"] == 1
        print(f"decoder ok: top blended tokens {sorted(tok_names)[:5]}, stats={dec.stats}")

def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        engrams, vecs = build_with_embeddings(pathlib.Path(td))
        store = KNNDatastore.build(engrams, vecs, min_count=1)
        p = store.save(pathlib.Path(td) / "knn" / "store.qk")
        store2 = KNNDatastore.load(p)
        assert store2.keys.shape == store.keys.shape
        assert np.allclose(store2.keys, store.keys, atol=1e-6)
        assert dict(store2.vocab.token2id) == dict(store.vocab.token2id)
        ids1, w1 = store.query(np.asarray(vecs[1], dtype="float32"), k=3)
        ids2, w2 = store2.query(np.asarray(vecs[1], dtype="float32"), k=3)
        assert np.allclose(ids1, ids2) and np.allclose(w1, w2, atol=1e-5)
        print("save/load ok")

def test_build_store_from_pack_helper():
    with tempfile.TemporaryDirectory() as td:
        engrams, vecs = build_with_embeddings(pathlib.Path(td))
        out = build_store_from_pack(pathlib.Path(td) / "engram_pack.jsonl", pathlib.Path(td) / "knn" / "s.qk")
        assert pathlib.Path(out).exists() and pathlib.Path(out).stat().st_size > 0
        print(f"helper ok: {pathlib.Path(out).stat().st_size} bytes")

if __name__ == "__main__":
    test_vocab_and_datastore_build()
    test_query_returns_distribution_favoring_concept_tokens()
    test_blend_flips_argmax_when_lam_high()
    test_entropy_gate_and_decoder()
    test_save_load_roundtrip()
    test_build_store_from_pack_helper()
    print("ALL KNNLM TESTS PASS")
