"""All kinds of RAG + engram — strategy registry tests (Christmas goal)."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.retrieval.strategies import (RagRegistry, bench, MemoryGraph, rrf_fuse_ids,
                                             _personalized_pagerank, RESOURCE_MODES)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups over classical machines.", idx=0),
    mk("c2", "Quantum entanglement links qubits across distance instantly and securely.", idx=1),
    mk("c3", "Neural networks train with gradient descent minimizing the loss over many epochs.", idx=2),
    mk("c4", "Gradient descent optimizes network weights via backpropagation step by step.", idx=3),
    mk("c5", "The Novium Runtime ships with a Universal Package Manager and SDK tools for developers.", idx=4),
]

def build_artifacts(td: pathlib.Path):
    """Realistic artifact set: corpus jsonl + engram pack + brain (what the pipeline emits)."""
    from rag_engine.embeddings.embedder import Embedder
    from rag_engine.vectorstore.exporter import export_jsonl
    embs = Embedder(model="tfidf", cache=False).embed([c.text for c in DOCS])
    compile_engram(DOCS, embs, td, consolidate=False)
    export_jsonl(DOCS, embs, td / "rag_dataset.jsonl")
    return td

def test_registry_availability():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="low")
        avail = reg.available()
        for expected in ("bm25", "naive_vector", "hybrid", "rag_fusion", "hyde", "decompose",
                         "parent_child", "compression", "graph_rag", "hipporag", "ensemble",
                         "engram", "engram_rag", "adaptive"):
            assert expected in avail, f"{expected} missing from {avail}"
        print(f"registry ok: {len(avail)} strategies available")

def test_each_strategy_returns_relevant_hit():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="low")
        for name in reg.available():
            hits = reg.retrieve(name, "quantum qubits superposition", k=3)
            assert isinstance(hits, list), f"{name} returned {type(hits)}"
            assert hits, f"{name} returned no hits"
            top_text = " ".join(h.get("text", "").lower() for h in hits[:2])
            assert "quantum" in top_text or "qubit" in top_text, \
                f"{name} top hits irrelevant: {[h.get('title') for h in hits]}"
        print(f"relevance ok: all {len(reg.available())} strategies rank quantum content top-2")

def test_strategy_markers():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="low")
        fused = reg.retrieve("rag_fusion", "quantum computing", k=3)
        assert all("variants" in h for h in fused), "fusion tags variant count"
        dec = reg.retrieve("decompose", "quantum computing and gradient descent then compare", k=4)
        assert all(h.get("sub_queries", 0) >= 2 for h in dec), "decompose reports sub-queries"
        parent = reg.retrieve("parent_child", "novium runtime package manager", k=3)
        assert all("n_chunks" in h for h in parent)
        comp = reg.retrieve("compression", "qubits superposition", k=3)
        assert all("." in h["text"].rstrip(".") or len(h["text"]) < 400 for h in comp), "compressed to sentence level"
        print("markers ok: fusion/decompose/parent/compression tagged")

def test_hybrid_fusion_beats_single_leg_on_multi_concept():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="balanced")
        q = "quantum entanglement and gradient descent"
        bm_hits = reg.retrieve("bm25", q, k=3)
        hy_hits = reg.retrieve("hybrid", q, k=3)
        ens_hits = reg.retrieve("ensemble", q, k=3)
        # both concepts should appear in hybrid/ensemble top-3, single-leg may miss one
        def covers(hits, words):
            txt = " ".join(h.get("text", "").lower() for h in hits)
            return sum(1 for w in words if w in txt)
        words = ("quantum", "entanglement", "gradient", "descent")
        assert covers(ens_hits, words) >= covers(bm_hits, words), "ensemble should cover >= bm25 alone"
        assert covers(hy_hits, words) >= 2
        print(f"fusion ok: coverage bm25={covers(bm_hits, words)} hybrid={covers(hy_hits, words)} ensemble={covers(ens_hits, words)}")

def test_adaptive_routing():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="low")
        adaptive = reg.get("adaptive")
        assert adaptive.route("how do I install the runtime") in ("engram", "hybrid")
        assert adaptive.route("quantum entanglement and gradient descent then which is faster for training") == "decompose"
        assert adaptive.route("qubits?") == "compression"
        assert adaptive.route("what is a qubit") == "hybrid"
        hits = reg.retrieve("adaptive", "how to use the novium runtime", k=3)
        assert hits and all("routed_to" in h for h in hits)
        print("adaptive ok: routing table verified")

def test_memory_graph_and_ppr():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        reg = RagRegistry(td, resource_mode="low")
        graph = reg.artifacts["graph"]
        # this corpus has no repeated entities -> brain concepts empty; the graph
        # must still be navigable via keyword/entity node terms (fallback path)
        matched = graph.match_concepts("quantum entanglement qubits", n=4)
        assert matched, "node-term fallback should match query terms"
        seeds = {}
        for c in matched:
            for node in (c, f"ent:{c.lower()}", f"ent:kw:{c.lower()}"):
                if node in graph.adj:
                    seeds[node] = 1.0
        assert seeds, "matched concepts should seed the graph"
        scores = graph.ppr(seeds)
        assert scores and sum(scores.values()) <= 1.0 + 1e-6
        engram_nodes = [n for n in scores if n.startswith("eng-") and scores[n] > 0]
        assert engram_nodes, "PPR mass must reach engram nodes"
        # rrf_fuse_ids handles mixed id types
        fused = rrf_fuse_ids([[("mem", "eng-a"), 3], [3, 1]], k=60)
        assert fused[("mem", "eng-a")] > 0 and fused[3] > 0
        print(f"graph+PPR ok: {len(scores)} nodes scored, {len(engram_nodes)} engrams reached")

def test_resource_modes_scale_cost():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        tiny = RagRegistry(td, resource_mode="tiny")
        full = RagRegistry(td, resource_mode="full")
        assert tiny.budget["k"] < full.budget["k"]
        assert tiny.budget["tfidf_features"] < full.budget["tfidf_features"]
        hits_t = tiny.retrieve("hybrid", "quantum qubits", k=None)
        hits_f = full.retrieve("hybrid", "quantum qubits", k=None)
        assert len(hits_t) <= len(hits_f)
        print(f"resource modes ok: tiny k={tiny.budget['k']} vs full k={full.budget['k']}")

def test_graceful_when_artifacts_missing():
    with tempfile.TemporaryDirectory() as td:  # empty dir — no artifacts at all
        reg = RagRegistry(td, resource_mode="low")
        assert reg.available() == ["adaptive"], f"only adaptive should survive: {reg.available()}"
        # engram-only dir: corpus strategies unavailable
        td2 = tempfile.mkdtemp()
        compile_engram(DOCS, None, pathlib.Path(td2), consolidate=False)
        reg2 = RagRegistry(td2, resource_mode="low")
        avail2 = reg2.available()
        assert "engram" in avail2 and "hybrid" not in avail2
        hits = reg2.retrieve("engram", "gradient descent", k=2)
        assert hits
        print(f"graceful ok: empty={[reg.available()]}, engram-only={avail2}")

def test_bench_reports_resources():
    with tempfile.TemporaryDirectory() as td:
        build_artifacts(pathlib.Path(td))
        rows = bench(td, resource_mode="tiny", k=3)
        assert rows, "bench produced rows"
        for r in rows:
            assert r["latency_ms_avg"] >= 0 and r["peak_ram_mb"] >= 0 and r["context_tokens_avg"] >= 0
            assert r["resource_mode"] == "tiny"
        fastest = rows[0]["strategy"]
        total_ram = max(r["peak_ram_mb"] for r in rows)
        print(f"bench ok: {len(rows)} strategies, fastest={fastest}, peak RAM={total_ram:.2f} MB")

if __name__ == "__main__":
    test_registry_availability()
    test_each_strategy_returns_relevant_hit()
    test_strategy_markers()
    test_hybrid_fusion_beats_single_leg_on_multi_concept()
    test_adaptive_routing()
    test_memory_graph_and_ppr()
    test_resource_modes_scale_cost()
    test_graceful_when_artifacts_missing()
    test_bench_reports_resources()
    print("ALL STRATEGY TESTS PASS")
