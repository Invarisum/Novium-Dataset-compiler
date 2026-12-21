"""P1 — engram-in-context assembly tests."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.context import build_context, context_for_query

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Neural networks train with gradient descent over many epochs to minimize the loss function."),
    mk("c2", "Quantum computing uses qubits in superposition for exponential speedups over classical bits."),
    mk("c3", "The Novium Runtime ships with the Universal Package Manager and the SDK."),
]

def build(td: pathlib.Path):
    compile_engram(DOCS, None, td, consolidate=False)
    return td / "engram_pack.jsonl"

def test_context_orders_by_activation_and_budgets():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        r = EngramRetriever(pack)
        hits = r.recall("gradient descent neural network training", k=3)
        ctx, stats = build_context(hits, budget_tokens=400)
        assert "Recalled memory" in ctx and "do not invent" in ctx
        assert stats["used"] >= 1
        assert stats["tokens"] <= 400
        # top engram must be the gradient-descent one (highest activation)
        assert "gradient descent" in ctx.split("[1]")[1].split("[2]")[0]
        print(f"order+budget ok: used={stats['used']} tokens={stats['tokens']}")

def test_context_dedup_and_floor():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        r = EngramRetriever(pack)
        hits = r.recall("quantum qubits", k=3)
        # duplicate the top hit — must be collapsed
        hits2 = hits + [dict(hits[0])]
        ctx, stats = build_context(hits2, budget_tokens=2000)
        assert stats["skipped_dedup"] >= 1
        # activation floor: below-min hits skipped
        hits3 = [dict(h, activation=0.01) for h in hits]
        ctx3, stats3 = build_context(hits3, budget_tokens=2000)
        assert stats3["used"] == 0 and stats3["skipped_low_activation"] == len(hits3)
        print(f"dedup+floor ok: skipped_dedup={stats['skipped_dedup']}")

def test_item_cap_truncates():
    hits = [{"engram": {"type": "semantic", "importance": 0.6, "text": "x" * 3000,
                        "sources": [{"title": "big.md"}]}, "activation": 0.9}]
    ctx, stats = build_context(hits, budget_tokens=5000, item_cap=300)
    assert "…" in ctx and "xxxxx…" in ctx.replace(" ", "")
    assert stats["used"] == 1
    print("item cap ok")

def test_context_for_query_saves_reward_signal():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        ctx, stats = context_for_query(pack, "novium runtime sdk", k=2, save=True)
        rows = [json.loads(l) for l in pack.read_text(encoding="utf-8").splitlines()]
        assert stats["query"] == "novium runtime sdk"
        assert any("last_activation" in e for e in rows), "RL reward persisted for scheduler"
        print(f"one-call ok: used={stats['used']}")

if __name__ == "__main__":
    test_context_orders_by_activation_and_budgets()
    test_context_dedup_and_floor()
    test_item_cap_truncates()
    test_context_for_query_saves_reward_signal()
    print("ALL CONTEXT TESTS PASS")
