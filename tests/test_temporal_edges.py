"""D3 Temporal edges / supersession (Zep-Graphiti-style): 3-entry chain fixture."""
import json, pathlib, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.agent_bridge.compile_agent import compile_agent_memory, run_cycle
from rag_engine.engram.retriever import EngramRetriever

DECISIONS = """\
# Decisions

## 2026-12-20 - Use database A
- id: dec-a
- tags: db, decision
- source: chat
- status: superseded-by dec-b
We chose database A for the metadata store.

## 2026-12-21 - Switch to database B
- id: dec-b
- tags: db, decision
- source: PR #12
- status: superseded-by dec-c
Database A lacked full-text search, so we switched to B.

## 2026-12-22 - Switch to database C
- id: dec-c
- tags: db, decision
- source: PR #15
- status: active
Database B had scaling limits, so we switched to C. Current decision.
"""


def _make_agent_root(td):
    root = pathlib.Path(td)
    mem = root / ".novium" / "memory"
    mem.mkdir(parents=True)
    (mem / "decisions.md").write_text(DECISIONS, encoding="utf-8")
    return root


def _pack(root):
    return root / ".novium" / "engrams" / "engram_pack.jsonl"


def test_compile_carries_superseded_by():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        stats = compile_agent_memory(root, pack_format="jsonl")
        assert stats["engrams"] == 3, stats
        engrams = [json.loads(l) for l in _pack(root).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_id = {e["id"]: e for e in engrams}
        assert by_id["dec-a"]["superseded_by"] == "dec-b"
        assert by_id["dec-b"]["superseded_by"] == "dec-c"
        assert by_id["dec-c"]["superseded_by"] == ""
        assert "dec-a" in by_id["dec-b"]["supersedes"]
        assert "dec-b" in by_id["dec-c"]["supersedes"]
        print("PASS compile carries superseded_by")


def test_recall_returns_chain_head_non_historical():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        compile_agent_memory(root, pack_format="jsonl")
        r = EngramRetriever(_pack(root))
        hits = r.recall("current decision on database", k=5)
        returned = [h["engram"]["id"] for h in hits]
        # only chain head (dec-c) should be returned; dec-a/dec-b are superseded
        assert returned == ["dec-c"], returned
        print("PASS recall chain head", returned)


def test_recall_historical_finds_old_entries():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        compile_agent_memory(root, pack_format="jsonl")
        r = EngramRetriever(_pack(root))
        hits = r.recall("history of database decisions why did we switch", k=5)
        returned = [h["engram"]["id"] for h in hits]
        # historical query: old entries still discoverable
        assert "dec-a" in returned, returned
        assert "dec-b" in returned, returned
        assert "dec-c" in returned, returned
        print("PASS historical recall", returned)


def test_cycle_prunes_dead_chains():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        compile_agent_memory(root, pack_format="jsonl")
        rep = run_cycle(root)
        # dec-a and dec-b are superseded and never touched -> dead chains pruned
        assert rep.get("prune_dead_chains", {}).get("pruned_dead_chains", 0) == 2, rep
        print("PASS cycle prunes dead chains", rep)


if __name__ == "__main__":
    test_compile_carries_superseded_by()
    test_recall_returns_chain_head_non_historical()
    test_recall_historical_finds_old_entries()
    test_cycle_prunes_dead_chains()
    print("ALL TEMPORAL EDGE TESTS PASSED")
