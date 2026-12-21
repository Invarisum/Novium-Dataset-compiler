"""P7 — A-MEM-style LLM enrichment tests + compiler hook."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.enrich import enrich_engrams, parse_llm_json

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups over classical machines."),
    mk("c2", "Neural networks train with gradient descent minimizing the loss over many epochs."),
    mk("c3", "The Novium Runtime ships with a Universal Package Manager and SDK tools."),
]

def test_parse_llm_json_defensive():
    assert parse_llm_json('{"keywords": ["a"]}') == {"keywords": ["a"]}
    assert parse_llm_json('```json\n{"keywords": ["a"]}\n```') == {"keywords": ["a"]}
    assert parse_llm_json('Sure! {"keywords": ["b"], "gist": "x"} hope that helps') == {"keywords": ["b"], "gist": "x"}
    assert parse_llm_json("no json here at all") is None
    assert parse_llm_json("") is None
    assert parse_llm_json('[1,2,3]') is None, "non-dict JSON rejected"
    print("parse ok")

def test_enrich_merges_llm_output_leading():
    traces = [{"id": "eng-x", "text": "Quantum computing uses qubits in superposition.",
               "keywords": ["qubits"], "entities": [], "tags": ["text"], "importance": 0.6}]
    def llm_fn(text):
        return json.dumps({"keywords": ["superposition", "quantum speedup"],
                           "entities": ["Novium"], "tags": ["Physics", "computing"],
                           "gist": "Qubits enable exponential parallelism."})
    out, stats = enrich_engrams(traces, llm_fn=llm_fn)
    assert stats["enriched"] == 1 and stats["llm"] is True
    e = out[0]
    assert e["keywords"][0] == "superposition", "LLM keywords lead"
    assert "qubits" in e["keywords"], "heuristic keywords kept as fallback"
    assert e["entities"] == ["Novium"]
    assert "physics" in e["tags"] and "text" in e["tags"], "tags merged case-insensitively"
    assert e["gist"].startswith("Qubits")
    assert e.get("llm_keywords") is True
    print("merge ok: LLM leads, heuristic fallback kept")

def test_enrich_tolerates_failures():
    traces = [{"id": "eng-1", "text": "Quantum computing uses qubits in superposition.", "keywords": [], "entities": [], "tags": []},
              {"id": "eng-2", "text": "Neural networks train with gradient descent over epochs.", "keywords": [], "entities": [], "tags": []}]
    calls = {"n": 0}
    def llm_fn(text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("llm down")
        return "garbage not json"
    out, stats = enrich_engrams(traces, llm_fn=llm_fn)
    assert stats["enriched"] == 0 and stats["parse_failures"] == 2
    assert out[0]["keywords"] == [] and "gist" not in out[0], "heuristic state untouched on failure"
    print("failure tolerance ok")

def test_noop_without_llm():
    traces = [{"id": "eng-1", "text": "some text", "keywords": [], "entities": [], "tags": []}]
    out, stats = enrich_engrams(traces, llm_fn=None)
    assert stats["llm"] is False and stats["enriched"] == 0
    print("noop ok")

def test_compiler_hook_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        def llm_fn(text):
            return '{"keywords": ["llm-kw"], "tags": ["enriched"], "gist": "LLM gist"}'
        stats = compile_engram(DOCS, None, pathlib.Path(td), consolidate=False, enrich_fn=llm_fn, enrich_max=2)
        assert stats.get("enrichment", {}).get("enriched") == 2, f"cap respected: {stats.get('enrichment')}"
        rows = [json.loads(l) for l in (pathlib.Path(td) / "engram_pack.jsonl").read_text(encoding="utf-8").splitlines()]
        enriched = [r for r in rows if "llm-kw" in r.get("keywords", [])]
        assert len(enriched) == 2, "exactly enrich_max engrams enriched"
        assert any(r.get("gist", "").startswith("LLM gist") for r in rows)
        plain = [r for r in rows if "llm-kw" not in r.get("keywords", [])]
        assert plain, "beyond-cap engrams keep heuristic keywords"
        print(f"compiler hook ok: enriched={len(enriched)}, untouched={len(plain)}")

if __name__ == "__main__":
    test_parse_llm_json_defensive()
    test_enrich_merges_llm_output_leading()
    test_enrich_tolerates_failures()
    test_noop_without_llm()
    test_compiler_hook_end_to_end()
    print("ALL ENRICH TESTS PASS")
