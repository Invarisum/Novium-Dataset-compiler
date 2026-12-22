"""Knowledge-equivalence eval harness tests (mock generate_fn — no GGUF needed)."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.evaluation.knowledge_eval import (run_eval, build_eval_questions, compare_models,
                                                  build_contexts, _grade_lexical, write_report)
from rag_engine.retrieval.strategies import RagRegistry

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups over classical machines.", idx=0),
    mk("c2", "Quantum entanglement links qubits across distance instantly and securely.", idx=1),
    mk("c3", "The Novium Runtime ships with a Universal Package Manager and SDK tools for developers.", idx=2),
    mk("c4", "Neural networks train with gradient descent minimizing the loss over many epochs.", idx=3),
]

def build(td: pathlib.Path):
    from rag_engine.vectorstore.exporter import export_jsonl
    compile_engram(DOCS, None, td, consolidate=False)
    export_jsonl(DOCS, None, td / "rag_dataset.jsonl")
    return td / "engram_pack.jsonl"

def test_grade_lexical():
    assert _grade_lexical("qubits superposition exponential speedups", "qubits use superposition for speedups") > 0.4
    assert _grade_lexical("qubits superposition", "completely unrelated words here") == 0.0
    print("grading ok")

def test_questions_built_from_facts():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        qs = build_eval_questions(pack, n=10)
        assert qs, "fact questions should be built"
        for q in qs:
            assert q["question"] and q["reference"] and q["engram_id"].startswith("eng-")
        print(f"questions ok: {len(qs)} fact questions")

def test_contexts_are_built_and_nonempty():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        qs = build_eval_questions(pack, n=10)
        reg = RagRegistry(td, resource_mode="tiny")
        ctx = build_contexts(reg, qs, strategy="compression", k=3)
        nonempty = [v for v in ctx.values() if v]
        assert nonempty, "compression strategy should produce context for fact questions"
        assert all("Answer using ONLY these notes" in v for v in nonempty)
        print(f"contexts ok: {len(nonempty)}/{len(ctx)} questions get context")

def test_run_eval_measures_lift():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        # mock model: bare = wrong (hallucinated answer), with context = parrots reference.
        # This simulates the expected behavior: substrate provides the knowledge.
        def gen_fn(prompt):
            if "### Notes:" in prompt:
                # grounded answering: quote the relevant note (what a small model
                # with good retrieval actually does)
                notes = prompt.split("### Notes:")[1].split("### Question")[0]
                line = next((l for l in notes.splitlines() if l.strip().startswith("- ")), "")
                return " ".join(line.replace("- ", "").split()[:18])
            return "I do not know."  # bare model knows nothing (0.6B native on this domain)
        rep = run_eval(td, generate_fn=gen_fn, strategy="compression", k=3, n=20)
        assert rep["n_questions"] > 0
        assert rep["substrate_accuracy"] > rep["bare_accuracy"], \
            f"substrate should lift accuracy: {rep['bare_accuracy']} -> {rep['substrate_accuracy']}"
        assert rep["knowledge_lift"] > 0
        assert rep["avg_context_tokens"] < 500, "context bill must stay tiny"
        print(f"lift ok: bare={rep['bare_accuracy']} substrate={rep['substrate_accuracy']} "
              f"lift={rep['knowledge_lift']} ctx_tokens={rep['avg_context_tokens']}")

def test_equivalence_verdict():
    # small+substrate within 10pts of big-bare -> equivalent
    rep = {"substrate_accuracy": 0.75}
    v1 = compare_models(rep, 0.80)
    assert v1["equivalent"] and v1["verdict"] == "equivalent-within-10pts"
    v2 = compare_models({"substrate_accuracy": 0.95}, 0.80)
    assert v2["verdict"] == "small_wins"
    v3 = compare_models({"substrate_accuracy": 0.40}, 0.80)
    assert not v3["equivalent"] and v3["verdict"] == "big_wins"
    print(f"verdict ok: parity/edge/loss cases")

def test_report_written():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        def gen_fn(prompt):
            return "According to the notes, qubits." if "### Notes:" in prompt else "unknown"
        rep = run_eval(td, generate_fn=gen_fn, strategy="compression", k=3, n=10)
        path = write_report(rep, pathlib.Path(td) / "report.json")
        r = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        assert "knowledge_lift" in r and len(r["rows"]) <= 20
        print(f"report ok: {path}")

def test_requires_generate_fn():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        try:
            run_eval(td, generate_fn=None)
            assert False, "must require generate_fn"
        except ValueError as e:
            assert "generate_fn" in str(e)
        print("guard ok")

if __name__ == "__main__":
    test_grade_lexical()
    test_questions_built_from_facts()
    test_contexts_are_built_and_nonempty()
    test_run_eval_measures_lift()
    test_equivalence_verdict()
    test_report_written()
    test_requires_generate_fn()
    print("ALL KNOWLEDGE EVAL TESTS PASS")
