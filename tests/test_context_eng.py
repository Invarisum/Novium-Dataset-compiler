"""Context-utilization mechanics tests: u-shape ordering, compression, templates, eval."""
import sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.context import build_context, context_for_query
from rag_engine.evaluation.context_eval import plant_facts, eval_position_utilization, novium_vs_stuffed

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

def hits_by_act(texts_acts):
    return [{"engram": {"id": f"eng-{i}", "type": "semantic", "text": t, "importance": 0.5,
                        "sources": [{"title": f"f{i}.md"}]},
             "activation": a} for i, (t, a) in enumerate(texts_acts)]

def test_ushape_puts_best_first_second_best_last():
    hits = hits_by_act([("A text", 0.9), ("B text", 0.85), ("C text", 0.7), ("D text", 0.6), ("E text", 0.5)])
    ctx, stats = build_context(hits, budget_tokens=500, order="u-shape")
    ids = [p["id"] for p in stats["positions"]]
    assert ids[0] == "eng-0", "best engram first (primacy)"
    assert ids[-1] == "eng-1", "second-best last (recency)"
    assert ids[1] == "eng-2", "middle descending"
    print(f"u-shape ok: order={ids}")

def test_activation_order_unchanged_default():
    hits = hits_by_act([("A", 0.9), ("B", 0.8), ("C", 0.7)])
    ctx, stats = build_context(hits, budget_tokens=500)
    ids = [p["id"] for p in stats["positions"]]
    assert ids == ["eng-0", "eng-1", "eng-2"]
    print("default order ok")

def test_compression_shrinks_bill_and_keeps_relevant_sentence():
    long_text = ("Quantum computing uses qubits in superposition for speedups. "
                 "The weather today is sunny with mild winds across the region. "
                 "Gradual rollout of the feature happened last spring across teams. "
                 "Entanglement links qubits across distance instantly and securely. "
                 "The office cafeteria serves lunch from noon until two.")
    hits = hits_by_act([(long_text, 0.9)])
    q = "how do qubits achieve entanglement"
    ctx_c, stats_c = build_context(hits, budget_tokens=500, query=q, compress=True, compress_sents=2)
    ctx_f, stats_f = build_context(hits, budget_tokens=500)
    assert stats_c["tokens"] < stats_f["tokens"], "compressed bill must be smaller"
    assert "cafeteria" not in ctx_c, "irrelevant sentences dropped"
    assert "entanglement" in ctx_c.lower(), "relevant sentence kept"
    print(f"compression ok: {stats_f['tokens']} -> {stats_c['tokens']} tokens")

def test_minimal_template_shorter():
    hits = hits_by_act([("Some fact text about things.", 0.9)])
    ctx_def, s_def = build_context(hits, budget_tokens=500)
    ctx_min, s_min = build_context(hits, budget_tokens=500, template="minimal")
    assert len(ctx_min) < len(ctx_def) and ctx_min.startswith("Notes:")
    print(f"template ok: default {len(ctx_def)} -> minimal {len(ctx_min)} chars")

def test_position_map_recorded():
    hits = hits_by_act([("A", 0.9), ("B", 0.8)])
    ctx, stats = build_context(hits, budget_tokens=500)
    assert len(stats["positions"]) == 2
    assert all({"slot", "id", "activation", "tokens", "chars"} <= set(p) for p in stats["positions"])
    print("position map ok")

def test_live_ushape_via_context_for_query():
    with tempfile.TemporaryDirectory() as td:
        docs = [
            mk("c1", "Quantum computing uses qubits in superposition for exponential speedups.", idx=0),
            mk("c2", "Quantum entanglement links qubits across distance instantly.", idx=1),
            mk("c3", "The cafeteria menu includes pasta and salad on tuesdays.", idx=2),
        ]
        compile_engram(docs, None, td, consolidate=False)
        ctx, stats = context_for_query(pathlib.Path(td) / "engram_pack.jsonl", "quantum qubits entanglement",
                                       k=3, order="u-shape")
        assert stats["positions"], "live u-shape positions recorded"
        print(f"live u-shape ok: {len(stats['positions'])} engrams ordered")

def test_planted_context_layout():
    distractors = [f"Distractor number {i} with unrelated words." for i in range(10)]
    planted = {"start": "FACT-ALPHA is at the start.",
               "middle": "FACT-BRAVO sits in the middle.",
               "end": "FACT-CHARLIE ends it."}
    ctx, meta = plant_facts(planted, distractors, distractor_repeat=4)
    p0 = ctx.find("FACT-ALPHA")
    p1 = ctx.find("FACT-BRAVO")
    p2 = ctx.find("FACT-CHARLIE")
    assert 0 <= p0 < p1 < p2, "facts planted in start/middle/end order"
    assert p0 < len(ctx) * 0.3 and p2 > len(ctx) * 0.7, "start/end actually near the edges"
    print(f"planting ok: {meta['n_lines']} lines, ctx {len(ctx)} chars")

def test_position_utilization_with_mock():
    # mock model that only "reads" the first and last lines of the notes
    def edge_reader(prompt):
        notes = prompt.split("Notes:")[1].split("Answer the question")[0]
        lines = [l for l in notes.splitlines() if l.strip().startswith("- ")]
        return lines[0] + " " + lines[-1] if lines else ""
    qs = {
        "start": {"question": "what is alpha?", "fact": "The alpha protocol requires two keys."},
        "middle": {"question": "what is bravo?", "fact": "The bravo cache invalidates hourly."},
        "end": {"question": "what is charlie?", "fact": "The charlie daemon logs to disk."},
    }
    distractors = [f"Unrelated distractor sentence number {i}." for i in range(12)]
    rep = eval_position_utilization(qs, edge_reader, distractors, distractor_repeat=4)
    assert rep["utilization_by_position"]["start"] == 1.0, "edge reader finds start"
    assert rep["utilization_by_position"]["end"] == 1.0, "edge reader finds end"
    assert rep["utilization_by_position"]["middle"] == 0.0, "edge reader misses middle"
    print(f"mock utilization ok: {rep['utilization_by_position']}")

def test_novium_vs_stuffed_head_to_head():
    # windowed reader: reads only the first 15 lines of any context (fixed
    # attention budget). Novium's tiny bill keeps ALL facts inside the window;
    # the stuffed regime buries the end fact beyond it.
    def windowed_reader(prompt):
        notes = prompt.split("Notes:")[1].split("Answer the question")[0]
        lines = [l for l in notes.splitlines() if l.strip().startswith("- ")]
        return " ".join(lines[:15])
    qs = {
        "start": {"question": "what is alpha?", "fact": "The alpha protocol requires two keys."},
        "middle": {"question": "what is bravo?", "fact": "The bravo cache invalidates hourly."},
        "end": {"question": "what is charlie?", "fact": "The charlie daemon logs to disk."},
    }
    distractors = [f"Unrelated distractor sentence {i} with padding words." for i in range(10)]
    res = novium_vs_stuffed(qs, windowed_reader, distractors, stuffed_repeat=30)
    nov_util = res["novium_context"]["overall"]
    stf_util = res["stuffed_context"]["overall"]
    assert nov_util > stf_util, f"novium regime should utilize more: {nov_util} vs {stf_util}"
    assert res["stuffed_context"]["avg_context_tokens"] > res["novium_context"]["avg_context_tokens"] * 3
    print(f"head-to-head ok: novium util={nov_util} ({res['novium_context']['avg_context_tokens']} tok) "
          f"vs stuffed util={stf_util} ({res['stuffed_context']['avg_context_tokens']} tok)")

if __name__ == "__main__":
    test_ushape_puts_best_first_second_best_last()
    test_activation_order_unchanged_default()
    test_compression_shrinks_bill_and_keeps_relevant_sentence()
    test_minimal_template_shorter()
    test_position_map_recorded()
    test_live_ushape_via_context_for_query()
    test_planted_context_layout()
    test_position_utilization_with_mock()
    test_novium_vs_stuffed_head_to_head()
    print("ALL CONTEXT ENG TESTS PASS")
