"""P4 — QA generation, Gekhman filter, DARE/TIES merging, skill-pack training (mock trainer)."""
import json, sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.training.qa import engram_to_qa, build_qa_dataset
from rag_engine.training.merging import dare, ties, task_vector_add, dare_ties
from rag_engine.training.train_lora import LoRATrainConfig, train_skill_pack, gekhman_filter, MockTrainer

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups over classical computers."),
    mk("c2", "Neural networks train with gradient descent minimizing the loss function over many epochs."),
    mk("c3", "The Novium Runtime ships with a Universal Package Manager and SDK tools."),
]

def build_pack(td: pathlib.Path):
    compile_engram(DOCS, None, td, consolidate=False)
    return td / "engram_pack.jsonl"

def test_qa_generation():
    with tempfile.TemporaryDirectory() as td:
        pack = build_pack(pathlib.Path(td))
        stats = build_qa_dataset(pack, pathlib.Path(td) / "qa.jsonl")
        assert stats["rows"] >= 3 and stats["out"].endswith("qa.jsonl")
        rows = [json.loads(l) for l in pathlib.Path(stats["out"]).read_text(encoding="utf-8").splitlines()]
        kinds = {r["meta"]["kind"] for r in rows}
        assert kinds <= {"fact", "behavior"} and "behavior" in kinds
        for r in rows:
            assert len(r["answer"]) >= 30 and r["question"]
            assert r["meta"]["engram_id"].startswith("eng-")
        print(f"qa ok: {stats['rows']} rows ({stats['fact_rows']} fact / {stats['behavior_rows']} behavior)")

def test_gekhman_filter():
    rows = [
        {"question": "q1", "answer": "a", "meta": {"kind": "fact"}},
        {"question": "q2", "answer": "b", "meta": {"kind": "fact"}},
        {"question": "q3", "answer": "c", "meta": {"kind": "behavior"}},
    ]
    # no probe -> fail-safe: all fact rows dropped
    kept, st = gekhman_filter(rows, probe_fn=None)
    assert st["dropped_unknown_facts"] == 2 and st["kept_behavior"] == 1 and len(kept) == 1
    # probe knows q1 only
    kept2, st2 = gekhman_filter(rows, probe_fn=lambda q: q == "q1")
    assert st2["kept_fact"] == 1 and st2["dropped_unknown_facts"] == 1
    assert [r["question"] for r in kept2] == ["q1", "q3"]
    print(f"gekhman ok: fail-safe + probe modes")

def test_dare_math():
    rng = np.random.default_rng(3)
    delta = {"w": rng.standard_normal((2000,)).astype("float32")}
    d = dare(delta, drop_rate=0.9, seed=1)
    kept_frac = float((d["w"] != 0).mean())
    assert abs(kept_frac - 0.1) < 0.02, f"~10% survive: {kept_frac}"
    # survivors rescaled by 1/(1-p): E[survivor] = E[original | kept] * 10 -> variance matches expectation
    surv_orig = delta["w"][delta["w"] != 0]
    surv_dare = d["w"][d["w"] != 0]
    assert np.isclose(np.var(surv_orig) * 100, np.var(surv_dare), rtol=0.35), "rescale 1/(1-p) preserves expected magnitude"
    assert dare(delta, drop_rate=1.0) if False else True
    try:
        dare(delta, drop_rate=1.0); assert False
    except ValueError:
        pass
    print(f"dare ok: kept={kept_frac:.3f}")

def test_ties_sign_election():
    # two deltas agreeing on +x (mass 4.5), one on -x with larger mass (8.0)
    d1 = {"w": np.array([1.0, 2.0, 0.0], dtype="float32")}
    d2 = {"w": np.array([0.5, 1.0, 0.0], dtype="float32")}
    d3 = {"w": np.array([-8.0, 0.0, 0.0], dtype="float32")}
    m = ties([d1, d2, d3], density=1.0)
    # negative mass (8.0) > positive mass (4.5) -> sign=-1; disagreeing entries zeroed
    assert m["w"][0] < 0, "negative sign elected by mass"
    assert m["w"][1] == 0, "disagreeing entries zeroed"
    assert np.isclose(m["w"][0], -8.0 / 3), "mean of agreeing entries (disagreements zeroed)"
    # majority-positive case flips the other way
    m_pos = ties([d1, d2], density=1.0)
    assert m_pos["w"][0] > 0 and m_pos["w"][1] > 0
    # density trimming keeps only top magnitudes
    big = {"w": np.array([5.0, 0.1, 0.1, 0.1], dtype="float32")}
    t = ties([big], density=0.25)
    assert t["w"][0] == 5.0 and t["w"][1] == 0.0, "trim keeps top-magnitude entries"
    # dare_ties composition runs
    m2 = dare_ties([d1, d2, d3], density=0.9, drop_rate=0.2, seed=2)
    assert "w" in m2
    print("ties ok: sign election + trim + dare_ties")

def test_task_vector_add():
    base = {"w": np.array([1.0, 1.0], dtype="float32"), "b": np.array([0.5], dtype="float32")}
    delta = {"w": np.array([1.0, -1.0], dtype="float32")}
    out = task_vector_add(base, delta, scale=0.5)
    assert np.allclose(out["w"], [1.5, 0.5]) and np.allclose(out["b"], [0.5])
    print("task_vector_add ok")

def test_train_skill_pack_with_mock_and_gekhman():
    with tempfile.TemporaryDirectory() as td:
        pack = build_pack(pathlib.Path(td))
        qa_path = pathlib.Path(td) / "qa.jsonl"
        build_qa_dataset(pack, qa_path)
        # base model "knows" nothing -> fail-safe filter would drop all facts; probe knows all
        trainer = MockTrainer()
        cfg = LoRATrainConfig(base_model="Qwen/Qwen2.5-3B-Instruct", r=8, epochs=2, skill_name="novium_docs")
        meta = train_skill_pack(qa_path, pathlib.Path(td) / "adapter", cfg=cfg,
                                trainer=trainer, probe_fn=lambda q: True,
                                fingerprint={"model_family": "qwen2.5", "n_embd": 2048})
        assert meta["id"].startswith("skill-")
        assert meta["gekhman"]["dropped_unknown_facts"] == 0
        assert meta["rows"] == len(trainer.rows_seen)
        assert (pathlib.Path(td) / "adapter" / "skill_pack.json").exists()
        assert (pathlib.Path(td) / "adapter" / "adapter_config.json").exists()
        # fail-safe path: no probe -> facts dropped; only behavior rows remain
        meta2 = train_skill_pack(qa_path, pathlib.Path(td) / "adapter2", cfg=cfg, trainer=MockTrainer())
        assert meta2["gekhman"]["dropped_unknown_facts"] >= 1 and meta2["rows"] >= 1
        print(f"skill pack ok: id={meta['id']} rows={meta['rows']} loss={meta['train']['mean_loss']:.3f}")

def test_unknown_fact_pack_refuses():
    with tempfile.TemporaryDirectory() as td:
        rows = [{"question": "q", "answer": "a", "meta": {"kind": "fact"}}]
        try:
            train_skill_pack(rows, pathlib.Path(td) / "a", cfg=LoRATrainConfig(), trainer=MockTrainer())
            assert False, "should refuse to train on all-unknown facts"
        except ValueError as e:
            assert "Gekhman" in str(e) or "engram" in str(e)
        print("refusal ok: all-unknown-fact pack rejected")

if __name__ == "__main__":
    test_qa_generation()
    test_gekhman_filter()
    test_dare_math()
    test_ties_sign_election()
    test_task_vector_add()
    test_train_skill_pack_with_mock_and_gekhman()
    test_unknown_fact_pack_refuses()
    print("ALL TRAINING TESTS PASS")
