"""P5 — prompt distillation tests (numpy surrogate loop)."""
import sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.training.distill_prompt import (LinearSurrogateBackend, distill_domain,
                                                load_soft_prompt, _kl)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups."),
    mk("c2", "Neural networks train with gradient descent minimizing the loss over epochs."),
    mk("c3", "The Novium Runtime ships with a Universal Package Manager and SDK."),
]

def test_surrogate_converges_to_teacher():
    # vocab == dim -> W is full rank, every teacher is reachable (a faithful
    # surrogate for the real loop; a rank-deficient W would impose a KL floor)
    be = LinearSurrogateBackend(vocab_size=16, dim=16, seed=0)
    teachers = []
    for tok in (3, 11, 14):
        t = np.full(16, -2.0); t[7] = 3.0; t[tok] = 4.0
        teachers.append(t)
    # forward-KL optimum for a single student over E_i[KL(t_i || s)] is the
    # MIXTURE distribution mean_i softmax(t_i) — measure against that
    from rag_engine.training.distill_prompt import _softmax
    mixture = np.log(_softmax(np.stack(teachers)).mean(axis=0))
    prefix0 = np.random.default_rng(1).standard_normal((8, 16)) * 0.05
    kl0 = _kl(mixture, be.student_logits(prefix0))
    prefix, hist = be.optimize(prefix0, teachers, steps=1500, lr=1.0)
    kl1 = _kl(mixture, be.student_logits(prefix))
    assert kl1 < kl0 / 4.0, f"KL vs mixture must drop: {kl0:.4f} -> {kl1:.4f}"
    s = be.student_logits(prefix)
    top_student = set(np.argsort(-s)[:3].tolist())
    assert 7 in top_student, f"shared token must dominate student: {np.argsort(-s)[:5]}"
    assert hist[-1] < hist[0]
    print(f"surrogate ok: KL {kl0:.4f} -> {kl1:.4f} ({kl0/max(kl1,1e-9):.1f}x)")

def test_distill_domain_artifact():
    with tempfile.TemporaryDirectory() as td:
        pack = pathlib.Path(td) / "engram_pack.jsonl"
        compile_engram(DOCS, None, pack.parent, consolidate=False)
        stats = distill_domain(pack, pathlib.Path(td) / "soft_prompts", domain="novium_docs",
                               n_tokens=8, dim=16, steps=250, lr=0.8)
        assert stats["reduction"] > 1.5, f"KL should shrink, got {stats}"
        art = pathlib.Path(stats["artifact"])
        assert art.exists()
        prefix, meta = load_soft_prompt(art)
        assert prefix.shape == (8, stats["dim"])
        assert meta["domain"] == "novium_docs" and meta["id"].startswith("sp-")
        assert meta["backend"] == "LinearSurrogateBackend"
        assert meta["kl_last"] < meta["kl_first"]
        print(f"distill ok: {stats['domain']} kl {stats['kl_first']:.3f} -> {stats['kl_last']:.3f}")

def test_distill_refuses_empty_pack():
    with tempfile.TemporaryDirectory() as td:
        empty = pathlib.Path(td) / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        try:
            distill_domain(empty, pathlib.Path(td) / "sp", steps=10)
            assert False, "should refuse with no engrams"
        except ValueError:
            pass
        print("refusal ok")

if __name__ == "__main__":
    test_surrogate_converges_to_teacher()
    test_distill_domain_artifact()
    test_distill_refuses_empty_pack()
    print("ALL DISTILL TESTS PASS")
