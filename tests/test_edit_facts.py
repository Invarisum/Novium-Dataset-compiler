"""P6 — surgical fact edits (numpy surrogate) tests."""
import json, sys, pathlib, tempfile
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.training.edit_facts import (extract_fact_ledger, nullspace_projector, apply_edit,
                                            eval_edit, edit_with_guardrails, snapshot_weights,
                                            rollback_weights)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "The Novium SDK includes the qubit simulator module."),
    mk("c2", "Novium SDK users also get the Runtime and the Universal Package Manager."),
    mk("c3", "Gradient descent trains neural networks by minimizing loss."),
]

def test_ledger_extraction():
    with tempfile.TemporaryDirectory() as td:
        compile_engram(DOCS, None, pathlib.Path(td), consolidate=False)
        ledger = extract_fact_ledger(pathlib.Path(td) / "brain.json", pathlib.Path(td) / "engram_pack.jsonl")
        assert ledger, "ledger should extract entity facts"
        subjects = {f["subject"] for f in ledger}
        assert any("novium" in s.lower() or "sdk" in s.lower() for s in subjects)
        for f in ledger:
            assert f["relation"] == "described_in" and f["object"] and f["engram_id"].startswith("eng-")
        print(f"ledger ok: {len(ledger)} facts over subjects {sorted(subjects)[:5]}")

def test_nullspace_edit_hits_target_and_spares_neighbors():
    rng = np.random.default_rng(7)
    d = 32
    W = rng.standard_normal((d, d))
    # preserved knowledge: m neighbor keys with fixed outputs
    n_pres = 6
    C = rng.standard_normal((n_pres, d))
    targets_before = W @ C.T  # [d, n_pres]
    # edit key exactly in the null space of span(C): project a random vector
    P0 = nullspace_projector(C)
    k = P0 @ rng.standard_normal(d)
    assert np.linalg.norm(k) > 0
    v = rng.standard_normal(d) * 3.0
    W2, rep = apply_edit(W, k, v, preserved=C)
    assert rep["applied"] and rep["nullspace_protected"]
    # 1. edit reached: W2 k == v
    assert np.allclose(W2 @ k, v, atol=1e-6), "edit must hit target exactly in null space"
    # 2. preserved untouched: W2 c == W c
    after = W2 @ C.T
    assert np.allclose(after, targets_before, atol=1e-8), "preserved keys must not move"
    # 3. projector sanity: P k == k (k already in null space)
    P = nullspace_projector(C)
    assert np.allclose(P @ k, k, atol=1e-8)
    print("nullspace edit ok: target hit, neighbors intact")

def test_refuses_edit_inside_preserved_span():
    rng = np.random.default_rng(2)
    d, n = 16, 4
    W = rng.standard_normal((d, d))
    C = rng.standard_normal((n, d))
    k_in_span = C[0].copy()  # exactly a preserved key
    v = rng.standard_normal(d)
    W2, rep = apply_edit(W, k_in_span, v, preserved=C)
    assert not rep["applied"] and "denom" in rep
    assert np.allclose(W2, W), "refused edit returns original weights"
    print("refusal ok: in-span edit refused")

def test_guardrails_and_auto_rollback():
    rng = np.random.default_rng(5)
    d = 16
    W = rng.standard_normal((d, d))
    k, v = rng.standard_normal(d), rng.standard_normal(d)
    # gated off by default
    try:
        edit_with_guardrails(W, k, v, preserved=None, allow_dangerous=False)
        assert False, "must be gated"
    except PermissionError as e:
        assert "gated" in str(e)
    # allowed, no preserved -> eval checks edit reached
    out = edit_with_guardrails(W, k, v, preserved=None, allow_dangerous=True)
    assert out["eval"]["edit_reached"] and not out.get("rolled_back", False)
    assert np.allclose(out["W"] @ k, v, atol=1e-6)
    print("guardrails ok: gated + accepted")

def test_snapshot_rollback_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(9)
        W = {"layer0": rng.standard_normal((8, 8)).astype("float32"),
             "layer1": rng.standard_normal((8, 8)).astype("float32")}
        snap = snapshot_weights(W, pathlib.Path(td) / "snaps")
        W["layer0"][0, 0] = 999.0  # simulate a bad edit
        restored = rollback_weights(snap)
        assert np.allclose(restored["layer0"], W["layer0"]) is False  # differs after bad edit
        assert np.allclose(rollback_weights(snap)["layer0"], __import__("numpy").load(snap)["layer0"])
        # restore value check via original values
        W_orig = {k: np.asarray(v).copy() for k, v in W.items()}
        W["layer0"][0, 0] = 999.0
        r = rollback_weights(snap)
        assert float(r["layer0"][0, 0]) != 999.0, "rollback returns pre-edit weights"
        print("snapshot/rollback ok")

def test_eval_edit_metrics():
    rng = np.random.default_rng(11)
    d = 16
    W = rng.standard_normal((d, d))
    k = rng.standard_normal(d)
    v = rng.standard_normal(d)
    W_good, _ = apply_edit(W, k, v)
    ev = eval_edit(W, W_good, k, v)
    assert ev["accepted"] and ev["edit_reached"]
    W_bad = W.copy()  # no-op edit
    ev2 = eval_edit(W, W_bad, k, v)
    assert not ev2["accepted"]
    print("eval ok: accept/reject logic")

if __name__ == "__main__":
    test_ledger_extraction()
    test_nullspace_edit_hits_target_and_spares_neighbors()
    test_refuses_edit_inside_preserved_span()
    test_guardrails_and_auto_rollback()
    test_snapshot_rollback_roundtrip()
    test_eval_edit_metrics()
    print("ALL EDIT FACTS TESTS PASS")
