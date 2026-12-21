"""Surgical fact edits (Plan P6) — EXPERIMENTAL, gated.

Numpy surrogate of the AlphaEdit/MEMIT family (arXiv:2410.02355, arXiv:2210.07229):
a rank-one update applied in the **null space of preserved knowledge** so
neighborhood facts survive:

    P  = I - C (CᵀC)⁻¹ Cᵀ          (projector onto null space of preserved keys C)
    W' = W + P (v - W k) kᵀ / (kᵀ P k + eps)

with edit key k -> value v. When k lies outside span(C), W'k = v exactly and
W'c = Wc for every preserved c.

Real-model use requires capturing W/k/v from MLP activations (torch backend
left to the runtime); this module provides the math, the fact ledger extraction
from brain.json, snapshot/rollback, and the eval harness. Per the ICML 2025
position paper, edits are covert and fragile — everything here is OFF unless
`allow_dangerous=True`, single facts only, always with eval + rollback.
"""
import json, time, pathlib, logging
import numpy as np

logger = logging.getLogger("rag_engine")

EDIT_VERSION = "1.0"
_EPS = 1e-8
_REFUSE_REL = 1e-6  # refuse when kᵀPk < 1e-6·‖k‖² (key effectively inside preserved span)


# ---------- fact ledger ----------
def extract_fact_ledger(brain_path, pack_path=None, max_facts: int = 50) -> list[dict]:
    """brain.json concepts + their engram sources -> candidate (subject, relation, object) triples.

    Heuristic v0: subject = entity, relation = 'described_in', object = first
    sentence of a source engram containing the entity. These are EDIT
    CANDIDATES for review — not guaranteed triples.
    """
    import re
    brain = json.loads(pathlib.Path(brain_path).read_text(encoding="utf-8"))
    by_id = {}
    if pack_path and pathlib.Path(pack_path).exists():
        from ..engram.retriever import EngramRetriever
        by_id = {e["id"]: e for e in EngramRetriever(pack_path).engrams}
    ledger = []
    for c in brain.get("concepts", []):
        if c.get("kind") != "entity" or c.get("mentions", 0) < 2:
            continue
        subject = c["name"]
        for eid in c.get("engrams", []):
            e = by_id.get(eid)
            if not e:
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", e.get("text", "")) if s.strip()]
            obj = next((s for s in sents if subject.lower() in s.lower()), None)
            if not obj:
                continue
            src = (e.get("sources") or [{}])[0]
            ledger.append({
                "subject": subject, "relation": "described_in", "object": obj[:300],
                "engram_id": eid, "source_title": src.get("title"), "importance": e.get("importance"),
            })
            if len(ledger) >= max_facts:
                return ledger
    return ledger


# ---------- the edit math ----------
def nullspace_projector(C: np.ndarray) -> np.ndarray:
    """P = I - C (CᵀC)⁻¹ Cᵀ — projects onto the null space of preserved keys (rows of C)."""
    C = np.asarray(C, dtype="float64")
    d = C.shape[1]
    gram = C @ C.T + _EPS * np.eye(C.shape[0])
    return np.eye(d) - C.T @ np.linalg.solve(gram, C)


def apply_edit(W: np.ndarray, k: np.ndarray, v: np.ndarray, preserved: np.ndarray | None = None,
               lam: float = 1.0) -> tuple[np.ndarray, dict]:
    """AlphaEdit-flavored rank-one edit: W' = W + lam * (v - Wk)(Pk)ᵀ / (kᵀPk + eps).

    Returns (W', report). The update direction on the input side is Pk —
    orthogonal to preserved keys — so W'k = v exactly and W'c = Wc for every
    preserved key c.
    """
    W = np.asarray(W, dtype="float64")
    k = np.asarray(k, dtype="float64").reshape(-1)
    v = np.asarray(v, dtype="float64").reshape(-1)
    if k.shape[0] != W.shape[1] or v.shape[0] != W.shape[0]:
        raise ValueError(f"shape mismatch: W{W.shape}, k{k.shape}, v{v.shape}")
    d = W.shape[0]
    if preserved is not None and len(preserved):
        P = nullspace_projector(preserved)
    else:
        P = np.eye(d)
    residual = v - W @ k          # NOT projected: the key side carries the constraint
    Pk = P @ k                    # input direction orthogonal to preserved keys
    denom = float(k @ Pk)
    k_energy = float(k @ k)
    report = {"denom": denom, "lam": lam, "residual_norm": float(np.linalg.norm(residual)),
              "nullspace_protected": preserved is not None and len(preserved) > 0}
    if denom < _REFUSE_REL * k_energy + _EPS:
        # k (numerically) inside the preserved span: editing would corrupt protected knowledge
        report["applied"] = False
        report["reason"] = "edit key inside preserved span (denom≈0) — refusing edit"
        logger.warning("edit refused: key inside preserved span")
        return W.copy(), report
    # Δ = (v - Wk)(Pk)ᵀ / (kᵀPk):  W'k = Wk + (v-Wk)·(kᵀPk)/(kᵀPk) = v exactly,
    # and W'c = Wc for preserved c since (Pk)ᵀc = kᵀ(Pc) = 0.
    delta = np.outer(residual, Pk) / denom
    W2 = W + lam * delta
    report["applied"] = True
    report["delta_frobenius"] = float(np.linalg.norm(delta))
    return W2, report


# ---------- persistence ----------
def snapshot_weights(weights: dict[str, np.ndarray], out_dir) -> str:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"weights_snapshot_{stamp}.npz"
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in weights.items()},
                        _meta=np.array(json.dumps({"version": EDIT_VERSION,
                                                   "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})))
    logger.info(f"weight snapshot -> {path}")
    return str(path)


def rollback_weights(snapshot_path) -> dict[str, np.ndarray]:
    z = np.load(snapshot_path, allow_pickle=True)
    return {k: z[k] for k in z.files if k != "_meta"}


# ---------- eval harness ----------
def eval_edit(W_before: np.ndarray, W_after: np.ndarray, edit_key: np.ndarray, edit_value: np.ndarray,
              preserved: np.ndarray | None = None, tol: float = 0.05) -> dict:
    """The three checks that must pass before an edit is accepted."""
    res = {}
    # 1. the edit reached its target
    hit = float(np.linalg.norm(W_after @ edit_key - edit_value) / (np.linalg.norm(edit_value) + _EPS))
    res["edit_reached"] = hit < tol
    res["edit_rel_error"] = round(hit, 6)
    # 2. preserved knowledge intact
    if preserved is not None and len(preserved):
        C = np.asarray(preserved, dtype="float64")
        before, after = W_before @ C.T, W_after @ C.T
        drift = float(np.max(np.linalg.norm(before - after, axis=0) / (np.linalg.norm(before, axis=0) + _EPS)))
        res["neighborhood_preserved"] = drift < tol
        res["neighborhood_max_drift"] = round(drift, 6)
    else:
        res["neighborhood_preserved"] = None
    res["accepted"] = res["edit_reached"] and (res["neighborhood_preserved"] is not False)
    return res


def edit_with_guardrails(W: np.ndarray, k: np.ndarray, v: np.ndarray, preserved: np.ndarray | None,
                         allow_dangerous: bool = False, lam: float = 1.0) -> dict:
    """Apply + evaluate + snapshot in one gated call. Returns everything for review."""
    if not allow_dangerous:
        raise PermissionError("weight edits are gated: pass allow_dangerous=True (see SMALL_WEIGHTS_RESEARCH.md §5 — "
                              "'Position: Editing LLMs Poses Serious Safety Risks', ICML 2025)")
    W2, report = apply_edit(W, k, v, preserved=preserved, lam=lam)
    ev = eval_edit(W, W2, k, v, preserved=preserved)
    out = {"report": report, "eval": ev, "W": W2}
    if not ev["accepted"]:
        out["W"] = W  # auto-rollback on failed eval
        out["rolled_back"] = True
        logger.warning(f"edit rejected by eval harness, rolled back: {ev}")
    return out
