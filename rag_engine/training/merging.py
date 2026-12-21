"""Task-vector composition (Plan P4 composition leg) — pure numpy.

Skills are weight deltas ("task vectors"); this makes them composable:
- `task_vector_add`: base + scale * delta
- `dare`: Drop And REscale — randomly drop p of the delta, rescale the rest (arXiv:2311.03099)
- `ties`: Trim + Elect sign + Merge — many deltas into one stable merge (arXiv:2306.01708)

`mergekit`'s `dare_ties` = dare preprocessing + ties election. These operate on
state dicts of numpy arrays (torch tensors via .numpy() at the call site).
"""
import numpy as np


def _trim(delta: np.ndarray, density: float) -> np.ndarray:
    """Keep the top-|density| magnitudes, zero the rest."""
    if density >= 1.0:
        return delta
    flat = np.abs(delta).ravel()
    if flat.size == 0:
        return delta
    k = max(1, int(flat.size * density))
    thresh = np.partition(flat, -k)[-k]
    out = np.where(np.abs(delta) >= thresh, delta, 0.0)
    return out


def dare(delta: dict[str, np.ndarray], drop_rate: float = 0.9, seed: int = 0) -> dict[str, np.ndarray]:
    """Randomly drop `drop_rate` of entries, rescale survivors by 1/(1-drop_rate)."""
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate in [0,1)")
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in delta.items():
        a = np.asarray(v, dtype="float32")
        keep = rng.random(a.shape) >= drop_rate
        out[k] = np.where(keep, a / (1.0 - drop_rate), 0.0).astype("float32")
    return out


def ties(deltas: list[dict[str, np.ndarray]], density: float = 0.5) -> dict[str, np.ndarray]:
    """Trim each delta to `density`, elect the sign with the largest total |mass|,
    keep entries agreeing with it, mean them."""
    if not deltas:
        raise ValueError("no deltas to merge")
    keys = set(deltas[0].keys())
    for d in deltas[1:]:
        keys &= set(d.keys())
    out = {}
    for key in keys:
        stack = [np.asarray(d[key], dtype="float64") for d in deltas]
        trimmed = [_trim(s, density) for s in stack]
        pos_mass = sum(np.sum(np.abs(t[t > 0])) for t in trimmed)
        neg_mass = sum(np.sum(np.abs(t[t < 0])) for t in trimmed)
        sign = 1.0 if pos_mass >= neg_mass else -1.0
        agree = [np.where(np.sign(t) == sign, t, 0.0) for t in trimmed]
        mass = sum(np.abs(t).sum() for t in agree)
        if mass == 0:
            out[key] = np.zeros_like(stack[0])
        else:
            out[key] = (sum(agree) / len(agree)).astype("float32")
    return out


def task_vector_add(base: dict[str, np.ndarray], delta: dict[str, np.ndarray], scale: float = 1.0) -> dict[str, np.ndarray]:
    """base + scale * delta (missing base keys are passed through)."""
    out = {}
    for k, v in base.items():
        a = np.asarray(v, dtype="float32")
        if k in delta:
            out[k] = (a + scale * np.asarray(delta[k], dtype="float32")).astype("float32")
        else:
            out[k] = a
    for k, v in delta.items():
        if k not in out:
            out[k] = (scale * np.asarray(v, dtype="float32")).astype("float32")
    return out


def dare_ties(deltas: list[dict[str, np.ndarray]], density: float = 0.5, drop_rate: float = 0.9, seed: int = 0) -> dict:
    """mergekit-style dare_ties: DARE-sparsify each delta, then TIES-elect+merge."""
    return ties([dare(d, drop_rate=drop_rate, seed=seed + i) for i, d in enumerate(deltas)], density=density)
