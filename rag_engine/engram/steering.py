"""Cortex vectors — steering from memory (Plan P2).

Compiles each brain concept into a **control vector**: contrastive activation
capture (engrams-about-concept vs unrelated engrams) reduced to one direction
per layer. Exports:

- llama.cpp control-vector GGUF (``--control-vector`` native, arch=controlvector)
- ``cortex_vectors.json`` sidecar for non-GGUF consumers

Backends are injectable: ``MockBackend`` (deterministic, tests) and
``TransformersBackend`` (real capture via torch+transformers, lazy import).
"""
import json, pathlib, logging
import numpy as np
from .retriever import EngramRetriever

logger = logging.getLogger("rag_engine")

CVEC_VERSION = "1.0"


# ---------- backends ----------
class MockBackend:
    """Deterministic bag-of-words hash activation surrogate — no torch needed.

    Token hashing maps a text to a unit vector in n_embd; each layer mixes the
    base vector with a layer-specific seeded rotation so per-layer directions
    differ (exercises the per-layer pipeline honestly).
    """

    def __init__(self, n_embd: int = 64, n_layers: int = 8, seed: int = 7):
        self.n_embd, self.n_layers, self.seed = n_embd, n_layers, seed
        rng = np.random.default_rng(seed)
        self._rots = [np.linalg.qr(rng.standard_normal((n_embd, n_embd)))[0] for _ in range(n_layers)]

    def _base(self, text: str) -> np.ndarray:
        v = np.zeros(self.n_embd, dtype="float64")
        for tok in (text or "").lower().split():
            h = int(__import__("hashlib").md5(tok.encode()).hexdigest(), 16)
            v[h % self.n_embd] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def hidden_states(self, texts: list[str], layers: list[int] | None = None) -> np.ndarray:
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        out = np.zeros((len(texts), len(layers), self.n_embd))
        for i, t in enumerate(texts):
            b = self._base(t)
            for j, L in enumerate(layers):
                out[i, j] = self._rots[L % self.n_layers] @ b
        return out


class TransformersBackend:
    """Real capture: mean-pooled hidden states from a HF causal LM (lazy torch)."""

    def __init__(self, model_name: str, device: str | None = None, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype))
        self.model.eval()
        if device:
            self.model.to(device)
        self.n_layers = self.model.config.num_hidden_layers
        self.n_embd = self.model.config.hidden_size

    def hidden_states(self, texts: list[str], layers: list[int] | None = None) -> np.ndarray:
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        want = set(layers)
        collected: dict[int, list] = {L: [] for L in layers}
        with self.torch.no_grad():
            for t in texts:
                enc = self.tok(t, return_tensors="pt", truncation=True, max_length=512)
                hs = self.model(**enc, output_hidden_states=True).hidden_states  # tuple n_layers+1
                for L in want:
                    idx = min(L + 1, len(hs) - 1)  # +1 skips embedding layer, clamp
                    collected[L].append(hs[idx][0].mean(dim=0).float().cpu().numpy())
        return np.stack([np.stack(collected[L]) for L in layers], axis=1)


# ---------- prompt pairs ----------
def _toks(text: str) -> set:
    return {t.lower() for t in (text or "").split() if len(t) > 2}


def build_prompt_pairs(engrams: list[dict], concept: str, max_pos: int = 12, max_neg: int = 12,
                       max_chars: int = 700) -> tuple[list[str], list[str]]:
    """+ = engrams about the concept, − = unrelated engrams (keyword disjoint)."""
    c = concept.lower()
    pos, neg = [], []
    for e in engrams:
        hay = " ".join([e.get("text", "")] + e.get("keywords", []) + e.get("entities", [])).lower()
        (pos if c in hay else neg).append(e)
    # negatives that share the concept's tokens are not clean negatives
    ctoks = _toks(c)
    neg = [e for e in neg if not (_toks(e.get("text", "")) & ctoks)]
    pos = [e.get("text", "")[:max_chars] for e in pos[:max_pos]]
    neg = [e.get("text", "")[:max_chars] for e in neg[:max_neg]]
    return pos, neg


# ---------- reduction ----------
def _reduce(pos_h: np.ndarray, neg_h: np.ndarray, method: str) -> np.ndarray:
    """pos_h/neg_h: [n_pos, n_layers, n_embd] → direction per layer [n_layers, n_embd]."""
    if method == "mean-diff":
        return pos_h.mean(axis=0) - neg_h.mean(axis=0)
    if method == "pca":
        dirs = np.zeros((pos_h.shape[1], pos_h.shape[2]))
        for L in range(pos_h.shape[1]):
            pairs = pos_h[:, L, :] - neg_h[: len(pos_h), L, :]  # [n_pairs, n_embd]
            pairs = pairs - pairs.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(pairs, full_matrices=False)
            dirs[L] = vt[0]
        return dirs
    raise ValueError(f"unknown reduction method: {method}")


def capture_all(backend, engrams: list[dict], concepts: list[str], layers: list[int] | None = None,
                method: str = "mean-diff", min_pos: int = 1) -> dict[str, np.ndarray]:
    """→ {concept: [n_layers, n_embd] float32 directions}."""
    out = {}
    for concept in concepts:
        pos, neg = build_prompt_pairs(engrams, concept)
        if len(pos) < min_pos or not neg:
            logger.warning(f"cortex: concept '{concept}' lacks clean pairs (pos={len(pos)}, neg={len(neg)}), skipped")
            continue
        ph = backend.hidden_states(pos, layers)
        nh = backend.hidden_states(neg, layers)
        d = _reduce(ph, nh, method).astype("float32")
        # normalize per layer so scale lives in the runtime's --control-vector-scaled
        n = np.linalg.norm(d, axis=1, keepdims=True)
        n[n == 0] = 1.0
        out[concept] = (d / n).astype("float32")
    return out


def concepts_from_brain(brain_path, top: int = 12) -> list[str]:
    b = json.loads(pathlib.Path(brain_path).read_text(encoding="utf-8"))
    return [c["name"] for c in b.get("concepts", [])[:top] if c.get("kind") == "entity"]


# ---------- exports ----------
def export_llama_cvec(vectors: dict[str, np.ndarray], out_path, model_hint: str,
                      name: str = "novium_cortex") -> list[str]:
    """Write llama.cpp control-vector GGUF(s) — one file per concept (stackable at runtime).

    Format (PR #5970): arch=controlvector, tensors `direction.N` F32 [n_embd],
    `controlvector.model_hint` for compatibility warning. Returns written paths.
    """
    from gguf import GGUFWriter
    written = []
    for concept, d in vectors.items():
        path = pathlib.Path(out_path).parent / f"cortex_{_safe(concept)}.gguf"
        w = GGUFWriter(str(path), arch="controlvector")
        w.add_string("general.name", f"{name}:{concept}")
        w.add_string("controlvector.model_hint", model_hint)
        w.add_string("controlvector.task_name", concept)
        for L in range(d.shape[0]):
            w.add_tensor(f"direction.{L}", np.ascontiguousarray(d[L], dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        written.append(str(path))
    logger.info(f"Cortex cvec GGUFs -> {written}")
    return written


def export_json_sidecar(vectors: dict[str, np.ndarray], out_path, model_hint: str, layers: list[int]) -> str:
    payload = {
        "version": CVEC_VERSION, "model_hint": model_hint, "layers": layers,
        "method_note": "directions are unit-normalized per layer; apply scale at runtime",
        "vectors": {c: np.round(v, 5).tolist() for c, v in vectors.items()},
    }
    p = pathlib.Path(out_path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(p)
    return str(p)


def _safe(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)[:60]


def compile_cortex(pack_path, brain_path, out_dir, backend=None, concepts: list[str] | None = None,
                   layers: list[int] | None = None, method: str = "mean-diff", model_hint: str = "unknown",
                   top: int = 12) -> dict:
    """Full pipeline: pack+brain → cortex vectors → cvec GGUFs + JSON sidecar."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = EngramRetriever(pack_path)
    engrams = r.engrams
    if not concepts:
        concepts = concepts_from_brain(brain_path, top=top) if pathlib.Path(brain_path).exists() else []
    if not concepts:
        logger.warning("cortex: no concepts found in brain.json")
        return {"concepts": []}
    backend = backend or MockBackend()
    vectors = capture_all(backend, engrams, concepts, layers=layers, method=method)
    if not vectors:
        return {"concepts": []}
    n_layers = next(iter(vectors.values())).shape[0]
    layers = layers if layers is not None else list(range(n_layers))
    ggufs = export_llama_cvec(vectors, out_dir / "cortex.gguf", model_hint=model_hint)
    sidecar = export_json_sidecar(vectors, out_dir / "cortex_vectors.json", model_hint, layers)
    stats = {"concepts": sorted(vectors.keys()), "n_layers": int(n_layers),
             "n_embd": int(next(iter(vectors.values())).shape[1]), "ggufs": ggufs, "sidecar": sidecar}
    logger.info(f"Cortex vectors: {len(vectors)} concepts x {n_layers} layers -> {out_dir}")
    return stats
