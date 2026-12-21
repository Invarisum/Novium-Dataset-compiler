"""kNN-LM over the engram pack (Plan P3) — the decode-time leg of the substrate.

At a decode step with model distribution p_GGUF and query vector q (hidden
state or embedding), retrieve the k nearest engram keys and blend their token
mass into the output distribution:

    p_final = (1 - lam) * p_model + lam * p_kNN

Entropy-gated: the datastore (SSD) is only consulted when the base model is
uncertain, keeping round-trips rare. Token ids are vocab-mapped; alignment
with a real base tokenizer is carried by the shard fingerprint's
`tokenizer_hash`.

Real-model notes: keys here are engram embeddings; the classic kNN-LM uses
base-model hidden states (same pipeline, swap the key source at build time
via a TransformersBackend-style embedder).
"""
import json, re, pathlib, logging
import numpy as np

logger = logging.getLogger("rag_engine")

STORE_VERSION = "1.0"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")

_EPS = 1e-9


class TokenVocab:
    """token <-> id mapping built from the corpus (small, mmap-friendly as json)."""

    def __init__(self, token2id: dict | None = None):
        self.token2id = token2id or {}
        self.id2token = {i: t for t, i in self.token2id.items()}

    @classmethod
    def from_texts(cls, texts: list[str], min_count: int = 2, max_size: int = 50000) -> "TokenVocab":
        from collections import Counter
        c = Counter()
        for t in texts:
            c.update(m.lower() for m in _TOKEN_RE.findall(t))
        toks = [t for t, n in c.most_common(max_size) if n >= min_count]
        return cls({t: i for i, t in enumerate(toks)})

    def ids(self, text: str) -> list[int]:
        out = []
        for m in _TOKEN_RE.findall(text):
            i = self.token2id.get(m.lower())
            if i is not None:
                out.append(i)
        return out

    def __len__(self):
        return len(self.token2id)


class EntropyGate:
    """Retrieve only when the base model is unsure (kNN-LM adaptive retrieval)."""

    def __init__(self, top_prob_tau: float = 0.6):
        self.top_prob_tau = float(top_prob_tau)

    def should(self, top_prob: float) -> bool:
        return top_prob < self.top_prob_tau

    @staticmethod
    def top_prob_from_logits(logits: np.ndarray) -> float:
        p = np.asarray(logits, dtype="float64")
        p = np.exp(p - p.max())
        s = p.sum()
        return float(p.max() / s) if s > 0 else 1.0


class KNNDatastore:
    """Normalized engram-embedding keys + sparse per-engram token mass (CSR)."""

    def __init__(self, keys: np.ndarray, indptr: np.ndarray, token_ids: np.ndarray,
                 counts: np.ndarray, vocab: TokenVocab, meta: dict | None = None):
        self.keys = np.ascontiguousarray(keys, dtype="float32")
        self.indptr = np.asarray(indptr, dtype="int64")
        self.token_ids = np.asarray(token_ids, dtype="int32")
        self.counts = np.asarray(counts, dtype="float32")
        self.vocab = vocab
        self.meta = meta or {}

    # ---------- build ----------
    @classmethod
    def build(cls, engrams: list[dict], embeddings: list | None, min_count: int = 2) -> "KNNDatastore":
        if embeddings is None or len(embeddings) != len(engrams):
            raise ValueError("embeddings must align with engrams (pack must embed or pass embeddings)")
        vocab = TokenVocab.from_texts([e.get("text", "") for e in engrams], min_count=min_count)
        keys = np.asarray(embeddings, dtype="float32")
        norms = np.linalg.norm(keys, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        keys = keys / norms
        indptr = [0]
        ids_all: list[int] = []
        cnt_all: list[int] = []
        for e in engrams:
            counts: dict[int, int] = {}
            for i in vocab.ids(e.get("text", "")):
                counts[i] = counts.get(i, 0) + 1
            for i, c in sorted(counts.items()):
                ids_all.append(i)
                cnt_all.append(c)
            indptr.append(len(ids_all))
        return cls(keys, np.array(indptr), np.array(ids_all), np.array(cnt_all), vocab,
                   meta={"version": STORE_VERSION, "n_engrams": len(engrams)})

    # ---------- persistence ----------
    def save(self, path):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # file handle: np.savez_compressed would append '.npz' to a bare string path
        with open(path, "wb") as f:
            np.savez_compressed(
                f, keys=self.keys, indptr=self.indptr, token_ids=self.token_ids,
                counts=self.counts,
                vocab_tokens=np.array(list(self.vocab.token2id.keys()), dtype=object),
                vocab_ids=np.array(list(self.vocab.token2id.values()), dtype="int32"),
                meta=np.array(json.dumps(self.meta)),
            )
        logger.info(f"kNN datastore -> {path} ({len(self.keys)} keys, {len(self.token_ids)} token entries)")
        return str(path)

    @classmethod
    def load(cls, path) -> "KNNDatastore":
        z = np.load(path, allow_pickle=True)
        vocab = TokenVocab(dict(zip([str(t) for t in z["vocab_tokens"].tolist()], z["vocab_ids"].tolist())))
        return cls(z["keys"], z["indptr"], z["token_ids"], z["counts"], vocab,
                   meta=json.loads(str(z["meta"])))

    # ---------- query ----------
    def query(self, qvec, k: int = 8, min_sim: float = 0.15, temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """qvec [D] -> (token_ids, weights) aggregated distribution over vocab."""
        q = np.asarray(qvec, dtype="float32").reshape(-1)
        n = np.linalg.norm(q)
        if n == 0:
            return np.array([], dtype="int32"), np.array([], dtype="float32")
        q = q / n
        sims = self.keys @ q  # [N]
        top = np.argsort(-sims)[:k]
        agg: dict[int, float] = {}
        for i in top:
            s = float(sims[i])
            if s < min_sim:
                continue
            w = s * s  # sharpen: closer engrams dominate
            lo, hi = self.indptr[i], self.indptr[i + 1]
            for j in range(lo, hi):
                t = int(self.token_ids[j])
                agg[t] = agg.get(t, 0.0) + w * float(self.counts[j])
        if not agg:
            return np.array([], dtype="int32"), np.array([], dtype="float32")
        ids = np.array(sorted(agg), dtype="int32")
        wts = np.array([agg[int(i)] for i in ids], dtype="float64")
        if temperature != 1.0 and wts.sum() > 0:
            wts = np.power(wts, 1.0 / temperature)
        s = wts.sum()
        return ids, (wts / (s + _EPS)).astype("float32")


# ---------- blending ----------
def blend_probs(p_model: np.ndarray, knn_ids: np.ndarray, knn_wts: np.ndarray, lam: float = 0.3) -> np.ndarray:
    """p_final = (1-lam)*p_model + lam*p_kNN — p_model over full vocab [V]."""
    p = np.asarray(p_model, dtype="float64")
    if lam <= 0 or len(knn_ids) == 0:
        return p / max(p.sum(), _EPS)
    out = (1.0 - lam) * (p / max(p.sum(), _EPS))
    for i, w in zip(knn_ids, knn_wts):
        if 0 <= int(i) < len(out):
            out[int(i)] += lam * float(w)
    s = out.sum()
    return out / max(s, _EPS)


def blend_logits(logits: np.ndarray, knn_ids: np.ndarray, knn_wts: np.ndarray, lam: float = 0.3) -> np.ndarray:
    """Logits variant: converts to probs, blends, returns log-probs."""
    z = np.asarray(logits, dtype="float64")
    z = z - z.max()
    p = np.exp(z)
    return np.log(blend_probs(p, knn_ids, knn_wts, lam) + 1e-12)


class KnnDecoder:
    """Decode-step interceptor for a llama.cpp-backed loop.

    Provide callables: `logits_fn()` -> current next-token logits over the
    vocab-aligned axis, `query_fn()` -> the embedding/hidden-state query vector,
    `top_prob` comes from the logits. Returns the blended distribution (or the
    original logits when the gate closes / retrieval misses).

    Integration: llama-cpp-python's `eval_logits`/`sample` loop or a
    llama-server proxy — the shim calls `step()` between model eval and sampling.
    """

    def __init__(self, store: KNNDatastore, lam: float = 0.3, k: int = 8, gate: EntropyGate | None = None):
        self.store = store
        self.lam = float(lam)
        self.k = int(k)
        self.gate = gate or EntropyGate()
        self.stats = {"steps": 0, "retrieved": 0, "blended": 0}

    def step(self, logits: np.ndarray, qvec: np.ndarray) -> tuple[np.ndarray, bool]:
        """→ (final_logprobs over same axis, blended?)"""
        self.stats["steps"] += 1
        tp = EntropyGate.top_prob_from_logits(logits)
        if not self.gate.should(tp):
            return np.asarray(logits, dtype="float64"), False
        self.stats["retrieved"] += 1
        ids, wts = self.store.query(qvec, k=self.k)
        if len(ids) == 0:
            return np.asarray(logits, dtype="float64"), False
        self.stats["blended"] += 1
        return blend_logits(logits, ids, wts, lam=self.lam), True


def build_store_from_pack(pack_path, out_path, embedder=None) -> str:
    """Convenience: engram pack (+its embeddings) -> datastore .npz on SSD."""
    from .retriever import EngramRetriever
    r = EngramRetriever(pack_path)
    engrams = r.engrams
    embs = [e.get("embedding") for e in engrams]
    if any(e is None for e in embs):
        if embedder is None:
            from ..embeddings.embedder import Embedder
            embedder = Embedder(model="tfidf", cache=False)
        embs = embedder.embed([e.get("text", "") for e in engrams])
    store = KNNDatastore.build(engrams, embs)
    return store.save(out_path)
