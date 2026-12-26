"""Hybrid retrieval: BM25 + vector cosine + Reciprocal Rank Fusion + light rerank.

No heavy deps required — BM25 and RRF are pure Python, the vector leg needs
numpy (already a core dep) and a `query_embed_fn` supplied by the caller.
"""
import json, math, pathlib, logging
from typing import Callable, Iterable

logger = logging.getLogger("rag_engine")

TOKEN_RE = __import__("re").compile(r"[A-Za-z0-9_]+")
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with from has have had do does"
    .split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords dropped, len>1 kept."""
    out = []
    for t in TOKEN_RE.findall(text or ""):
        tl = t.lower()
        if len(tl) > 1 and tl not in STOPWORDS:
            out.append(tl)
    return out


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75 by default) over pre-tokenized docs."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.idf: list[float] = []
        self.tfs: list[dict[str, int]] = []
        self.dls: list[int] = []
        self.avgdl = 1.0
        self._index: dict[str, list[int]] = {}

    def fit(self, docs_tokens: list[list[str]]):
        self.tfs = []
        self.dls = []
        df: dict[str, int] = {}
        self._index = {}
        for i, toks in enumerate(docs_tokens):
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)
            self.dls.append(len(toks))
            for t in tf:
                df[t] = df.get(t, 0) + 1
                self._index.setdefault(t, []).append(i)
        n = len(docs_tokens) or 1
        self.idf = [0.0] * 0
        self._idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.avgdl = (sum(self.dls) / n) or 1.0
        return self

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * len(self.tfs)
        seen = set()
        for t in query_tokens:
            cand = self._index.get(t)
            if not cand:
                continue
            idf = self._idf.get(t, 0.0)
            for i in cand:
                if (i, t) in seen:
                    continue
                seen.add((i, t))
                tf = self.tfs[i][t]
                dl = self.dls[i] or 1
                score = idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
                out[i] += score
        return out


def rrf_fuse(rank_lists: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[float]:
    """Reciprocal Rank Fusion over ranked index lists -> fused score per index."""
    n = max((max(rl) + 1 for rl in rank_lists if rl), default=0)
    scores = [0.0] * n
    weights = weights or [1.0] * len(rank_lists)
    for w, rl in zip(weights, rank_lists):
        for rank, idx in enumerate(rl):
            scores[idx] += w / (k + rank + 1)
    return scores


class HybridSearcher:
    """BM25 + optional vector search, fused with RRF, light lexical rerank.

    records: list of dicts with at least `text` (jsonl rows or engram pack rows).
    embeddings: optional list of vectors aligned with records.
    query_embed_fn: optional callable(query:str) -> list[float]; enables the
        vector leg (e.g. `embedder.embed_query`).
    """

    def __init__(self, records: list[dict], embeddings: list | None = None, query_embed_fn: Callable | None = None, text_key: str = "text", cross_encoder: bool = False):
        self.records = records
        self.text_key = text_key
        self.query_embed_fn = query_embed_fn
        self._vecs = None
        self._ce = None  # lazy sentence-transformers CrossEncoder
        self.use_cross_encoder = bool(cross_encoder)
        if embeddings is not None and len(embeddings) == len(records):
            try:
                import numpy as np
                m = np.asarray(embeddings, dtype="float32")
                if m.ndim == 2 and m.shape[0] == len(records):
                    norms = np.linalg.norm(m, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    self._vecs = m / norms
            except Exception as e:
                logger.debug(f"hybrid: embeddings unusable ({e})")
        docs_tokens = [tokenize(r.get(text_key, "") if isinstance(r, dict) else str(r)) for r in records]
        self._bm25 = BM25().fit(docs_tokens)
        # keyword index for rerank coverage
        self._doc_toksets = [set(t) for t in docs_tokens]
        self._texts = [r.get(text_key, "") if isinstance(r, dict) else str(r) for r in records]

    # ---------- constructors ----------
    @classmethod
    def from_jsonl(cls, path: str | pathlib.Path, query_embed_fn: Callable | None = None):
        path = pathlib.Path(path)
        records = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        embs = [r.get("embedding") for r in records] if records and "embedding" in records[0] else None
        return cls(records, embs, query_embed_fn)

    @classmethod
    def from_engram_pack(cls, path: str | pathlib.Path, query_embed_fn: Callable | None = None):
        path = pathlib.Path(path)
        pack = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        embs = [e.get("embedding") for e in pack] if pack and "embedding" in pack[0] else None
        return cls(pack, embs, query_embed_fn, text_key="text")

    # ---------- search ----------
    def _vector_ranking(self, query: str, fetch_k: int) -> list[int]:
        if self._vecs is None or self.query_embed_fn is None:
            return []
        try:
            import numpy as np
            qv = np.asarray([self.query_embed_fn(query)], dtype="float32")
            nrm = np.linalg.norm(qv, axis=1, keepdims=True)
            nrm[nrm == 0] = 1.0
            sims = (qv / nrm) @ self._vecs.T
            return sims[0].argsort()[::-1][:fetch_k].tolist()
        except Exception as e:
            logger.debug(f"hybrid vector leg failed: {e}")
            return []

    def search(self, query: str, k: int = 5, rrf_k: int = 60, rerank: bool = True, fetch_mult: int = 4) -> list[dict]:
        """Returns [{**record, "score": fused, "bm25": s, "vector_sim": s}] sorted by score."""
        fetch_k = min(len(self.records), max(k * fetch_mult, 16))
        q_tokens = tokenize(query)
        # leg 1: BM25
        bm = self._bm25.scores(q_tokens)
        bm_rank = sorted(range(len(bm)), key=lambda i: bm[i], reverse=True)[:fetch_k]
        # leg 2: vector
        vec_rank = self._vector_ranking(query, fetch_k)
        # fuse — weight bm25 1.0, vector 1.2 (slight preference to semantic)
        weights = [1.0] + ([1.2] if vec_rank else [])
        fused = rrf_fuse([bm_rank, vec_rank] if vec_rank else [bm_rank], k=rrf_k, weights=weights)
        cand = sorted(set(bm_rank) | set(vec_rank), key=lambda i: fused[i], reverse=True)[:max(k * 2, k)]
        # vector sims for reporting
        vsims = {}
        if vec_rank and self._vecs is not None and self.query_embed_fn is not None:
            try:
                import numpy as np
                qv = np.asarray([self.query_embed_fn(query)], dtype="float32")
                nrm = np.linalg.norm(qv, axis=1, keepdims=True); nrm[nrm == 0] = 1.0
                sims = (qv / nrm) @ self._vecs.T
                for i in cand:
                    vsims[i] = float(sims[0][i])
            except Exception:
                pass
        out = []
        ql = query.lower().strip()
        for i in cand:
            rec = dict(self.records[i])
            score = fused[i]
            if rerank:
                cov = sum(1 for t in set(q_tokens) if t in self._doc_toksets[i]) / max(len(set(q_tokens)), 1)
                score += 0.05 * cov
                if len(ql) >= 8 and ql in self._texts[i].lower():
                    score += 0.10  # exact phrase bonus
                # optional cross-encoder rerank (sentence-transformers, lazy)
                if self.use_cross_encoder:
                    try:
                        ce = self._ce
                        if ce is None:
                            from sentence_transformers import CrossEncoder
                            ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                            self._ce = ce
                        pairs = [[query, rec["text"]]]
                        ce_score = float(ce.predict(pairs)[0])
                        score = 0.7 * score + 0.3 * ce_score
                    except Exception as e:
                        logger.debug(f"hybrid: cross-encoder unavailable ({e})")
            rec["score"] = round(score, 4)
            rec["bm25"] = round(bm[i], 4)
            rec["vector_sim"] = round(vsims.get(i, 0.0), 4)
            out.append(rec)
        return out[:k]
