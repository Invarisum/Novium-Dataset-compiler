"""Engram retriever — activation-based recall over a compiled memory pack.

activation = w_rel * relevance + w_imp * importance + w_rec * recency
             + spread (one hop through associations) + w_ng * ngram_match

Recency uses an exponential half-life decay (``decay_days``, default 30).

The retriever builds an n-gram index (bigrams/trigrams) over engram text so
that keyword/phrase queries can find engrams even when semantic similarity is
low. With ``always_check=True`` every recall first probes the n-gram index and
boosts matching engrams before semantic ranking — this is the "model always
checks its memory" mode.

Recalled engrams are touched (access_count++, last_accessed updated) and their
activation is stored as ``last_activation`` — the RL reward signal that the
scheduler (``rag_engine/engram/scheduler.py``) consumes to strengthen or decay
memories over time.
"""
import json, math, pathlib, logging, time
from datetime import datetime, timezone
from typing import List
from ..retrieval.hybrid import BM25, tokenize
from .ngram_index import NgramIndex, _word_tokens, _ngrams

logger = logging.getLogger("rag_engine")

W_REL, W_IMP, W_REC, SPREAD, W_NG = 0.55, 0.20, 0.15, 0.20, 0.30

# query tokens that signal a historical (supersession-aware) recall
_HISTORICAL_HINTS = ("history", "old", "previous", "supersed", "why did we switch", "used to", "formerly")


def find_pack(out_dir):
    """Locate the engram pack in a build dir (jsonl or binary .bpack)."""
    out_dir = pathlib.Path(out_dir)
    for name in ("engram_pack.jsonl", "engram_pack.bpack"):
        p = out_dir / name
        if p.exists():
            return p
    return None


def _parse_iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


class EngramRetriever:
    """Load ``engram_pack.jsonl`` (or a list of engram dicts) and recall."""

    def __init__(self, pack, decay_days: float = 30.0, always_check: bool = True,
                 ngram_k: int = 8):
        if isinstance(pack, (str, pathlib.Path)):
            path = pathlib.Path(pack)
            self.path = path
            magic = b""
            if path.exists():
                with open(path, "rb") as f:
                    magic = f.read(4)
            if magic == b"NBPK":  # binary engram pack (.bpack)
                from .binary_pack import BinaryPack
                with BinaryPack(path) as bp:
                    pack = list(bp.iter_engrams())  # materialize; BM25 needs all texts anyway
            else:
                pack = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            self.path = None
        self.engrams: list[dict] = list(pack)
        self.decay_days = max(0.01, float(decay_days))
        self.always_check = bool(always_check)
        self.ngram_k = int(ngram_k)
        self._by_id = {e["id"]: e for e in self.engrams}
        # BM25 over text + keywords + entities (keywords/entities weigh double via repetition)
        docs = []
        for e in self.engrams:
            toks = tokenize(e.get("text", ""))
            toks += tokenize(" ".join(e.get("keywords", []))) * 2
            toks += tokenize(" ".join(e.get("entities", []))) * 2
            docs.append(toks)
        self._bm25 = BM25().fit(docs)
        # association adjacency
        self._adj: dict[str, list[tuple[str, float]]] = {}
        for e in self.engrams:
            for a in e.get("associations", []):
                self._adj.setdefault(e["id"], []).append((a["to"], float(a.get("weight", 0.0))))
        # n-gram index (built lazily on first recall that needs it)
        self._ngram_index: NgramIndex | None = None

    # ---------- n-gram index ----------
    def _ensure_index(self):
        if self._ngram_index is None:
            self._ngram_index = NgramIndex.build(self.engrams)
        return self._ngram_index

    def _ngram_ngrams(self, text: str) -> List[str]:
        toks = _word_tokens(text)
        out = []
        for n in (2, 3, 4):
            out.extend(_ngrams(toks, n))
        return out

    def _ngram_boost(self, query: str, pool_ids: set[str]) -> dict[str, float]:
        """Return {engram_id: ngram_score} for engrams in pool that share n-grams with query."""
        if not self.always_check:
            return {}
        idx = self._ensure_index()
        q_ngrams = set()
        for n in (2, 3, 4):
            toks = _word_tokens(query)
            q_ngrams.update(_ngrams(toks, n))
        if not q_ngrams:
            return {}
        scores: Dict[str, float] = {}
        for ng in q_ngrams:
            if ng in idx.index:
                for eid in idx.index[ng]:
                    if eid in pool_ids:
                        scores[eid] = scores.get(eid, 0) + 1.0
        return scores

    # ---------- scoring ----------
    # ---------- temporal (supersession) ----------
    def _is_historical(self, query: str) -> bool:
        q = (query or "").lower()
        return any(h in q for h in _HISTORICAL_HINTS)

    def _chain_head(self, eid: str) -> str:
        """Follow ``superseded_by`` links to the newest (chain-head) engram id."""
        seen = set()
        cur = eid
        while cur in self._by_id:
            sb = self._by_id[cur].get("superseded_by")
            if not sb or sb in seen or sb == cur:
                break
            seen.add(cur)
            cur = sb
        return cur

    def _collapse_chains(self, ranked: list[dict], historical: bool) -> list[dict]:
        """Collapse supersession chains to the newest engram.

        Non-historical queries return only chain-heads (a superseded engram is
        replaced by the newest entry that supersedes it). Historical queries
        keep every engram but annotate supersession.
        """
        out: list[dict] = []
        seen_heads: set[str] = set()
        for item in ranked:
            e = item["engram"]
            head_id = self._chain_head(e["id"])
            if historical:
                # keep every engram in the chain (old entries still discoverable)
                anno = dict(item)
                anno["engram"] = e
                if e.get("superseded_by"):
                    anno["superseded_by"] = e.get("superseded_by")
                out.append(anno)
            else:
                # non-historical: return only chain-heads; a superseded entry is
                # replaced by the newest entry that supersedes it
                if e.get("superseded_by"):
                    head = self._by_id.get(head_id, e)
                    if head_id in seen_heads:
                        continue
                    seen_heads.add(head_id)
                    out.append({"engram": head, "activation": item["activation"],
                                "superseded_by": head.get("superseded_by") or None})
                else:
                    if head_id in seen_heads:
                        continue
                    seen_heads.add(head_id)
                    out.append({"engram": e, "activation": item["activation"],
                                "superseded_by": None})
        return out

    def _recency(self, e: dict, now: float) -> float:
        ts = _parse_iso(e.get("last_accessed")) or _parse_iso(e.get("created_at"))
        if ts is None:
            return 0.5
        age_days = max(0.0, (now - ts) / 86400.0)
        return max(0.05, 0.5 ** (age_days / self.decay_days))

    def _base_activations(self, query: str, pool: list[dict], now: float) -> dict[str, float]:
        bm = self._bm25.scores(tokenize(query))
        idx_map = {id(e): i for i, e in enumerate(self.engrams)}
        scores = [bm[idx_map[id(e)]] for e in pool]
        mx = max(scores) if scores else 0.0
        act = {}
        for e, s in zip(pool, scores):
            rel = (s / mx) if mx > 0 else 0.0
            act[e["id"]] = W_REL * rel + W_IMP * float(e.get("importance", 0.5)) + W_REC * self._recency(e, now)
        return act

    # ---------- recall ----------
    def recall(self, query: str, k: int = 5, spread: bool = True, touch: bool = True,
               always_check: bool | None = None) -> list[dict]:
        """Returns [{'engram': e, 'activation': score}] sorted by activation.

        Parameters
        ----------
        query : str
            User query.
        k : int
            Number of engrams to return.
        spread : bool
            Apply one-hop association spread between pool members.
        touch : bool
            If True, increment access_count and set last_accessed on returned
            engrams (this is the RL reward signal — scheduler strengthens
            touched engrams).
        always_check : bool | None
            If True, always probe the n-gram index and boost matching engrams.
            If None, use self.always_check.
        """
        if not self.engrams:
            return []
        now = time.time()
        use_check = self.always_check if always_check is None else always_check

        # --- broad pool: bm25 top ---
        bm = self._bm25.scores(tokenize(query))
        pool_idx = sorted(range(len(self.engrams)), key=lambda i: bm[i], reverse=True)[: max(k * 4, 16)]
        pool = [self.engrams[i] for i in pool_idx if bm[i] > 0] or [self.engrams[i] for i in pool_idx[:k]]
        act = self._base_activations(query, pool, now)

        # --- n-gram leg: boost engrams that share query n-grams ---
        if use_check:
            ng_scores = self._ngram_boost(query, {e["id"] for e in pool})
            if ng_scores:
                ng_mx = max(ng_scores.values()) if ng_scores else 0.0
                if ng_mx > 0:
                    for e in pool:
                        ng_score = ng_scores.get(e["id"], 0.0) / ng_mx
                        act[e["id"]] = act.get(e["id"], 0.0) + W_NG * ng_score

        if spread:
            # one-hop association spread between pool members
            pool_ids = {e["id"] for e in pool}
            inflow: dict[str, float] = {}
            for e in pool:
                src_act = act.get(e["id"], 0.0)
                for to, w in self._adj.get(e["id"], []):
                    if to in pool_ids and to != e["id"]:
                        inflow[to] = inflow.get(to, 0.0) + w * src_act
            for eid, v in inflow.items():
                act[eid] = act.get(eid, 0.0) + SPREAD * v

        ranked = sorted(pool, key=lambda e: -act[e["id"]])[:k]
        ranked = [{"engram": e, "activation": act[e["id"]]} for e in ranked]
        historical = self._is_historical(query)
        out = self._collapse_chains(ranked, historical)
        # non-historical: superseded engrams carry no weight (chain head returned instead)
        if not historical:
            for item in out:
                if item["engram"].get("superseded_by"):
                    item["activation"] = 0.0
        out = [{"engram": item["engram"],
                "activation": round(item["activation"], 4),
                "superseded_by": item.get("superseded_by")} for item in out]
        if touch:
            for item in out:
                e = item["engram"]
                e["access_count"] = int(e.get("access_count", 0)) + 1
                e["last_accessed"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                e["last_activation"] = item["activation"]  # RL reward signal for the scheduler
        return out

    # ---------- persistence ----------
    def save(self, path: str | pathlib.Path | None = None):
        """Write back access stats (atomic). Defaults to the loaded pack path."""
        target = pathlib.Path(path) if path else self.path
        if not target:
            raise ValueError("no path: pass one to save()")
        tmp = target.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            for e in self.engrams:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        tmp.replace(target)
        logger.info(f"Engram pack saved -> {target}")

    def neighbors(self, engram_id: str, k: int = 5) -> list[dict]:
        """Direct associations of one engram, strongest first."""
        linked = sorted(self._adj.get(engram_id, []), key=lambda x: -x[1])[:k]
        return [{"engram": self._by_id[t], "weight": w} for t, w in linked if t in self._by_id]

    def stats(self) -> dict:
        from collections import Counter
        return {
            "engrams": len(self.engrams),
            "by_type": dict(Counter(e.get("type", "?") for e in self.engrams)),
            "touched": sum(1 for e in self.engrams if e.get("access_count")),
            "total_accesses": sum(int(e.get("access_count", 0)) for e in self.engrams),
            "ngram_index": len(self._ngram_index.index) if self._ngram_index else 0,
        }