"""Engram retriever — activation-based recall over a compiled memory pack.

activation = w_rel * relevance + w_imp * importance + w_rec * recency
             + spread (one hop through associations)

Recency uses an exponential half-life decay (``decay_days``, default 30).
"""
import json, math, pathlib, logging, time
from datetime import datetime, timezone
from ..retrieval.hybrid import BM25, tokenize

logger = logging.getLogger("rag_engine")

W_REL, W_IMP, W_REC, SPREAD = 0.60, 0.25, 0.15, 0.25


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

    def __init__(self, pack, decay_days: float = 30.0):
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

    # ---------- scoring ----------
    def _recency(self, e: dict, now: float) -> float:
        ts = _parse_iso(e.get("last_accessed")) or _parse_iso(e.get("created_at"))
        if ts is None:
            return 0.5
        age_days = max(0.0, (now - ts) / 86400.0)
        return max(0.05, 0.5 ** (age_days / self.decay_days))

    def _base_activations(self, query: str, pool: list[dict], now: float) -> dict[str, float]:
        bm = self._bm25.scores(tokenize(query))
        idx = {id(e): i for i, e in enumerate(self.engrams)}
        scores = [bm[idx[id(e)]] for e in pool]
        mx = max(scores) if scores else 0.0
        act = {}
        for e, s in zip(pool, scores):
            rel = (s / mx) if mx > 0 else 0.0
            act[e["id"]] = W_REL * rel + W_IMP * float(e.get("importance", 0.5)) + W_REC * self._recency(e, now)
        return act

    # ---------- recall ----------
    def recall(self, query: str, k: int = 5, spread: bool = True, touch: bool = True) -> list[dict]:
        """Returns [{'engram': e, 'activation': score}] sorted by activation."""
        if not self.engrams:
            return []
        now = time.time()
        # broad pool: bm25 top
        bm = self._bm25.scores(tokenize(query))
        pool_idx = sorted(range(len(self.engrams)), key=lambda i: bm[i], reverse=True)[: max(k * 4, 16)]
        pool = [self.engrams[i] for i in pool_idx if bm[i] > 0] or [self.engrams[i] for i in pool_idx[:k]]
        act = self._base_activations(query, pool, now)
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
        out = [{"engram": e, "activation": round(act[e["id"]], 4)} for e in ranked]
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
        }
