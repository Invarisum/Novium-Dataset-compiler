"""Engram n-gram index — keyword/phrase lookup for fast memory retrieval.

Builds an inverted index of n-grams (n=2,3,4) extracted from engram texts.
At recall time, query n-grams are looked up to find engrams that share
phrases with the query, giving fast keyword-level recall that complements
semantic search.

Usage::

    idx = NgramIndex.build(engrams)                 # build from engram list
    idx.save("engram_pack/ngram_index.json")        # persist
    idx = NgramIndex.load("engram_pack/ngram_index.json")
    hits = idx.query("how do I extract text from a photo")  # -> [(engram_id, score)]
"""
import re, json, pathlib, logging
from collections import defaultdict
from typing import Dict, List, Set, Tuple

logger = logging.getLogger("rag_engine")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with from has have had do does "
    "can could should would may might must shall about after also been before being "
    "between both during each few more most other over some than too very what when "
    "where which while who why how all any because".split()
)


def _word_tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOPWORDS]


def _ngrams(tokens: List[str], n: int) -> List[str]:
    return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


class NgramIndex:
    """Inverted index of n-grams -> engram IDs."""

    def __init__(self, n_values: tuple = (2, 3, 4)):
        self.n_values = n_values
        # ngram -> set of engram_ids
        self.index: Dict[str, Set[str]] = defaultdict(set)
        # engram_id -> set of ngrams it contains
        self.reverse: Dict[str, Set[str]] = defaultdict(set)
        self.n_engrams = 0

    @classmethod
    def build(cls, engrams: list, n_values: tuple = (2, 3, 4)) -> "NgramIndex":
        """Build from a list of engram dicts (each must have 'id' and 'text')."""
        idx = cls(n_values)
        for e in engrams:
            eid = e.get("id", "")
            text = e.get("text", "")
            tokens = _word_tokens(text)
            for n in n_values:
                for ng in _ngrams(tokens, n):
                    idx.index[ng].add(eid)
                    idx.reverse[eid].add(ng)
        idx.n_engrams = len(engrams)
        logger.info(f"NgramIndex: {len(idx.index)} n-grams over {idx.n_engrams} engrams")
        return idx

    def query(self, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Return [(engram_id, score)] sorted by score desc."""
        tokens = _word_tokens(text)
        scores: Dict[str, float] = {}
        for n in self.n_values:
            for ng in _ngrams(tokens, n):
                if ng in self.index:
                    for eid in self.index[ng]:
                        scores[eid] = scores.get(eid, 0) + 1.0
        # normalize by number of matching ngrams
        results = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return results

    def contains_ngram(self, ngram: str) -> bool:
        return ngram in self.index

    def save(self, path: pathlib.Path | str):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "n_values": list(self.n_values),
            "index": {k: sorted(v) for k, v in self.index.items()},
            "n_engrams": self.n_engrams,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: pathlib.Path | str) -> "NgramIndex":
        path = pathlib.Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        idx = cls(tuple(data["n_values"]))
        idx.index = {k: set(v) for k, v in data["index"].items()}
        idx.reverse = {}
        for ngram, eids in data["index"].items():
            for eid in eids:
                idx.reverse[eid].add(ngram)
        idx.n_engrams = data.get("n_engrams", 0)
        return idx
