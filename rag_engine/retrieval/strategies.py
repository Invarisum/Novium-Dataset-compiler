"""All kinds of RAG + engram — one strategy registry (Christmas goal).

Project goal: increase what the model knows, without using much system
resource. Every strategy here is built from artifacts the compiler already
emits (rag_dataset.jsonl, engram_pack.jsonl, brain.json, kNN store) and
declares a **ResourceProfile** (RAM class, extra index, LLM calls) so the
bench (`--bench`) can prove the low-resource claim per strategy.

Strategies
----------
corpus (RAG):            bm25 | naive_vector | hybrid | rag_fusion | hyde |
                         decompose | parent_child | compression | graph_rag |
                         hipporag | ensemble
memory (engram):         engram | engram_rag
routing:                 adaptive (signal-based strategy router)

Everything degrades gracefully: strategies whose artifacts are missing are
simply unavailable in the registry.
"""
import json, re, pathlib, logging, time
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict

from .hybrid import HybridSearcher, BM25, tokenize, rrf_fuse

logger = logging.getLogger("rag_engine")

_EPS = 1e-9
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def rrf_fuse_ids(rank_lists: list, k: int = 60, weights: list | None = None) -> dict:
    """RRF over arbitrary hashable ids (int row indices, 'eng-…' ids, tuples) → {id: score}."""
    scores: dict = defaultdict(float)
    weights = weights or [1.0] * len(rank_lists)
    for w, rl in zip(weights, rank_lists):
        for rank, idx in enumerate(rl):
            scores[idx] += w / (k + rank + 1)
    return dict(scores)

RESOURCE_MODES = {
    # k / tfidf features / graph hops / fusion variants — the "how little can we spend" knobs
    "tiny":     {"k": 3,  "tfidf_features": 512,   "graph_hops": 1, "fusion_variants": 2, "rerank": False},
    "low":      {"k": 5,  "tfidf_features": 2048,  "graph_hops": 1, "fusion_variants": 3, "rerank": True},
    "balanced": {"k": 8,  "tfidf_features": 8192,  "graph_hops": 2, "fusion_variants": 4, "rerank": True},
    "full":     {"k": 12, "tfidf_features": 16384, "graph_hops": 3, "fusion_variants": 5, "rerank": True},
}


@dataclass
class ResourceProfile:
    ram: str = "low"            # low | med
    extra_index: str = "none"   # none | tfidf | graph | knn
    llm_calls: int = 0          # per query
    notes: str = ""


class RagStrategy:
    name = "base"
    description = ""
    kind = "corpus"  # corpus | memory | router

    def __init__(self, artifacts: dict, budget: dict):
        self.artifacts = artifacts   # {"records", "searcher", "graph", "retriever", "store", "llm_fn"}
        self.budget = budget

    def retrieve(self, query: str, k: int | None = None) -> list[dict]:
        raise NotImplementedError

    # shared helpers -------------------------------------------------------
    def _cap(self, hits: list[dict], k: int) -> list[dict]:
        for h in hits:
            h["strategy"] = self.name
        return sorted(hits, key=lambda h: -h.get("score", 0.0))[:k]

    @staticmethod
    def _tokens(q: str) -> set:
        return {t for t in tokenize(q)}


# ---------------- corpus strategies ----------------

class BM25Strategy(RagStrategy):
    name = "bm25"
    description = "Sparse keyword retrieval (Okapi BM25). Zero extra RAM beyond the inverted index."
    profile = ResourceProfile(ram="low", extra_index="none")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        hits = self.artifacts["searcher"].search(query, k=k, rerank=self.budget["rerank"])
        for h in hits:
            h["score"] = h.get("bm25", 0.0)
        return self._cap(hits, k)


class NaiveVectorStrategy(RagStrategy):
    name = "naive_vector"
    description = "Dense TF-IDF cosine — classic single-leg RAG. TF-IDF matrix is the extra index."
    profile = ResourceProfile(ram="med", extra_index="tfidf")

    def __init__(self, artifacts, budget):
        super().__init__(artifacts, budget)
        from sklearn.feature_extraction.text import TfidfVectorizer
        records = artifacts["records"]
        texts = [r.get("text", "") for r in records]
        self._vec = TfidfVectorizer(max_features=budget["tfidf_features"], stop_words="english")
        self._M = self._vec.fit_transform(texts)

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        qv = self._vec.transform([query])
        sims = (qv @ self._M.T).toarray()[0]
        idx = sims.argsort()[::-1][:k]
        return self._cap([dict(self.artifacts["records"][int(i)], score=float(sims[i]), vector_sim=float(sims[i]))
                          for i in idx if sims[i] > 0], k)


class HybridStrategy(RagStrategy):
    name = "hybrid"
    description = "BM25 + vector + RRF fusion + lexical rerank. The workhorse."
    profile = ResourceProfile(ram="med", extra_index="tfidf")

    def __init__(self, artifacts, budget):
        super().__init__(artifacts, budget)
        self._searcher = artifacts["searcher"]
        if not self._searcher.query_embed_fn and budget.get("tfidf_fallback", True):
            # give the vector leg a TF-IDF query embedder aligned to the corpus
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                import numpy as np
                vec = TfidfVectorizer(max_features=budget["tfidf_features"], stop_words="english")
                texts = [r.get("text", "") for r in artifacts["records"]]
                M = vec.fit_transform(texts)
                import numpy as _np

                def qfn(q):
                    v = vec.transform([q]).toarray()[0]
                    n = _np.linalg.norm(v)
                    return (v / n).tolist() if n else v.tolist()
                # corpus-side vectors must come from the same space: rebuild from M rows
                embs = [M[i].toarray()[0].tolist() for i in range(len(texts))]
                artifacts["searcher"] = HybridSearcher(artifacts["records"], embs, query_embed_fn=qfn)
            except Exception as e:
                logger.debug(f"hybrid tfidf fallback unavailable: {e}")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        return self._cap(self.artifacts["searcher"].search(query, k=k, rerank=self.budget["rerank"]), k)


class RagFusionStrategy(RagStrategy):
    name = "rag_fusion"
    description = "RAG-Fusion: multiple query variants (keyword/entity expansions, optional LLM) fused with RRF."
    profile = ResourceProfile(ram="low", extra_index="none", llm_calls=0,
                              notes="llm_fn optional — deterministic variants by default")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        searcher = self.artifacts["searcher"]
        variants = self._variants(query)
        rank_lists = []
        for v in variants:
            hits = searcher.search(v, k=k * 2, rerank=False)
            hits.sort(key=lambda h: -h.get("bm25", 0.0))
            rank_lists.append([self._records_index(h) for h in hits])
        fused = rrf_fuse_ids(rank_lists, k=60)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for i, s in order:
            rec = dict(self.artifacts["records"][i])
            rec["score"] = round(s, 4)
            rec["variants"] = len(variants)
            out.append(rec)
        return self._cap(out, k)

    def _records_index(self, hit) -> int:
        # searcher.search returns copies including 'id' — map back via id
        return self.artifacts["id_index"][hit["id"]]

    def _variants(self, query: str) -> list[str]:
        n = self.budget["fusion_variants"]
        toks = tokenize(query)
        variants = [query, " ".join(toks[: max(3, len(toks) // 2)])]
        graph = self.artifacts.get("graph")
        if graph:
            for c in graph.match_concepts(query, n=2):
                variants.append(f"{query} {c}")
        llm_fn = self.artifacts.get("llm_fn")
        if llm_fn:
            try:
                alt = llm_fn(f"Rewrite this search query 3 different ways, one per line:\n{query}")
                variants += [l.strip("- ").strip() for l in str(alt).splitlines() if l.strip()][:2]
            except Exception as e:
                logger.debug(f"fusion llm variant failed: {e}")
        seen, out = set(), []
        for v in variants:
            if v and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
        return out[:n]


class HyDEStrategy(RagStrategy):
    name = "hyde"
    description = "HyDE: retrieve with a hypothetical answer instead of the question (LLM optional — deterministic pseudo-doc fallback)."
    profile = ResourceProfile(ram="low", extra_index="none", llm_calls=0,
                              notes="with llm_fn: 1 call per query")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        searcher = self.artifacts["searcher"]
        hy = self._hypothetical(query)
        hits = searcher.search(hy, k=k, rerank=True)
        for h in hits:
            h["hyde_doc"] = hy[:120]
        return self._cap(hits, k)

    def _hypothetical(self, query: str) -> str:
        llm_fn = self.artifacts.get("llm_fn")
        if llm_fn:
            try:
                return str(llm_fn(f"Write a short plausible answer (2-3 sentences) to:\n{query}"))
            except Exception as e:
                logger.debug(f"hyde llm failed: {e}")
        # deterministic fallback: query + related concepts as pseudo-document
        parts = [query] + [c for c in (self.artifacts.get("graph").match_concepts(query, n=4) if self.artifacts.get("graph") else [])]
        return ". ".join(parts)


class DecomposeStrategy(RagStrategy):
    name = "decompose"
    description = "Query decomposition: split multi-part questions, retrieve each, RRF-merge (multi-hop)."
    profile = ResourceProfile(ram="low", extra_index="none")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        subs = [s.strip() for s in re.split(r"\band\b|\bthen\b|;|\?", query, flags=re.I) if len(s.strip()) > 8]
        subs = subs or [query]
        searcher = self.artifacts["searcher"]
        rank_lists = []
        for s in subs[:4]:
            hits = searcher.search(s, k=k * 2, rerank=False)
            rank_lists.append([self.artifacts["id_index"][h["id"]] for h in hits])
        fused = rrf_fuse_ids(rank_lists, k=60)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for i, s in order:
            rec = dict(self.artifacts["records"][i])
            rec["score"] = round(s, 4)
            rec["sub_queries"] = len(subs)
            out.append(rec)
        return self._cap(out, k)


class ParentChildStrategy(RagStrategy):
    name = "parent_child"
    description = "Small-to-big: retrieve chunks, return parent documents with the best excerpt."
    profile = ResourceProfile(ram="low", extra_index="none")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        hits = self.artifacts["searcher"].search(query, k=max(k * 3, 10), rerank=True)
        best_by_parent = {}
        for h in hits:
            key = h.get("source") or h.get("title")
            if key not in best_by_parent or h.get("bm25", 0) + h.get("vector_sim", 0) > best_by_parent[key]["_rank"]:
                best_by_parent[key] = h
        out = []
        for key, h in list(best_by_parent.items())[:k]:
            same = [x for x in hits if (x.get("source") or x.get("title")) == key]
            same.sort(key=lambda x: -(x.get("bm25", 0) + x.get("vector_sim", 0)))
            parent_text = self.artifacts["parent_texts"].get(key, h.get("text", ""))
            rec = dict(h)
            rec["text"] = parent_text[:2400]
            rec["excerpt"] = same[0].get("text", "")[:300]
            rec["n_chunks"] = len(same)
            rec["score"] = round(max(x.get("bm25", 0) for x in same), 4)
            out.append(rec)
        return self._cap(out, k)


class CompressionStrategy(RagStrategy):
    name = "compression"
    description = "Contextual compression: sentence-level extraction from top chunks — minimal context bill."
    profile = ResourceProfile(ram="low", extra_index="none", notes="smallest token cost per answer")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        hits = self.artifacts["searcher"].search(query, k=max(k, 6), rerank=True)
        qtoks = self._tokens(query)
        sents = []
        for h in hits:
            for s in _SENT_SPLIT.split(h.get("text", "")):
                s = s.strip()
                if len(s) < 30:
                    continue
                stoks = self._tokens(s)
                cov = len(stoks & qtoks) / max(len(stoks | qtoks), 1)
                sents.append({"id": h.get("id", ""), "title": h.get("title", "?"),
                              "source": h.get("source", ""), "doc_type": h.get("doc_type", ""),
                              "text": s, "jaccard": cov})
        sents.sort(key=lambda s: -s["jaccard"])
        out = []
        for s in sents[:k]:
            s["score"] = round(s.pop("jaccard"), 4)
            out.append(s)
        return self._cap(out, k)


class GraphRagStrategy(RagStrategy):
    name = "graph_rag"
    description = "Knowledge-graph RAG over brain.json: seed by hits, expand via concept edges."
    profile = ResourceProfile(ram="low", extra_index="graph")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        graph = self.artifacts["graph"]
        seeds = self.artifacts["searcher"].search(query, k=3, rerank=False)
        seed_texts = [h.get("text", "") for h in seeds]
        related = graph.expand(seed_texts, hops=self.budget["graph_hops"])
        out, seen = [], set()
        for concept, w in related[: self.budget["k"] * 2]:
            for e in graph.concept_engrams(concept):
                if e["id"] in seen:
                    continue
                seen.add(e["id"])
                rec = {"id": e["id"], "text": e.get("text", ""), "title": e.get("keywords", ["?"])[0] if e.get("keywords") else "?",
                       "doc_type": "engram", "source": (e.get("sources") or [{}])[0].get("title", "?"),
                       "score": round(w, 4), "via_concept": concept}
                out.append(rec)
                if len(out) >= k:
                    break
            if len(out) >= k:
                break
        return self._cap(out, k)


def _personalized_pagerank(adj: dict, seeds: dict, damping: float = 0.85, iters: int = 40) -> dict:
    """adj: node -> [(neighbor, weight)]; returns PPR mass per node."""
    nodes = set(adj)
    for nbrs in adj.values():
        for n, _ in nbrs:
            nodes.add(n)
    idx = {n: i for i, n in enumerate(sorted(nodes))}
    n = len(idx)
    if n == 0:
        return {}
    r = np.zeros(n)
    s = np.zeros(n)
    tsum = sum(seeds.values()) or 1.0
    for node, w in seeds.items():
        if node in idx:
            s[idx[node]] = w / tsum
    # column-stochastic transition
    rows, cols, vals = [], [], []
    for node, nbrs in adj.items():
        tw = sum(w for _, w in nbrs) or 1.0
        for nbr, w in nbrs:
            rows.append(idx[nbr])
            cols.append(idx[node])
            vals.append(w / tw)
    import numpy as _np
    rows, cols, vals = _np.array(rows), _np.array(cols), _np.array(vals)
    for _ in range(iters):
        r_new = (1 - damping) * s
        _np.add.at(r_new, rows, damping * vals * r[cols])
        r = r_new
    return {node: float(r[i]) for node, i in idx.items() if r[i] > _EPS}


class HippoRagStrategy(RagStrategy):
    name = "hipporag"
    description = "HippoRAG-style: Personalized PageRank over the entity-engram graph (neuroscience-inspired multi-hop)."
    profile = ResourceProfile(ram="med", extra_index="graph")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        graph = self.artifacts["graph"]
        seeds = {c: 1.0 for c in graph.match_concepts(query, n=8)}
        if not seeds:
            return []
        scores = graph.ppr(seeds)
        out = []
        for eid, mass in sorted(scores.items(), key=lambda x: -x[1]):
            if not eid.startswith("eng-"):
                continue
            e = graph.engram_by_id(eid)
            if not e:
                continue
            out.append({"id": eid, "text": e.get("text", ""), "title": (e.get("sources") or [{}])[0].get("title", "?"),
                        "doc_type": "engram", "source": (e.get("sources") or [{}])[0].get("source", "?"),
                        "score": round(mass, 6), "ppr": True})
            if len(out) >= k:
                break
        return self._cap(out, k)


class EnsembleStrategy(RagStrategy):
    name = "ensemble"
    description = "Weighted ensemble: BM25 + vector + graph + memory, normalized then summed."
    profile = ResourceProfile(ram="med", extra_index="graph")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        legs = {}
        bm = self.artifacts["searcher"].search(query, k=k, rerank=False)
        legs["bm25"] = {h["id"]: h.get("bm25", 0.0) for h in bm}
        graph = self.artifacts.get("graph")
        if graph:
            qtoks = self._tokens(query)
            seeds = {c: 1.0 for c in graph.match_concepts(query, n=6)}
            if seeds:
                ppr = graph.ppr(seeds)
                legs["graph"] = {eid: m for eid, m in ppr.items() if eid.startswith("eng-")}
        retr = self.artifacts.get("retriever")
        if retr:
            legs["memory"] = {h["engram"]["id"]: h["activation"] for h in retr.recall(query, k=k, touch=False)}
        weights = {"bm25": 1.0, "graph": 0.8, "memory": 0.7}
        fused: dict = defaultdict(float)
        for leg, scores in legs.items():
            mx = max(scores.values()) if scores else 0.0
            if not mx:
                continue
            for i, s in scores.items():
                fused[i] += weights.get(leg, 0.5) * (s / mx)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for eid, s in order:
            rec = self._resolve_record(eid)
            if rec:
                rec["score"] = round(s, 4)
                rec["legs"] = [leg for leg, scores in legs.items() if eid in scores]
                out.append(rec)
        return self._cap(out, k)

    def _resolve_record(self, eid: str) -> dict | None:
        if eid in self.artifacts["id_index"]:
            return dict(self.artifacts["records"][self.artifacts["id_index"][eid]])
        retr = self.artifacts.get("retriever")
        if retr and eid in retr._by_id:
            e = retr._by_id[eid]
            return {"id": eid, "text": e.get("text", ""), "title": (e.get("sources") or [{}])[0].get("title", "?"),
                    "doc_type": "engram", "source": (e.get("sources") or [{}])[0].get("source", "?")}
        return None


# ---------------- memory strategies ----------------

class EngramStrategy(RagStrategy):
    name = "engram"
    description = "Pure memory recall: activation = relevance x importance x recency + association spread."
    kind = "memory"
    profile = ResourceProfile(ram="low", extra_index="none")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        retr = self.artifacts.get("retriever")
        if not retr:
            return []
        out = []
        for h in retr.recall(query, k=k):
            e = h["engram"]
            out.append({"id": e["id"], "text": e.get("text", ""), "title": (e.get("sources") or [{}])[0].get("title", "?"),
                        "doc_type": "engram", "source": (e.get("sources") or [{}])[0].get("source", "?"),
                        "score": h["activation"], "engram_type": e.get("type"),
                        "importance": e.get("importance"), "strength": e.get("strength")})
        return self._cap(out, k)


class EngramRagStrategy(RagStrategy):
    name = "engram_rag"
    description = "Memory + corpus fused (RRF): engram recall and BM25 corpus search as equal legs."
    kind = "memory"
    profile = ResourceProfile(ram="low", extra_index="none")

    def retrieve(self, query, k=None):
        k = k or self.budget["k"]
        retr = self.artifacts.get("retriever")
        if not retr:
            return self._cap([], k)
        mem_hits = retr.recall(query, k=k * 2, touch=False)
        mem_hits.sort(key=lambda h: -h["activation"])
        mem_ids = [self._mem_index(h) for h in mem_hits]
        corpus = self.artifacts["searcher"].search(query, k=k * 2, rerank=False)
        corpus.sort(key=lambda h: -h.get("bm25", 0.0))
        corpus_ids = [self.artifacts["id_index"][h["id"]] for h in corpus]
        fused = rrf_fuse_ids([mem_ids, corpus_ids], k=60)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for i, s in order:
            rec = self._resolve(i)
            if rec:
                rec["score"] = round(s, 4)
                out.append(rec)
        return self._cap(out, k)

    def _mem_index(self, h) -> int:
        return ("mem", h["engram"]["id"])

    def _resolve(self, i) -> dict | None:
        if isinstance(i, tuple):
            _, eid = i
            retr = self.artifacts["retriever"]
            e = retr._by_id.get(eid)
            if not e:
                return None
            return {"id": eid, "text": e.get("text", ""), "title": (e.get("sources") or [{}])[0].get("title", "?"),
                    "doc_type": "engram", "source": (e.get("sources") or [{}])[0].get("source", "?")}
        return dict(self.artifacts["records"][i])


# ---------------- router ----------------

class AdaptiveStrategy(RagStrategy):
    name = "adaptive"
    description = "Signal-based router: picks the cheapest strategy likely to answer (procedural→memory, multi-part→decompose, factoid→hybrid)."
    kind = "router"
    profile = ResourceProfile(ram="low", extra_index="none",
                              notes="routing overhead ~0; delegates to one strategy per query")

    def __init__(self, artifacts, budget, registry=None):
        super().__init__(artifacts, budget)
        self.registry = registry

    def route(self, query: str) -> str:
        q = query.lower()
        retr = self.artifacts.get("retriever")
        if retr and any(w in q for w in ("how do i", "how to", "steps", "workflow", "procedure", "my ", "our ", "prefer")):
            return "engram" if "prefer" in q or "my " in q or "our " in q else "hybrid"
        if re.search(r"\band\b|\bthen\b|;", query) and len(query.split()) > 8:
            return "decompose"
        if len(query.split()) <= 6 and "?" in query:
            return "compression"
        return "hybrid"

    def retrieve(self, query, k=None):
        target = self.route(query)
        strat = self.registry.get(target) if self.registry else None
        if strat is None:
            strat = self.registry.get("bm25") if self.registry else None
        if strat is None:
            return []
        hits = strat.retrieve(query, k=k)
        for h in hits:
            h["routed_to"] = target
        return hits


# ---------------- memory graph (brain.json) ----------------

class MemoryGraph:
    """Entity/concept graph from brain.json + engram pack — powers graph_rag, hipporag, fusion."""

    def __init__(self, engrams: list[dict], brain: dict):
        self.engrams = {e["id"]: e for e in engrams}
        self.concepts = [c["name"] for c in brain.get("concepts", [])]
        self._lower = {c.lower(): c for c in self.concepts}
        self.concept_engrams_map = {c["name"]: c.get("engrams", []) for c in brain.get("concepts", [])}
        self.adj: dict = defaultdict(list)
        for e in engrams:
            for ent in e.get("entities", []):
                self.adj[e["id"]].append((f"ent:{ent.lower()}", 0.6))
                self.adj[f"ent:{ent.lower()}"].append((e["id"], 0.6))
            # keyword nodes bridge engrams to brain's kw: edges
            for kw in e.get("keywords", [])[:6]:
                self.adj[e["id"]].append((f"ent:kw:{kw.lower()}", 0.5))
                self.adj[f"ent:kw:{kw.lower()}"].append((e["id"], 0.5))
        for edge in brain.get("edges", [])[:500]:
            a, b, w = f"ent:{edge['a']}", f"ent:{edge['b']}", edge.get("weight", 1)
            self.adj[a].append((b, w))
            self.adj[b].append((a, w))
        for e in engrams:
            for a in e.get("associations", [])[:8]:
                self.adj[e["id"]].append((a["to"], float(a.get("weight", 0.3))))
        # node terms usable as seeds even when brain.json has no repeated concepts
        self.node_terms: dict[str, str] = {}
        for node in list(self.adj.keys()):
            if node.startswith("ent:"):
                term = node[4:]
                if term.startswith("kw:"):
                    term = term[3:]
                if len(term) >= 3:
                    self.node_terms[node] = term

    def engram_by_id(self, eid: str) -> dict | None:
        return self.engrams.get(eid)

    def concept_engrams(self, concept: str) -> list[dict]:
        out = []
        for eid in self.concept_engrams_map.get(concept, []):
            e = self.engrams.get(eid)
            if e:
                out.append(e)
        # also entity-node neighbors
        for nbr, _ in self.adj.get(f"ent:{concept.lower()}", []):
            e = self.engrams.get(nbr)
            if e and e not in out:
                out.append(e)
        return out

    def match_concepts(self, query: str, n: int = 4) -> list[str]:
        q = query.lower()
        scored = []
        for c in self.concepts:
            cl = c.lower()
            if cl in q or any(t == cl for t in q.split()):
                scored.append((c, 2.0))
            else:
                overlap = len(set(cl.split()) & set(tokenize(q)))
                if overlap:
                    scored.append((c, overlap * 0.5))
        # fall back to raw graph node terms when the brain has no repeated concepts
        if not scored:
            for node, term in self.node_terms.items():
                if term in q or any(t == term for t in q.split()):
                    scored.append((node, 1.0))
        scored.sort(key=lambda x: -x[1])
        return [c for c, _ in scored[:n]]

    def expand(self, texts: list[str], hops: int = 1) -> list[tuple[str, float]]:
        """Seed concepts found in texts, expand via adjacency; returns (concept, weight)."""
        seeds = defaultdict(float)
        joined = " ".join(texts).lower()
        for c in self.concepts:
            if c.lower() in joined:
                # seed both the entity-variant and keyword-variant nodes
                seeds[f"ent:{c.lower()}"] = 1.0
                seeds[f"ent:kw:{c.lower()}"] = 1.0
        for node, term in self.node_terms.items():
            if term in joined:
                seeds[node] = 1.0
        frontier = dict(seeds)
        seen = dict(seeds)
        for _ in range(max(1, hops)):
            nxt = defaultdict(float)
            for node, w in frontier.items():
                for nbr, ew in self.adj.get(node, []):
                    if nbr not in seen:
                        nxt[nbr] = max(nxt.get(nbr, 0.0), w * ew)
            seen.update(nxt)
            frontier = nxt
        out = [(k.replace("ent:", ""), w) for k, w in seen.items() if k.startswith("ent:") and w > 0.05]
        out.sort(key=lambda x: -x[1])
        return out

    def ppr(self, seeds: dict) -> dict:
        # normalize seed names to actual node keys (concept name / ent: / ent:kw: variants)
        norm = {}
        for name, w in seeds.items():
            for cand in (name, f"ent:{name.lower()}", f"ent:kw:{name.lower()}"):
                if cand in self.adj:
                    norm[cand] = max(norm.get(cand, 0.0), w)
                    break
        return _personalized_pagerank(self.adj, norm)


# ---------------- registry ----------------

ALL_STRATEGIES = [EngramStrategy, EngramRagStrategy, BM25Strategy, NaiveVectorStrategy, HybridStrategy,
                  RagFusionStrategy, HyDEStrategy, DecomposeStrategy, ParentChildStrategy,
                  CompressionStrategy, GraphRagStrategy, HippoRagStrategy, EnsembleStrategy, AdaptiveStrategy]


class RagRegistry:
    """Instantiate every strategy whose artifacts exist. `available()` is the honest list."""

    def __init__(self, output_dir, llm_fn=None, resource_mode: str = "balanced", budget: dict | None = None):
        out = pathlib.Path(output_dir)
        self.budget = dict(RESOURCE_MODES.get(resource_mode, RESOURCE_MODES["balanced"]))
        if budget:
            self.budget.update(budget)
        self.artifacts = {"llm_fn": llm_fn}
        # corpus records
        ds = out / "rag_dataset.jsonl"
        records = []
        if ds.exists():
            records = [json.loads(l) for l in ds.read_text(encoding="utf-8").splitlines() if l.strip()]
        if records:
            embs = [r.get("embedding") for r in records]
            embs = embs if records and embs[0] is not None else None
            self.artifacts["records"] = records
            self.artifacts["searcher"] = HybridSearcher(records, embs)
            self.artifacts["id_index"] = {r["id"]: i for i, r in enumerate(records)}
            parents = defaultdict(str)
            for r in records:
                key = r.get("source") or r.get("title")
                if len(r.get("text", "")) > len(parents.get(key, "")):
                    parents[key] = r["text"]
            self.artifacts["parent_texts"] = dict(parents)
        # memory
        from ..engram.retriever import find_pack
        pack = find_pack(out)
        if pack is not None:
            from ..engram.retriever import EngramRetriever
            self.artifacts["retriever"] = EngramRetriever(pack)
            engrams = self.artifacts["retriever"].engrams
        else:
            engrams = []
        # graph
        brain = out / "brain.json"
        if engrams and brain.exists():
            self.artifacts["graph"] = MemoryGraph(engrams, json.loads(brain.read_text(encoding="utf-8")))
        self.strategies: dict[str, RagStrategy] = {}
        for cls in ALL_STRATEGIES:
            try:
                inst = cls(self.artifacts, self.budget, registry=self) if cls is AdaptiveStrategy else cls(self.artifacts, self.budget)
                self.strategies[cls.name] = inst
            except Exception as e:
                logger.debug(f"strategy {cls.name} unavailable: {e}")
        self.strategies["adaptive"] = AdaptiveStrategy(self.artifacts, self.budget, registry=self)

    def available(self) -> list[str]:
        needs = {
            EngramStrategy.name: "retriever", EngramRagStrategy.name: "retriever",
            GraphRagStrategy.name: "graph", HippoRagStrategy.name: "graph",
            EnsembleStrategy.name: "searcher",
            RagFusionStrategy.name: "searcher", HyDEStrategy.name: "searcher",
            DecomposeStrategy.name: "searcher", ParentChildStrategy.name: "searcher",
            CompressionStrategy.name: "searcher", BM25Strategy.name: "searcher",
            NaiveVectorStrategy.name: "records", HybridStrategy.name: "records",
        }
        out = []
        for name, s in self.strategies.items():
            if name == "adaptive":
                out.append(name)
                continue
            if needs.get(name) not in (None,) and needs.get(name) not in self.artifacts:
                continue
            out.append(name)
        return out

    def get(self, name: str) -> RagStrategy | None:
        return self.strategies.get(name)

    def retrieve(self, strategy: str, query: str, k: int | None = None) -> list[dict]:
        s = self.get(strategy)
        if s is None:
            raise ValueError(f"strategy '{strategy}' unavailable; have: {self.available()}")
        return s.retrieve(query, k=k)


# ---------------- bench: the low-resource evidence ----------------

def bench(output_dir, strategies: list[str] | None = None, queries: list[str] | None = None,
          resource_mode: str = "balanced", k: int = 5) -> list[dict]:
    """Latency (ms), peak RAM (MB via tracemalloc), context bill (est tokens) per strategy."""
    import tracemalloc
    reg = RagRegistry(output_dir, resource_mode=resource_mode)
    queries = queries or ["how do I extract text from a photo", "what is rag retrieval augmented generation",
                          "quantum computing qubits superposition", "how to install the runtime and sdk"]
    rows = []
    for name in strategies or reg.available():
        s = reg.get(name)
        if s is None:
            continue
        lat, ctx_tokens, peak = [], [], 0.0
        for q in queries:
            tracemalloc.start()
            t0 = time.perf_counter()
            try:
                hits = s.retrieve(q, k=k)
            except Exception as e:
                logger.debug(f"bench {name} failed on '{q}': {e}")
                tracemalloc.stop()
                continue
            lat.append((time.perf_counter() - t0) * 1000)
            ctx_tokens.append(sum(len(h.get("text", "")) // 4 for h in hits))
            _, peak_b = tracemalloc.get_traced_memory()
            peak = max(peak, peak_b / 1024 / 1024)
            tracemalloc.stop()
        if not lat:
            continue
        rows.append({"strategy": name, "kind": s.kind, "ram_class": s.profile.ram,
                     "extra_index": s.profile.extra_index, "llm_calls": s.profile.llm_calls,
                     "latency_ms_avg": round(sum(lat) / len(lat), 2),
                     "latency_ms_max": round(max(lat), 2),
                     "peak_ram_mb": round(peak, 3),
                     "context_tokens_avg": round(sum(ctx_tokens) / len(ctx_tokens), 1),
                     "resource_mode": resource_mode})
    rows.sort(key=lambda r: r["latency_ms_avg"])
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="All kinds of RAG + engram — strategy registry & resource bench")
    ap.add_argument("output_dir", nargs="?", default="output")
    ap.add_argument("--bench", action="store_true", help="run the per-strategy resource benchmark")
    ap.add_argument("--strategy", default=None, help="run one strategy")
    ap.add_argument("--query", default="how do I extract text from a photo")
    ap.add_argument("--resource-mode", choices=list(RESOURCE_MODES), default="balanced")
    ap.add_argument("--k", type=int, default=None)
    args = ap.parse_args()
    if args.bench:
        rows = bench(args.output_dir, resource_mode=args.resource_mode, k=args.k or 5)
        print(f"{'strategy':<14} {'kind':<8} {'ram':<5} {'index':<6} {'lat ms':>8} {'RAM MB':>8} {'ctx tok':>8}")
        for r in rows:
            print(f"{r['strategy']:<14} {r['kind']:<8} {r['ram_class']:<5} {r['extra_index']:<6} "
                  f"{r['latency_ms_avg']:>8.2f} {r['peak_ram_mb']:>8.3f} {r['context_tokens_avg']:>8.1f}")
    else:
        reg = RagRegistry(args.output_dir, resource_mode=args.resource_mode)
        print("available:", ", ".join(reg.available()))
        name = args.strategy or "adaptive"
        hits = reg.retrieve(name, args.query, k=args.k)
        print(f"\n[{name}] {args.query}")
        for h in hits:
            print(f"  [{h.get('score', 0):.4f}] {h.get('title', '?')} ({h.get('doc_type', '?')}) :: {h.get('text', '')[:120]}")
