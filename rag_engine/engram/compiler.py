"""Engram compiler — turns RAG chunks into an agent memory pack + brain graph.

An **engram** is a memory trace: a consolidated, scored, inter-linked unit of
knowledge the Novium Agent can recall. The compiler emits:

- ``engram_pack.jsonl`` — one engram per line (retrievable traces)
- ``brain.json``       — concept/topic graph + topic clusters + timeline

Engram schema (v1)::

    {
      "id": "eng-<12hex>",
      "type": "semantic|episodic|procedural",
      "text": "...",
      "keywords": [...], "entities": [...],
      "importance": 0..1, "strength": 0..1,
      "embedding": [...],            # optional
      "associations": [{"to": id, "weight": 0..1, "kind": "semantic|entity|sequence"}],
      "sources": [{"source","title","chunk_id","doc_type","at"}],
      "tags": [...], "created_at": iso,
      "access_count": 0, "last_accessed": null
    }
"""
import json, re, logging, pathlib
from collections import Counter, defaultdict
from ..chunking.chunker import Chunk
from ..utils.helpers import content_hash, now_iso

logger = logging.getLogger("rag_engine")

ENG_VERSION = "1.0"

# ---------- text analysis ----------
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with from has have had do does "
    "can could should would may might must shall about after also been before being "
    "between both during each few more most other over some than too very what when "
    "where which while who why how all any because".split()
)

_ENTITY_PATTERNS = [
    re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:[ -][A-Z][a-zA-Z0-9]+)+\b"),   # Multi Word Names
    re.compile(r"\b[A-Z]{2,}\b"),                                     # ACRONYMS
    re.compile(r"\b[a-z]{2,}(?:_[a-z0-9]+)+\b"),                      # snake_identifiers
    re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]+){1,}\b"),                  # camelIdentifiers
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),                           # emails
]

_DOC_PRIOR = {"code": 0.70, "xlsx": 0.60, "pdf": 0.50, "docx": 0.50, "book": 0.50,
              "url": 0.45, "video": 0.45, "text": 0.40, "photo": 0.35}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1 and t.lower() not in _STOPWORDS]


def _corpus_df(texts: list[str]) -> Counter:
    df: Counter = Counter()
    for t in texts:
        df.update(set(_tokens(t)))
    return df


def _keywords(text: str, df: Counter, n_docs: int, cap: int = 8) -> list[str]:
    tf = Counter(_tokens(text))
    if not tf or not df:
        return []
    scored = []
    for tok, f in tf.items():
        d = df.get(tok, 1)
        if d > 0.8 * max(n_docs, 1) and len(tf) > 4:
            continue  # ubiquitous -> useless keyword
        idf = 1.0 + (n_docs / d)
        scored.append((tok, f * idf))
    scored.sort(key=lambda x: -x[1])
    return [t for t, _ in scored[:cap]]


def _entities(text: str) -> list[str]:
    found: list[str] = []
    seen = set()
    for pat in _ENTITY_PATTERNS:
        for m in pat.findall(text or ""):
            # strip leading articles/prepositions glued on by sentence capitalization
            parts = m.split()
            while parts and parts[0].lower() in _STOPWORDS:
                parts = parts[1:]
            m = " ".join(parts).strip()
            if len(m) < 3 or len(m) > 60:
                continue
            k = m.lower()
            if k in seen or k in _STOPWORDS:
                continue
            seen.add(k)
            found.append(m)
            if len(found) >= 12:
                return found
    return found


def _classify(doc_type: str, text: str, metadata: dict) -> str:
    """semantic (facts) | episodic (events/media) | procedural (how-to/code)."""
    if doc_type == "code" or "```" in text:
        return "procedural"
    if doc_type in ("video", "photo") or metadata.get("page") or "timestamp" in json.dumps(metadata)[:400]:
        return "episodic"
    return "semantic"


def _importance(text: str, keywords: list[str], doc_type: str, is_first: bool, df: Counter, n_docs: int) -> float:
    toks = _tokens(text)
    uniq = len(set(toks)) / max(len(toks), 1)
    length = min(1.0, len(text) / 1200)
    struct = 0.0
    if re.search(r"^#{1,6} ", text, re.M):
        struct += 0.3
    if "|" in text and "\n" in text:
        struct += 0.2
    if "```" in text:
        struct += 0.2
    if re.search(r"^\s*\d+[.)] ", text, re.M):
        struct += 0.15
    struct = min(1.0, struct)
    if keywords and df:
        idfs = [1.0 + (n_docs / df.get(k, 1)) for k in keywords]
        max_idf = 1.0 + n_docs
        rarity = sum(idfs) / (len(idfs) * max_idf)
    else:
        rarity = 0.3
    prior = _DOC_PRIOR.get(doc_type, 0.40)
    pos = 0.15 if is_first else 0.0
    score = 0.22 * uniq + 0.18 * length + 0.15 * struct + 0.20 * rarity + 0.15 * prior + pos
    return round(min(1.0, max(0.05, score)), 4)


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = (sum(x * x for x in a)) ** 0.5 or 1.0
    nb = (sum(y * y for y in b)) ** 0.5 or 1.0
    return dot / (na * nb)


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class EngramCompiler:
    def __init__(self, consolidate: bool = True, assoc_k: int = 8, min_sim: float = 0.82):
        self.consolidate = consolidate
        self.assoc_k = max(1, assoc_k)
        self.min_sim = min_sim

    # ---------- consolidation ----------
    def _consolidate(self, traces: list[dict]) -> list[dict]:
        """Merge near-duplicate traces into stronger engrams."""
        clusters: list[list[int]] = []
        reps: list[list[float]] = []
        has_emb = all(t.get("embedding") for t in traces)
        order = sorted(range(len(traces)), key=lambda i: -traces[i]["importance"])
        if has_emb:
            import numpy as np
            reps_m = np.zeros((0, len(traces[0]["embedding"])), dtype="float32")
            for i in order:
                v = np.asarray(traces[i]["embedding"], dtype="float32")
                if reps_m.shape[0]:
                    sims = reps_m @ (v / ((v @ v) ** 0.5 or 1.0))
                    best = int(sims.argmax())
                    if float(sims[best]) >= self.min_sim:
                        clusters[best].append(i)
                        c = clusters[best]
                        reps_m[best] = reps_m[best] * (len(c) - 1) / len(c) + v / len(c)
                        continue
                clusters.append([i])
                reps_m = np.vstack([reps_m, (v / ((v @ v) ** 0.5 or 1.0))[None, :]])
        else:
            kw_sets = [set(t["keywords"]) | set(t["entities"]) for t in traces]
            for i in order:
                merged = False
                for ci, cl in enumerate(clusters):
                    rep = cl[0]
                    if traces[rep]["type"] == traces[i]["type"] and _jaccard(kw_sets[rep], kw_sets[i]) >= 0.60:
                        cl.append(i)
                        merged = True
                        break
                if not merged:
                    clusters.append([i])
        out = []
        for cl in clusters:
            members = [traces[i] for i in cl]
            if len(members) == 1:
                e = dict(members[0])
                e["strength"] = round(min(1.0, 0.5 + 0.05 * e["importance"]), 4)
            else:
                rep = max(members, key=lambda m: (len(m["text"]) * 0.5 + m["importance"] * 800))
                e = dict(rep)
                e["strength"] = round(min(1.0, 0.5 + 0.12 * (len(members) - 1)), 4)
                e["importance"] = round(min(1.0, max(m["importance"] for m in members) + 0.05 * (len(members) - 1)), 4)
                e["sources"] = []
                seen_src = set()
                for m in members:
                    for s in m["sources"]:
                        k = (s["source"], s["chunk_id"])
                        if k not in seen_src:
                            seen_src.add(k)
                            e["sources"].append(s)
                e["sources"] = e["sources"][:12]
                kw = []
                for m in members:
                    for k in m["keywords"]:
                        if k not in kw:
                            kw.append(k)
                e["keywords"] = kw[:10]
                ents = []
                for m in members:
                    for k in m["entities"]:
                        if k.lower() not in {x.lower() for x in ents}:
                            ents.append(k)
                e["entities"] = ents[:12]
                e["tags"] = sorted({t for m in members for t in m["tags"]})
                if has_emb:
                    import numpy as np
                    mean = np.mean([m["embedding"] for m in members], axis=0)
                    n = np.linalg.norm(mean) or 1.0
                    e["embedding"] = (mean / n).tolist()
                e["consolidated"] = len(members)
            out.append(e)
        return out

    # ---------- associations ----------
    def _associations(self, engrams: list[dict]) -> None:
        has_emb = all(e.get("embedding") for e in engrams)
        ent_sets = [set(x.lower() for x in e["entities"]) for e in engrams]
        edges: dict[frozenset, dict] = {}

        def add(a: int, b: int, w: float, kind: str):
            if a == b or w <= 0.05:
                return
            key = frozenset((a, b))
            cur = edges.get(key)
            if cur is None:
                edges[key] = {"pair": (a, b), "weight": w, "kinds": {kind}}
            else:
                cur["weight"] = max(cur["weight"], w)
                cur["kinds"].add(kind)

        if has_emb:
            import numpy as np
            m = np.asarray([e["embedding"] for e in engrams], dtype="float32")
            n = np.linalg.norm(m, axis=1, keepdims=True); n[n == 0] = 1.0
            sims = (m / n) @ (m / n).T
            for i in range(len(engrams)):
                sims[i, i] = -1.0
                for j in sims[i].argsort()[::-1][:self.assoc_k]:
                    if sims[i, j] >= 0.35:
                        add(i, int(j), float(sims[i, j]), "semantic")
        else:
            kw_sets = [set(e["keywords"]) | set(x.lower() for x in e["entities"]) for e in engrams]
            for i in range(len(engrams)):
                scored = sorted(((_jaccard(kw_sets[i], kw_sets[j]), j) for j in range(len(engrams)) if j != i), reverse=True)
                for w, j in scored[:self.assoc_k]:
                    if w >= 0.25:
                        add(i, j, w, "semantic")
        # entity + sequence links
        src_index: dict[str, list[int]] = defaultdict(list)
        for i, e in enumerate(engrams):
            for s in e["sources"]:
                src_index[s["source"]].append(i)
        for i in range(len(engrams)):
            for j in range(i + 1, len(engrams)):
                if ent_sets[i] & ent_sets[j]:
                    add(i, j, 0.8 * _jaccard(ent_sets[i], ent_sets[j]), "entity")
        for src, idxs in src_index.items():
            for i in idxs:
                for j in idxs:
                    if i >= j:
                        continue
                    ci = [s.get("chunk_index", 0) for s in engrams[i]["sources"]]
                    cj = [s.get("chunk_index", 0) for s in engrams[j]["sources"]]
                    if any(abs(a - b) == 1 for a in ci for b in cj):
                        add(i, j, 0.5, "sequence")
        for key, e in edges.items():
            a, b = e["pair"]
            rec = {"to": engrams[b]["id"], "weight": round(e["weight"], 4), "kind": "|".join(sorted(e["kinds"]))}
            engrams[a].setdefault("associations", []).append(rec)
            rec_r = {"to": engrams[a]["id"], "weight": rec["weight"], "kind": rec["kind"]}
            engrams[b].setdefault("associations", []).append(rec_r)
        for e in engrams:
            e["associations"] = sorted(e.get("associations", []), key=lambda x: -x["weight"])[:self.assoc_k]

    # ---------- brain ----------
    def _brain(self, engrams: list[dict], out_dir: pathlib.Path) -> dict:
        concepts: dict[str, dict] = {}
        for e in engrams:
            for ent in e["entities"]:
                k = ent.lower()
                c = concepts.setdefault(k, {"name": ent, "kind": "entity", "mentions": 0, "importance": 0.0, "engrams": []})
                c["mentions"] += 1
                c["importance"] = max(c["importance"], e["importance"])
                if len(c["engrams"]) < 20:
                    c["engrams"].append(e["id"])
        for e in engrams:
            for kw in e["keywords"][:4]:
                k = f"kw:{kw}"
                c = concepts.setdefault(k, {"name": kw, "kind": "topic", "mentions": 0, "importance": 0.0, "engrams": []})
                c["mentions"] += 1
                c["importance"] = max(c["importance"], e["importance"])
                if len(c["engrams"]) < 20:
                    c["engrams"].append(e["id"])
        top = [c for c in concepts.values() if c["mentions"] >= 2]
        top.sort(key=lambda c: -(c["mentions"] * c["importance"]))
        # co-occurrence edges between concepts sharing an engram
        edge_acc: Counter = Counter()
        for e in engrams:
            names = [x.lower() for x in e["entities"]] + [f"kw:{k}" for k in e["keywords"][:4]]
            uniq = sorted(set(names))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    edge_acc[(uniq[i], uniq[j])] += 1
        edges = [{"a": a, "b": b, "weight": w} for (a, b), w in edge_acc.most_common(500)]
        # topic clusters (greedy keyword jaccard)
        kw_sets = [set(e["keywords"]) for e in engrams]
        order = sorted(range(len(engrams)), key=lambda i: -engrams[i]["importance"])
        clusters: list[list[int]] = []
        for i in order:
            placed = False
            for cl in clusters:
                rep = cl[0]
                if _jaccard(kw_sets[rep], kw_sets[i]) >= 0.35:
                    cl.append(i)
                    placed = True
                    break
            if not placed and len(clusters) < 24:
                clusters.append([i])
        topics = []
        for cl in clusters:
            members = sorted(cl, key=lambda i: -engrams[i]["importance"])[:3]
            topics.append({
                "keywords": sorted(set().union(*[kw_sets[i] for i in cl]))[:8],
                "engrams": [engrams[i]["id"] for i in cl],
                "size": len(cl),
                "summary": " / ".join(engrams[i]["text"][:60].strip() for i in members),
            })
        topics.sort(key=lambda t: -t["size"])
        # timeline from source ingested months
        tl: Counter = Counter()
        for e in engrams:
            for s in e["sources"]:
                if s.get("at"):
                    tl[s["at"]] += 1
        brain = {
            "version": ENG_VERSION,
            "built_at": now_iso(),
            "stats": {
                "engrams": len(engrams),
                "by_type": dict(Counter(e["type"] for e in engrams)),
                "associations": sum(len(e["associations"]) for e in engrams) // 2,
                "consolidated_groups": sum(1 for e in engrams if e.get("consolidated", 1) > 1),
            },
            "concepts": top[:200],
            "edges": edges,
            "topics": topics[:24],
            "timeline": sorted(tl.items()),
        }
        return brain

    # ---------- main ----------
    def compile(self, chunks: list[Chunk], embeddings: list | None, out_dir: pathlib.Path,
                write_embedding: bool = True, enrich_fn=None, enrich_max: int = 200,
                pack_format: str = "jsonl", pack_embed_mode: str = "fp16") -> dict:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not chunks:
            logger.warning("engram: no chunks, nothing to compile")
            return {"engrams": 0}
        texts = [c.text for c in chunks]
        df = _corpus_df(texts)
        n_docs = len(texts)
        traces = []
        seen_titles: set = set()
        for i, c in enumerate(chunks):
            kws = _keywords(c.text, df, n_docs)
            ents = _entities(c.text)
            typ = _classify(c.doc_type, c.text, c.metadata)
            is_first = (c.title, 0) not in seen_titles and c.chunk_index == 0
            seen_titles.add((c.title, c.chunk_index))
            month = str(c.metadata.get("ingested_at", ""))[:7]
            emb = None
            if embeddings is not None and write_embedding and i < len(embeddings):
                emb = [round(float(x), 5) for x in embeddings[i]]
            sb = c.metadata.get("superseded_by", "")
            traces.append({
                "id": c.metadata.get("entry_id") or ("eng-" + content_hash(c.text)),
                "type": typ,
                "text": c.text,
                "keywords": kws,
                "entities": ents,
                "importance": _importance(c.text, kws, c.doc_type, is_first, df, n_docs),
                "strength": 0.5,
                "embedding": emb,
                "associations": [],
                "superseded_by": sb,
                "supersedes": [],
                "sources": [{
                    "source": c.source, "title": c.title, "chunk_id": c.id,
                    "doc_type": c.doc_type, "chunk_index": c.chunk_index, "at": month,
                }],
                "tags": sorted({c.doc_type, typ}),
                "created_at": now_iso(),
                "access_count": 0,
                "last_accessed": None,
            })
        # dedupe identical ids (same content hash)
        uniq = {}
        for t in traces:
            if t["id"] in uniq:
                old = uniq[t["id"]]
                old["sources"].extend(t["sources"])
                old["strength"] = round(min(1.0, old["strength"] + 0.05), 4)
            else:
                uniq[t["id"]] = t
        traces = list(uniq.values())
        # temporal edges: link superseded->supersedes chains by entry id
        by_id = {e["id"]: e for e in traces}
        for e in traces:
            sb = e.get("superseded_by")
            if sb and sb in by_id and sb != e["id"]:
                target = by_id[sb]
                if e["id"] not in target.setdefault("supersedes", []):
                    target["supersedes"].append(e["id"])
        enrich_stats = None
        if enrich_fn:
            from .enrich import enrich_engrams
            traces, enrich_stats = enrich_engrams(traces, llm_fn=enrich_fn, max_items=enrich_max)
        if self.consolidate:
            engrams = self._consolidate(traces)
        else:
            engrams = traces
        self._associations(engrams)
        for e in engrams:
            e.setdefault("consolidated", 1)
        # write pack — jsonl (default) or binary .bpack (~2x smaller, 1M engrams/GB class)
        if pack_format == "binary":
            from .binary_pack import write_pack_with_embeddings, write_pack
            any_emb = any(e.get("embedding") for e in engrams)
            if any_emb and write_embedding:
                pack_stats = write_pack_with_embeddings(engrams, out_dir / "engram_pack.bpack",
                                                        embed_mode=pack_embed_mode)
            else:
                for e in engrams:
                    e.pop("embedding", None)
                pack_stats = write_pack(engrams, out_dir / "engram_pack.bpack")
            pack_path = pathlib.Path(pack_stats["path"])
            pack_bpe = pack_stats.get("bytes_per_engram")
        else:
            pack_path = out_dir / "engram_pack.jsonl"
            tmp = pack_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                for e in engrams:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            tmp.replace(pack_path)
            pack_bpe = round(pack_path.stat().st_size / max(len(engrams), 1), 1)
        # write brain
        brain = self._brain(engrams, out_dir)
        brain_path = out_dir / "brain.json"
        tmp2 = brain_path.with_suffix(".tmp")
        tmp2.write_text(json.dumps(brain, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp2.replace(brain_path)
        stats = dict(brain["stats"])
        stats["pack"] = str(pack_path)
        stats["brain"] = str(brain_path)
        stats["pack_format"] = pack_format
        stats["pack_bytes_per_engram"] = pack_bpe
        # build + persist n-gram index for fast keyword lookup at recall
        from .ngram_index import NgramIndex
        ng = NgramIndex.build(engrams)
        ng_path = out_dir / "ngram_index.json"
        ng.save(ng_path)
        stats["ngram_index"] = str(ng_path)
        if enrich_stats:
            stats["enrichment"] = enrich_stats
        logger.info(f"Engram pack -> {pack_path} ({stats['engrams']} engrams, "
                    f"{stats['associations']} associations) + brain.json + ngram_index.json")
        return stats


def compile_engram(chunks: list[Chunk], embeddings: list | None, out_dir, consolidate: bool = True, assoc_k: int = 8, enrich_fn=None, enrich_max: int = 200, pack_format: str = "jsonl", pack_embed_mode: str = "fp16") -> dict:
    return EngramCompiler(consolidate=consolidate, assoc_k=assoc_k).compile(
        chunks, embeddings, pathlib.Path(out_dir), enrich_fn=enrich_fn, enrich_max=enrich_max,
        pack_format=pack_format, pack_embed_mode=pack_embed_mode)
