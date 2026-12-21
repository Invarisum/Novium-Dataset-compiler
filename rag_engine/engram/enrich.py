"""A-MEM-style engram enrichment (Plan P7, implementable leg).

Optional LLM pass over engram texts that upgrades the heuristic keyword/entity
extraction with generated keywords, entities, tags and a one-line gist — the
"dynamic organization" idea from A-MEM (arXiv:2502.12110), scoped to what the
compiler can use today.

Contract: ``llm_fn(text: str) -> str`` returning JSON like::

    {"keywords": [...], "entities": [...], "tags": [...], "gist": "..."}

Anything malformed falls back to the heuristic extraction per-engram (never
fails a build). Without an ``llm_fn`` this module is a no-op.
"""
import json, re, logging

logger = logging.getLogger("rag_engine")

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_llm_json(s: str) -> dict | None:
    """Defensive parse: accepts raw JSON or fenced JSON; returns dict or None."""
    if not s:
        return None
    m = _FENCE_RE.search(s)
    raw = m.group(1) if m else s
    raw = raw.strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # last resort: first {...} block
        m2 = re.search(r"\{.*\}", raw, re.DOTALL)
        if m2:
            try:
                obj = json.loads(m2.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _merge(trace: dict, parsed: dict) -> None:
    """Merge LLM output into a trace — LLM keywords/entities lead, heuristics kept as fallback."""
    kws = [str(k).strip() for k in parsed.get("keywords", []) if str(k).strip()][:10]
    ents = [str(e).strip() for e in parsed.get("entities", []) if str(e).strip()][:12]
    tags = [str(t).strip().lower() for t in parsed.get("tags", []) if str(t).strip()][:8]
    gist = str(parsed.get("gist", "")).strip()[:300]
    if kws:
        merged = list(dict.fromkeys(kws + trace.get("keywords", [])))
        trace["keywords"] = merged[:10]
        trace["llm_keywords"] = True
    if ents:
        existing = {x.lower(): x for x in trace.get("entities", [])}
        for e in reversed(ents):  # LLM entities first
            existing[e.lower()] = e
        trace["entities"] = list(existing.values())[:12]
        trace["llm_entities"] = True
    if tags:
        trace["tags"] = sorted(set(trace.get("tags", [])) | set(tags))[:10]
    if gist:
        trace["gist"] = gist


def enrich_engrams(engrams: list[dict], llm_fn=None, max_items: int = 200, prompt_template: str | None = None) -> tuple[list[dict], dict]:
    """Enrich traces in place (also returns them + stats). llm_fn(text)->str per A-MEM.

    prompt_template: optional '{text}' template; default asks for the JSON shape.
    """
    stats = {"candidates": min(len(engrams), max_items), "enriched": 0, "parse_failures": 0, "llm": llm_fn is not None}
    if llm_fn is None:
        return engrams, stats
    template = prompt_template or (
        "Analyze this memory trace for an agent memory system. Reply with ONLY JSON:\n"
        '{{"keywords": ["..."], "entities": ["..."], "tags": ["..."], "gist": "one sentence"}}\n\n'
        "Memory trace:\n{text}"
    )
    for e in engrams[:max_items]:
        text = (e.get("text") or "").strip()
        if len(text) < 30:
            continue
        try:
            out = llm_fn(template.format(text=text[:1200]))
        except Exception as ex:
            logger.debug(f"enrich llm_fn failed: {ex}")
            stats["parse_failures"] += 1
            continue
        parsed = parse_llm_json(out)
        if parsed is None:
            stats["parse_failures"] += 1
            continue
        _merge(e, parsed)
        stats["enriched"] += 1
    logger.info(f"Enrichment: {stats['enriched']}/{stats['candidates']} engrams enriched "
                f"({stats['parse_failures']} parse failures)")
    return engrams, stats
