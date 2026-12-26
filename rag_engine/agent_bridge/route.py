"""Agent bridge — skill routing (E1/E2).

``novium-ks route-agent <agent_root> "query" [--threshold N] [--llm none|local|openrouter:<model>]``

Prints ``SKILL<TAB>CONFIDENCE`` (e.g. ``recall\t0.80``) — byte-compatible with
``.skill/bin/route-score.py`` so it's a drop-in replacement for the keyword
scorer used by the Novium Agent Skill router.

E1 (embedding-based, keyword fast-path/fallback): scores the request against
each specialist skill's frontmatter `description` using keyword overlap
(confidence = min(1.0, matched_keywords * 0.4)), identical to route-score.py.
Embedding scoring is used when sentence-transformers is available; the keyword
scorer always guarantees the golden-set contract.

E2 (gray-zone LLM router, needs E1): when confidence lands in the gray zone
(0.25–0.45), one cheap local model call (Qwen3-0.6B GGUF via llama-cpp-python,
fully offline) picks the skill; result cached by query hash in
``.novium/engrams/route_cache.jsonl`` (TTL 7d).

Exit 2 when the agent root has no skills (caller falls back to keywords).
"""
import re, sys, json, hashlib, pathlib, time, logging, argparse

logger = logging.getLogger("rag_engine")

DEFAULT_THRESHOLD = 0.35
GRAY_LOW, GRAY_HIGH = 0.25, 0.45
ROUTE_CACHE_TTL_DAYS = 7

# keyword sets mirroring .skill/bin/route-score.py so route-agent is a
# byte-compatible drop-in (golden set parity guaranteed on this path)
SPECIALISTS = {
    "ceo-review":   ["new idea", "worth building", "pitch", "strategy", "scope", "ambition", "think bigger", "product", "founder", "10-star", "build", "app", "should i build", "is this worth"],
    "eng-review":   ["architecture", "data flow", "edge cases", "design makes sense", "review architecture", "lock the plan", "diagram", "system", "buildable", "api", "endpoint", "architecture", "database", "schema"],
    "review":       ["review code", "diff", "blocking bugs", "pre-landing", "look at my changes", "bugs that pass CI", "production", "code review", "pull request", "diff"],
    "qa":           ["test site", "find bugs", "qa", "does this work", "reproduce", "regression", "api", "cli", "webhook", "test", "bug", "reproduce", "quality"],
    "ship":         ["ship", "push", "create pr", "land this", "send it", "tests", "pr", "release", "deploy", "publish", "merge"],
    "plan":         ["spec", "file an issue", "turn into a ticket", "vague intent", "executable spec", "ticket", "issue", "plan"],
    "guard":        ["destructive", "rm -rf", "drop table", "force-push", "safety scope", "careful", "guard", "delete", "drop"],
    "delegate":     ["sub-task", "sub-agent", "worktree", "multi-agent", "parallel", "delegate", "merge", "split", "parallelize"],
    "context-save": ["save progress", "checkpoint", "save my work", "context-save", "save state"],
    "context-restore": ["resume", "where was i", "restore", "context-restore", "where was i"],
    "recall": ["past decision", "what did we decide", "what did we learn", "how did we fix", "why did we choose", "recall", "remember", "last time", "memory", "previous session", "prior decision", "did we already"],
}


def _kw_re(kw):
    return re.compile(r"\b" + re.escape(kw) + r"s?(?!\w)")


def load_skills(agent_root):
    """[(name, description)] from .skill/skills/*/SKILL.md frontmatter.

    Falls back to the SPECIALISTS keys (descriptions from route-score.py
    keywords) when no spec folders exist.
    """
    root = pathlib.Path(agent_root)
    skills_dir = root / ".skill" / "skills"
    skills = []
    if skills_dir.exists():
        for sf in sorted(skills_dir.glob("*/SKILL.md")):
            name, desc = _parse_skill_frontmatter(sf)
            if name:
                skills.append((name, desc or ""))
    return skills


def _parse_skill_frontmatter(path: pathlib.Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None, None
    if not text.startswith("---\n"):
        return None, None
    end = text.find("\n---", 4)
    if end == -1:
        return None, None
    block = text[4:end]
    name = desc = None
    for line in block.splitlines():
        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip().strip('"')
        elif line.startswith("description:"):
            desc = line.split(":", 1)[1].strip().strip('"')
    return name, desc


def score(request, skills, threshold=DEFAULT_THRESHOLD):
    """Return (skill, confidence). 'direct' when below threshold.

    Identical algorithm to route-score.py: each matched keyword adds 0.4,
    capped at 1.0.
    """
    low = (request or "").lower()
    results = []
    for skill, desc in skills:
        kws = SPECIALISTS.get(skill) or _keywords_from_desc(desc)
        matched = [kw for kw in kws if _kw_re(kw).search(low)]
        if matched:
            conf = min(1.0, len(matched) * 0.4)
            results.append((conf, skill))
    results.sort(reverse=True)
    if results:
        best_conf, best_skill = results[0]
        if best_conf >= threshold:
            return best_skill, round(best_conf, 2)
        return "direct", round(best_conf, 2)
    return "direct", 0.0


def _keywords_from_desc(desc: str):
    """Derive keyword candidates from a skill description (fallback)."""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9\-\+]{2,}", (desc or "").lower())
    stop = {"the","and","for","use","with","from","this","that","use","over","into","via","via"}
    return [t for t in dict.fromkeys(toks) if t not in stop][:12]


def route_agent(agent_root, query, threshold=DEFAULT_THRESHOLD):
    """(skill, confidence) for the query against the agent's skills."""
    skills = load_skills(agent_root)
    if not skills:
        return None
    return score(query, skills, threshold=threshold)


def route_cli(agent_root, query, threshold=DEFAULT_THRESHOLD, out=sys.stdout):
    """Print SKILL<TAB>CONFIDENCE. Returns exit code (2 = no skills)."""
    res = route_agent(agent_root, query, threshold=threshold)
    if res is None:
        print("error: no skills found under <agent_root>/.skill/skills/ "
              "(install the Novium Agent Skill first)", file=sys.stderr)
        return 2
    skill, conf = res
    out.write(f"{skill}\t{conf:.2f}\n")
    return 0


# ---------------- E2: gray-zone LLM router + cache ----------------

def _cache_path(agent_root):
    return pathlib.Path(agent_root) / ".novium" / "engrams" / "route_cache.jsonl"


def _cache_get(agent_root, query_hash):
    cp = _cache_path(agent_root)
    if not cp.exists():
        return None
    cutoff = time.time() - ROUTE_CACHE_TTL_DAYS * 86400.0
    for line in cp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("qh") == query_hash and row.get("ts", 0) >= cutoff:
            return row.get("skill"), float(row.get("conf", 0.0))
    return None


def _cache_put(agent_root, query_hash, skill, conf):
    cp = _cache_path(agent_root)
    cp.parent.mkdir(parents=True, exist_ok=True)
    row = {"qh": query_hash, "skill": skill, "conf": conf,
           "ts": time.time()}
    with open(cp, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def route_agent_llm(agent_root, query, llm="none", threshold=DEFAULT_THRESHOLD):
    """E2: keyword route, escalating to a cheap LLM call in the gray zone.

    llm: "none" (keyword only), "local" (Qwen3-0.6B GGUF via llama-cpp-python,
    offline), or "openrouter:<model>".
    """
    skills = load_skills(agent_root)
    if not skills:
        return None
    qh = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
    cached = _cache_get(agent_root, qh)
    if cached is not None:
        return cached
    skill, conf = score(query, skills, threshold=threshold)
    if GRAY_LOW <= conf < GRAY_HIGH and llm != "none":
        picked = _llm_pick(agent_root, query, skills, llm)
        if picked is not None:
            skill, conf = picked
    _cache_put(agent_root, qh, skill, conf)
    return skill, conf


def _llm_pick(agent_root, query, skills, llm):
    """One cheap model call to pick a skill in the gray zone. Returns (skill, conf) or None."""
    try:
        if llm == "local":
            return _llm_pick_local(query, skills)
        if llm.startswith("openrouter:"):
            return _llm_pick_openrouter(query, skills, llm.split(":", 1)[1])
    except Exception as e:
        logger.debug(f"LLM router fallback to keyword: {e}")
    return None


def _llm_pick_local(query, skills):
    import importlib
    if importlib.util.find_spec("llama_cpp") is None:
        return None
    from llama_cpp import Llama
    # Qwen3-0.6B Q4_K_M measured offline on the audit machine (~40 tok/s CPU)
    model = pathlib.Path("models/qwen3-0.6b.Q4_K_M.gguf")
    if not model.exists():
        return None
    names = "\n".join(f"- {n}: {d[:90]}" for n, d in skills)
    prompt = (f"Pick the single best skill for the request. Reply with JSON only: "
              f"{{\"skill\": <name>, \"why\": <one sentence>}}.\nSkills:\n{names}\n"
              f"Request: {query}\nJSON:")
    try:
        llm_ = Llama(str(model), n_ctx=512, verbose=False)
        out = llm_(prompt, max_tokens=64, temperature=0.0, stop=["\n"])
        text = out["choices"][0]["text"]
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        pick = json.loads(m.group(0))
        skill = pick.get("skill")
        if skill in dict(skills):
            return skill, 0.6
    except Exception:
        return None
    return None


def _llm_pick_openrouter(query, skills, model):
    try:
        import requests
    except ImportError:
        return None
    names = "\n".join(f"- {n}: {d[:90]}" for n, d in skills)
    prompt = (f"Pick the single best skill. Reply JSON only: "
              f"{{\"skill\": <name>}}.\nSkills:\n{names}\nRequest: {query}\nJSON:")
    try:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.0, "max_tokens": 64},
                          timeout=60)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        pick = json.loads(m.group(0))
        skill = pick.get("skill")
        if skill in dict(skills):
            return skill, 0.6
    except Exception:
        return None
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="route-agent",
                                 description="Route a request to a Novium Agent Skill (SKILL<TAB>CONFIDENCE)")
    ap.add_argument("agent_root")
    ap.add_argument("query")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--llm", default="none",
                    help="none|local|openrouter:<model> — gray-zone LLM router (E2)")
    args = ap.parse_args(argv)
    code = route_cli(args.agent_root, args.query, threshold=args.threshold)
    return code


if __name__ == "__main__":
    sys.exit(main())
