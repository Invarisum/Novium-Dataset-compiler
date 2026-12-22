"""Official comparison tests for Novium Engram / knowledge substrate.

Covers the three claims from the project goals:

1. **Generalization** — does the model retrieve knowledge when questions are
   phrased differently from the source dataset? (paraphrase robustness)
2. **Reasoning** — can it combine multiple stored facts to answer questions it
   has never encountered? (multi-hop / compositional)
3. **Efficiency** — does the binary pack format reduce memory / inference cost
   vs conventional (JSONL / stuffed-context) RAG? (size, latency, RAM)

Each test returns a JSON-serializable report. Generation is injectable
(`generate_fn(prompt)->str`) so the suite works with llama-cpp-python GGUFs,
Ollama, or a deterministic mock for CI.
"""
from __future__ import annotations

import json, re, pathlib, logging, time, statistics
from typing import Callable, Optional

logger = logging.getLogger("rag_engine")

_STOP = set("the a an is are was were of in on at to for and or it its their his her with by from as that this".split())


# ============================================================================
# grading helpers
# ============================================================================

def _toks(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP and len(t) > 2}


def grade_lexical(reference: str, answer: str) -> float:
    """Token-F1-ish containment score 0..1 — cheap, deterministic, judge-free."""
    rt, at = _toks(reference), _toks(answer)
    if not rt:
        return 0.0
    overlap = len(rt & at)
    if overlap == 0:
        return 0.0
    prec = overlap / max(len(at), 1)
    rec = overlap / len(rt)
    return round(2 * prec * rec / max(prec + rec, 1e-9), 3)


def grade_contains(answer: str, fact: str, threshold: float = 0.6) -> bool:
    """Fact utilized if >=threshold of its content tokens appear in the answer."""
    ft, at = _toks(fact), _toks(answer)
    if not ft:
        return False
    return len(ft & at) / len(ft) >= threshold


# ============================================================================
# question generators
# ============================================================================

def paraphrase(question: str, style: str = "rephrase") -> str:
    """Deterministic paraphrase (no LLM required): reword via simple transforms.
    In production swap in an LLM paraphraser; here we keep it rule-based so
    CI is deterministic."""
    q = question.strip()
    if style == "rephrase":
        # move a leading wh-phrase to the end, add a hedge
        m = re.match(r"^(what|who|where|when|why|how)\b(.+)\?$", q, re.I)
        if m:
            return f"{m.group(2).strip()}, {m.group(1)}?"
        return f"Can you tell me {q.lower()}?"
    if style == "synonym":
        repl = {
            "what": "which", "how": "in what way", "why": "for what reason",
            "uses": "employs", "model": "system", "fast": "quick",
            "small": "compact", "large": "big",
        }
        out = q
        for k, v in repl.items():
            out = re.sub(rf"\b{k}\b", v, out, flags=re.I)
        return out
    return q


def build_generalization_questions(base_qas: list[dict]) -> list[dict]:
    """From base QA rows, produce paraphrased variants for generalization testing."""
    out = []
    for row in base_qas:
        q = row["question"]; ref = row["reference"]
        for style in ("rephrase", "synonym"):
            out.append({
                "question": paraphrase(q, style),
                "reference": ref,
                "variant": style,
                "base_question": q,
                "kind": "generalization",
            })
    return out


def build_reasoning_questions(fact_pairs: list[dict]) -> list[dict]:
    """Multi-hop questions: combine two stored facts into one composed question.

    fact_pairs: [{"fact_a": ..., "fact_b": ..., "composed_question": ..., "reference": ...}]
    """
    return [dict(fp, kind="reasoning") for fp in fact_pairs]


# ============================================================================
# per-condition runner
# ============================================================================

def run_conditions(generate_fn: Callable[[str], str],
                   questions: list[dict],
                   contexts: dict[str, str],
                   wrap: Callable[[str, str], str] = None) -> list[dict]:
    """Run bare + substrate for every question, return scored rows."""
    if wrap is None:
        wrap = lambda q, ctx: (f"### Notes:\n{ctx}\n\n### Question:\n{q}\n\n"
                               f"### Answer (from the notes only):\n") if ctx \
                              else f"### Question:\n{q}\n\n### Answer:\n"
    rows = []
    for q in questions:
        qtext = q.get("question") or q.get("composed_question", "")
        ref = q.get("reference", "")
        ctx = contexts.get(qtext, "")
        bare = generate_fn(wrap(qtext, ""))
        sub = generate_fn(wrap(qtext, ctx)) if ctx else bare
        rows.append({
            "question": qtext,
            "reference": ref,
            "kind": q.get("kind"),
            "variant": q.get("variant"),
            "had_context": bool(ctx),
            "context_tokens": len(ctx) // 4,
            "bare_answer": bare,
            "substrate_answer": sub,
            "bare_score": grade_lexical(ref, bare),
            "substrate_score": grade_lexical(ref, sub),
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate accuracy and lift from scored rows."""
    def acc(key):
        hits = sum(1 for r in rows if r[key] >= 0.35)
        return round(hits / max(len(rows), 1), 3)
    ctx_rows = [r for r in rows if r["had_context"]]
    by_kind = {}
    for kind in {r["kind"] for r in rows if r["kind"]}:
        kr = [r for r in rows if r["kind"] == kind]
        by_kind[kind] = {
            "n": len(kr),
            "bare": acc_bare(kr),
            "substrate": acc_sub(kr),
            "lift": round(acc_sub(kr) - acc_bare(kr), 3),
        }
    return {
        "n": len(rows),
        "bare_accuracy": acc("bare_score"),
        "substrate_accuracy": acc("substrate_score"),
        "knowledge_lift": round(acc("substrate_score") - acc("bare_score"), 3),
        "on_contextual": {
            "n": len(ctx_rows),
            "bare": acc_bare(ctx_rows) if ctx_rows else None,
            "substrate": acc_sub(ctx_rows) if ctx_rows else None,
            "lift": round(acc_sub(ctx_rows) - acc_bare(ctx_rows), 3) if ctx_rows else None,
        },
        "by_kind": by_kind,
    }


def acc_bare(rows):
    return round(sum(1 for r in rows if r["bare_score"] >= 0.35) / max(len(rows), 1), 3)


def acc_sub(rows):
    return round(sum(1 for r in rows if r["substrate_score"] >= 0.35) / max(len(rows), 1), 3)


# ============================================================================
# efficiency: binary vs JSONL pack size + recall cost
# ============================================================================

def efficiency_comparison(bpack_path: pathlib.Path,
                          jsonl_path: Optional[pathlib.Path],
                          retriever_bare: Callable[[str, int], list[dict]],
                          retriever_substrate: Callable[[str, int], list[dict]],
                          queries: list[str],
                          k: int = 3) -> dict:
    """Compare .bpack vs .jsonl on disk size, recall latency, and context tokens.

    retriever_*(query, k) -> list of engram/hit dicts with 'text' key.
    """
    bpack_size = bpack_path.stat().st_size if bpack_path.exists() else 0
    jsonl_size = jsonl_path.stat().st_size if jsonl_path and jsonl_path.exists() else 0

    # warm up
    for q in queries[:2]:
        retriever_bare(q, k); retriever_substrate(q, k)

    def timed(fn, q):
        t0 = time.perf_counter()
        hits = fn(q, k)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        ctx_tok = sum(len(h.get("text", "")) // 4 for h in hits)
        return dt, ctx_tok, len(hits)

    bare_lat, sub_lat, bare_tok, sub_tok = [], [], [], []
    for q in queries:
        b, bt, bn = timed(retriever_bare, q)
        s, st, sn = timed(retriever_substrate, q)
        bare_lat.append(b); sub_lat.append(s)
        bare_tok.append(bt); sub_tok.append(st)

    def avg(xs): return round(statistics.fmean(xs), 2) if xs else 0.0

    return {
        "pack_bytes": {"bpack": bpack_size, "jsonl": jsonl_size},
        "size_reduction_x": round(bpack_size / max(jsonl_size, 1), 2),
        "queries": len(queries),
        "k": k,
        "bare_avg_lat_ms": avg(bare_lat),
        "substrate_avg_lat_ms": avg(sub_lat),
        "latency_overhead_x": round(avg(sub_lat) / max(avg(bare_lat), 0.001), 2),
        "bare_avg_ctx_tokens": round(statistics.fmean(bare_tok), 1) if bare_tok else 0,
        "substrate_avg_ctx_tokens": round(statistics.fmean(sub_tok), 1) if sub_tok else 0,
        "ctx_token_ratio": round(statistics.fmean(sub_tok) / max(statistics.fmean(bare_tok), 1), 2)
                             if bare_tok and sub_tok else 0.0,
    }


# ============================================================================
# top-level suite
# ============================================================================

class ComparisonSuite:
    """Run the official comparison battery and emit one consolidated report."""

    def __init__(self, generate_fn: Callable[[str], str],
                 wrap: Optional[Callable[[str, str], str]] = None):
        self.generate = generate_fn
        self.wrap = wrap

    def run(self, base_qas: list[dict],
            fact_pairs: list[dict],
            pack_contexts: dict[str, str],
            queries_for_efficiency: list[str],
            bpack_path: pathlib.Path,
            jsonl_path: Optional[pathlib.Path] = None,
            retriever_bare=None,
            retriever_substrate=None,
            k: int = 3) -> dict:
        report = {"schema": "novium.comparison.v1", "generated_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

        # 1. Generalization
        gen_qs = build_generalization_questions(base_qas)
        # reuse pack contexts keyed by base question, map variants to same ctx
        gen_ctx = {}
        for q in gen_qs:
            gen_ctx[q["question"]] = pack_contexts.get(q["base_question"], "")
        gen_rows = run_conditions(self.generate, gen_qs, gen_ctx, self.wrap)
        report["generalization"] = summarize(gen_rows)
        report["generalization"]["rows"] = gen_rows

        # 2. Reasoning (multi-hop)
        reason_ctx = {}
        for q in fact_pairs:
            reason_ctx[q["composed_question"]] = pack_contexts.get(q["composed_question"], "")
        reason_rows = run_conditions(self.generate, fact_pairs, reason_ctx, self.wrap)
        report["reasoning"] = summarize(reason_rows)
        report["reasoning"]["rows"] = reason_rows

        # 3. Knowledge lift overall (bare QA from pack)
        report["knowledge_lift"] = summarize(gen_rows + reason_rows)

        # 4. Efficiency
        if retriever_bare and retriever_substrate:
            report["efficiency"] = efficiency_comparison(
                bpack_path, jsonl_path, retriever_bare, retriever_substrate,
                queries_for_efficiency, k=k)
        else:
            report["efficiency"] = {"skipped": "retrievers not provided"}

        return report


def write_report(report: dict, out_path: str) -> str:
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in report.items() if k != "rows"}
    for section in ("generalization", "reasoning"):
        if section in slim and "rows" in slim[section]:
            slim[section]["rows"] = slim[section]["rows"][:10]
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return str(out_path)
