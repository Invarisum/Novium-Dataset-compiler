"""Knowledge-equivalence eval — does substrate + small model ≈ bigger model?

Turns the "0.6B + 1 GB ≈ 3-7B" expectation into a measurement:

1. Build a domain QA set from the engram pack (fact rows via training/qa.py)
2. For each question, generate answers in three conditions:
   - bare:        model alone (no context)         ← the 0.6B's native knowledge
   - substrate:   model + engram/RAG context       ← our knowledge addition
   - (optional)   big model bare                    ← the comparison target
3. Grade with a lexical judge (answer-token containment) or an injected LLM judge
4. Report: knowledge lift = substrate − bare, and substrate vs big-model parity

Real generation needs llama-cpp-python (lazy import, `generate_fn` injectable for
tests). Per Gekhman et al., fact rows are exactly what retrieval should fix.

CLI:
    python -m rag_engine.evaluation.knowledge_eval output --model tiny.gguf \
        [--big 7b.gguf] [--strategy compression] [--n 50]
"""
import json, re, pathlib, logging, time
from collections import Counter
from ..retrieval.strategies import RagRegistry
from ..engram.retriever import find_pack

logger = logging.getLogger("rag_engine")


# ---------- QA set ----------
def build_eval_questions(pack_path, n: int = 50, max_per_engram: int = 2) -> list[dict]:
    """Fact QA rows from the engram pack — the questions the substrate should answer."""
    from ..engram.retriever import EngramRetriever
    from ..training.qa import engram_to_qa
    r = EngramRetriever(pack_path)
    qs = []
    for e in r.engrams:
        for row in engram_to_qa(e, max_per_engram=max_per_engram):
            if row["meta"]["kind"] == "fact":
                qs.append({"question": row["question"], "reference": row["answer"],
                           "engram_id": e["id"]})
            if len(qs) >= n:
                return qs
    return qs


# ---------- context ----------
def build_contexts(registry, questions: list[dict], strategy: str = "compression", k: int = 3) -> dict:
    """question -> context string (empty when the strategy finds nothing)."""
    strat = registry.get(strategy)
    out = {}
    for q in questions:
        try:
            hits = strat.retrieve(q["question"], k=k) if strat else []
        except Exception:
            hits = []
        parts = [f"- {h.get('text', '')[:400]}" for h in hits]
        out[q["question"]] = ("Answer using ONLY these notes:\n" + "\n".join(parts)) if parts else ""
    return out


# ---------- generation backends ----------
class LlamaCppBackend:
    """Real generation via llama-cpp-python (lazy)."""

    def __init__(self, model_path, n_ctx: int = 4096, n_threads: int | None = None, temperature: float = 0.1):
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads,
                         verbose=False)
        self.temperature = temperature

    def generate(self, prompt: str, max_tokens: int = 120) -> str:
        out = self.llm(prompt, max_tokens=max_tokens, temperature=self.temperature,
                       stop=["\n\n", "Question:", "###"])
        return out["choices"][0]["text"].strip()


def _wrap_prompt(question: str, context: str) -> str:
    if context:
        return (f"### Notes:\n{context}\n\n### Question:\n{question}\n\n"
                f"### Answer (from the notes only; say 'not in the notes' if absent):\n")
    return f"### Question:\n{question}\n\n### Answer:\n"


# ---------- grading ----------
_STOP = set("the a an is are was were of in on at to for and or it its their his her with by from as that this".split())


def _grade_lexical(reference: str, answer: str) -> float:
    """Token-F1-ish containment score 0..1 — cheap, deterministic, judge-free."""
    def toks(s):
        return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP}
    rt, at = toks(reference), toks(answer)
    if not rt:
        return 0.0
    overlap = len(rt & at)
    if overlap == 0:
        return 0.0
    prec = overlap / max(len(at), 1)
    rec = overlap / len(rt)
    return 2 * prec * rec / max(prec + rec, 1e-9)


def _pass_at_threshold(score: float, tau: float = 0.35) -> bool:
    return score >= tau


# ---------- harness ----------
def run_eval(output_dir, questions: list[dict] | None = None, generate_fn=None,
             strategy: str = "compression", k: int = 3, n: int = 50,
             judge_fn=None, pass_tau: float = 0.35) -> dict:
    """Full comparison. generate_fn(prompt)->str (injectable); judge_fn(reference, answer)->0..1.

    Returns a report with per-condition accuracy and the knowledge-lift verdict.
    """
    out = pathlib.Path(output_dir)
    pack = find_pack(out)
    if pack is None:
        raise ValueError("no engram pack found — build with --formats engram first")
    if questions is None:
        questions = build_eval_questions(pack, n=n)
    if not questions:
        raise ValueError("no fact QA questions could be built from the pack")
    if generate_fn is None:
        raise ValueError("generate_fn required (LlamaCppBackend(model).generate) — "
                         "install llama-cpp-python and pass LlamaCppBackend('model.gguf').generate")
    registry = RagRegistry(out, resource_mode="tiny")
    contexts = build_contexts(registry, questions, strategy=strategy, k=k)
    rows = []
    for q in questions:
        ctx = contexts.get(q["question"], "")
        bare = generate_fn(_wrap_prompt(q["question"], ""))
        sub = generate_fn(_wrap_prompt(q["question"], ctx)) if ctx else bare
        rows.append({
            "question": q["question"],
            "reference": q["reference"],
            "had_context": bool(ctx),
            "context_tokens": len(ctx) // 4,
            "bare_answer": bare, "substrate_answer": sub,
            "bare_score": round(judge_fn(q["reference"], bare) if judge_fn else _grade_lexical(q["reference"], bare), 3),
            "substrate_score": round(judge_fn(q["reference"], sub) if judge_fn else _grade_lexical(q["reference"], sub), 3),
        })
    def acc(rows_, key, tau=pass_tau):
        scored = [r for r in rows_ if (key != "bare_score" or r["had_context"] or True)]
        hits = sum(1 for r in scored if _pass_at_threshold(r[key], tau))
        return round(hits / max(len(scored), 1), 3)
    with_ctx = [r for r in rows if r["had_context"]]
    report = {
        "n_questions": len(rows),
        "strategy": strategy, "k": k, "pass_tau": pass_tau,
        "bare_accuracy": acc(rows, "bare_score"),
        "substrate_accuracy": acc(rows, "substrate_score"),
        "on_contextual_questions": {
            "n": len(with_ctx),
            "bare_accuracy": acc(with_ctx, "bare_score") if with_ctx else None,
            "substrate_accuracy": acc(with_ctx, "substrate_score") if with_ctx else None,
        },
        "avg_context_tokens": round(sum(r["context_tokens"] for r in rows) / max(len(rows), 1), 1),
        "knowledge_lift": 0.0,
        "rows": rows,
    }
    if with_ctx:
        b = report["on_contextual_questions"]["bare_accuracy"]
        s = report["on_contextual_questions"]["substrate_accuracy"]
        if b is not None and s is not None:
            report["knowledge_lift"] = round(s - b, 3)
    # equivalence verdict vs a comparison accuracy (passed by callers comparing to a big model)
    logger.info(f"knowledge eval: bare={report['bare_accuracy']} substrate={report['substrate_accuracy']} "
                f"lift={report['knowledge_lift']}")
    return report


def compare_models(report_small_substrate: dict, accuracy_big_bare: float) -> dict:
    """The equivalence verdict: small+substrate vs big-bare accuracy."""
    s = report_small_substrate["substrate_accuracy"]
    return {
        "small_plus_substrate": s,
        "big_bare": accuracy_big_bare,
        "parity_gap": round(s - accuracy_big_bare, 3),
        "equivalent": abs(s - accuracy_big_bare) <= 0.10,  # within 10 points
        "verdict": ("equivalent-within-10pts" if abs(s - accuracy_big_bare) <= 0.10
                    else ("small_wins" if s > accuracy_big_bare else "big_wins")),
    }


def write_report(report: dict, out_path):
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in report.items() if k != "rows"}
    slim["rows"] = report["rows"][:20]  # keep report readable
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return str(out_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Knowledge-equivalence eval: small model + substrate vs bigger model")
    ap.add_argument("output_dir", nargs="?", default="output")
    ap.add_argument("--model", required=True, help="GGUF path of the small model (llama-cpp-python)")
    ap.add_argument("--big", default=None, help="GGUF path of the comparison big model (runs bare)")
    ap.add_argument("--strategy", default="compression")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--report", default="output/knowledge_eval_report.json")
    args = ap.parse_args()
    small = LlamaCppBackend(args.model)
    rep = run_eval(args.output_dir, generate_fn=small.generate, strategy=args.strategy,
                   n=args.n, k=args.k)
    rep_out = dict(rep)
    if args.big:
        # the big model runs BARE — its parametric knowledge is the comparison target
        from ..retrieval.strategies import RagRegistry
        big = LlamaCppBackend(args.big)
        qs = build_eval_questions(find_pack(args.output_dir), n=args.n)
        rr = RagRegistry(args.output_dir, resource_mode="tiny")
        ctx_map = build_contexts(rr, qs, strategy=args.strategy, k=args.k)
        big_correct = sum(1 for q in qs
                          if _pass_at_threshold(_grade_lexical(q["reference"],
                                          big.generate(_wrap_prompt(q["question"], "")))))
        acc_big = round(big_correct / max(len(qs), 1), 3)
        rep_out["equivalence"] = compare_models(rep, acc_big)
    path = write_report(rep_out, args.report)
    print(json.dumps({k: v for k, v in rep_out.items() if k != "rows"}, indent=2))
    print(f"\nreport -> {path}")
