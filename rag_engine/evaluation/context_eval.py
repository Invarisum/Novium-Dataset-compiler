"""Context-utilization eval — how much of an injected context does a model USE?

Adapts the community's lost-in-the-middle / context-rot findings to our
substrate: plant facts at known positions inside a Novium context block,
surrounded by distractors, and measure per-position utilization with any
``generate_fn`` (real GGUF via llama-cpp-python/Ollama, or a mock for tests).

    python -m rag_engine.evaluation.context_eval --model tiny.gguf --positions start middle end

Reports utilization per position and per context length — the evidence for
"our 46-120 token bills are fully utilized while 16k+ windows collapse".
"""
import json, re, pathlib, logging, argparse

logger = logging.getLogger("rag_engine")

_SENT = re.compile(r"(?<=[.!?])\s+")

_POSITIONS = ("start", "middle", "end")


def plant_facts(planted: dict, distractors: list[str], distractor_repeat: int = 8) -> tuple[str, dict]:
    """Build a context with facts planted at their labeled positions among distractors.

    planted: {"start": fact, "middle": fact, "end": fact} — position determines
    exactly where in the layout the fact sits.
    """
    mid = len(distractors) // 2
    lines = [f"- {planted['start']}"] + [f"- {d}" for d in distractors[:mid]]
    lines.append(f"- {planted['middle']}")
    lines += [f"- {d}" for d in distractors[mid:mid + distractor_repeat]]
    lines.append(f"- {planted['end']}")
    ctx = "Notes:\n" + "\n".join(lines)
    return ctx, {"planted": dict(planted), "n_lines": len(lines)}


def _grade_contains(answer: str, fact: str) -> bool:
    """Fact counts as utilized if >=60% of its content tokens appear in the answer."""
    stop = set("the a an is are was were of in on at to for and or it with by uses use".split())

    def toks(s):
        return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in stop and len(t) > 2}
    ft = toks(fact)
    if not ft:
        return False
    at = toks(answer)
    return len(ft & at) / len(ft) >= 0.6


def eval_position_utilization(questions: dict, generate_fn, distractors: list[str],
                              distractor_repeat: int = 8) -> dict:
    """questions: {position: {"question": q, "fact": f}} — one eval per position.

    Each question is asked with a context where ITS fact is planted at its
    labeled position (other facts fill the remaining slots as distractors).
    """
    positions = [p for p in _POSITIONS if p in questions]
    rows = []
    for p in positions:
        planted = {}
        remaining = iter([q["fact"] for pp, q in questions.items() if pp != p])
        for slot in _POSITIONS:
            if slot == p:
                planted[slot] = questions[p]["fact"]
            else:
                nxt = next(remaining, f"filler for {slot}")
                planted[slot] = nxt
        ctx, meta = plant_facts(planted, distractors, distractor_repeat=distractor_repeat)
        prompt = (f"{ctx}\n\nAnswer the question using the notes. Question: "
                  f"{questions[p]['question']}\nAnswer:")
        ans = generate_fn(prompt)
        used = _grade_contains(ans, questions[p]["fact"])
        rows.append({"position": p, "question": questions[p]["question"],
                     "fact": questions[p]["fact"], "answer": ans[:300], "utilized": used,
                     "context_tokens": len(ctx) // 4})
    by_pos = {p: round(sum(1 for r in rows if r["position"] == p and r["utilized"]) /
                       max(sum(1 for r in rows if r["position"] == p), 1), 3) for p in positions}
    return {"rows": rows, "utilization_by_position": by_pos,
            "overall": round(sum(1 for r in rows if r["utilized"]) / max(len(rows), 1), 3),
            "avg_context_tokens": round(sum(r["context_tokens"] for r in rows) / max(len(rows), 1), 1)}


def novium_vs_stuffed(questions: dict, generate_fn, distractors: list[str],
                      stuffed_repeat: int = 40) -> dict:
    """The head-to-head: same facts, two context regimes.

    - novium: facts packed tight (small padded window — the compiled context bill)
    - stuffed: same facts buried in a long padded window (the 'paste everything
      into the prompt' regime that context rot kills)
    """
    small = eval_position_utilization(questions, generate_fn, distractors, distractor_repeat=1)
    pool = (distractors * (stuffed_repeat // max(len(distractors), 1) + 1))
    big = eval_position_utilization(questions, generate_fn, pool, distractor_repeat=stuffed_repeat)
    return {"novium_context": {k: small[k] for k in ("utilization_by_position", "overall", "avg_context_tokens")},
            "stuffed_context": {k: big[k] for k in ("utilization_by_position", "overall", "avg_context_tokens")}}
