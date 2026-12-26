"""Agent bridge — recall: semantic memory for the operator skill.

``python -m rag_engine.agent_bridge.recall <agent_root> "query"``

- auto-refreshes the compiled pack when agent memory is stale
- returns a context block sized for the agent's context bill (46-120 tokens)
- touches engrams (RL reward signal) — recall strengthens memory
- ``--outcome eng-xxxx 1`` records a route outcome (helpful/not) for the
  scheduler; ``--cycle`` runs the decay/reinforce pass
"""
import json, sys, pathlib, logging, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from ..engram.retriever import find_pack
from ..engram.context import context_for_query
from ..utils.helpers import estimate_tokens
from .compile_agent import compile_agent_memory, is_stale, engram_dir, run_cycle

logger = logging.getLogger("rag_engine")

# contract: skill-side novium.json declares agent_bridge major it expects
BRIDGE_MAJOR = 1


def check_compat(agent_root) -> dict:
    """Version handshake with the skill side. Warns (never hard-fails) on drift."""
    agent_root = pathlib.Path(agent_root)
    declared = None
    for cand in (agent_root / "novium.json", agent_root / ".skill" / "novium.json"):
        if cand.exists():
            try:
                declared = json.loads(cand.read_text(encoding="utf-8")).get("agent_bridge")
                break
            except Exception:
                pass
    status = "ok"
    if declared is not None:
        want_major = str(declared).lstrip(">=^~ ").split(".")[0]
        if want_major != str(BRIDGE_MAJOR):
            status = f"major-mismatch (skill expects {declared}, bridge is {BRIDGE_MAJOR}.x)"
            logger.warning(f"agent bridge {status}")
    return {"bridge_version": BRIDGE_MAJOR, "skill_declares": declared, "status": status}


CORE_BUDGET = 300          # core tier token cap (hard)
TOTAL_BUDGET = 450         # core + retrieval context cap


def _core_context(out_dir) -> tuple[str, int]:
    """Read ``core_blocks.json`` (always-hot tier). Returns (text, token_count).

    V1 packs without ``core_blocks.json`` load unchanged -> ("", 0).
    """
    core_path = pathlib.Path(out_dir) / "core_blocks.json"
    if not core_path.exists():
        return "", 0
    try:
        data = json.loads(core_path.read_text(encoding="utf-8"))
    except Exception:
        return "", 0
    blocks = data.get("core_blocks", []) if isinstance(data, dict) else []
    parts, toks = [], 0
    for b in blocks:
        text = (b.get("text") or "").strip()
        if not text:
            continue
        t = int(b.get("budget_tokens") or estimate_tokens(text))
        if toks + t > CORE_BUDGET:
            break
        name = b.get("name") or "core"
        parts.append(f"[core:{name}] {text}")
        toks += t
    return "\n".join(parts), toks


def recall(agent_root: str, query: str, k: int = 5, auto_refresh: bool = True,
           budget_tokens: int = TOTAL_BUDGET, out_dir=None, use_core: bool = True) -> dict:
    """Agent memory recall: stale->recompile, retrieve, touch, return context block.

    Core blocks (``core_blocks.json``, the always-hot tier) are prepended to the
    retrieved context. Core tier is capped at 300 tokens; total context capped at
    450 tokens, degrading to retrieval-only on overflow.
    """
    agent_root = str(agent_root)
    check_compat(agent_root)
    out_dir = pathlib.Path(out_dir) if out_dir else engram_dir(agent_root)
    if auto_refresh and is_stale(agent_root, out_dir):
        compile_agent_memory(agent_root, out_dir)
    pack = find_pack(out_dir)
    if pack is None:
        return {"context": "", "hits": [], "stats": {"error": "no memory compiled"}}

    core_ctx, core_toks = ("", 0)
    if use_core:
        core_ctx, core_toks = _core_context(out_dir)
        core_toks = min(core_toks, CORE_BUDGET)

    # retrieval budget = total minus core; never below a small floor so the
    # context still degrades gracefully to retrieval-only on overflow
    ret_budget = max(budget_tokens - core_toks, 100)
    ctx_ret, stats = context_for_query(pack, query, k=k, budget_tokens=ret_budget)

    if core_ctx:
        ctx = core_ctx + "\n\n---\n\n" + ctx_ret if ctx_ret else core_ctx
    else:
        ctx = ctx_ret
    stats["core_tokens"] = core_toks
    stats["core_blocks_present"] = bool(core_ctx)
    return {"context": ctx, "stats": stats, "pack": str(pack)}


def recall_hits(agent_root: str, query: str, k: int = 5, auto_refresh: bool = True) -> list[dict]:
    """Same as recall() but returns raw ranked engram dicts (for routers/tools)."""
    out = recall(agent_root, query, k=k, auto_refresh=auto_refresh)
    return out.get("hits") or []


def record_outcome(agent_root: str, engram_id: str, helpful: bool = True) -> pathlib.Path:
    """Route-outcome reward: appended to rewards.jsonl, consumed by --cycle."""
    agent_root = pathlib.Path(agent_root)
    rfile = agent_root / ".novium" / "memory" / "rewards.jsonl"
    rfile.parent.mkdir(parents=True, exist_ok=True)
    with open(rfile, "a", encoding="utf-8") as f:
        f.write(json.dumps({"engram_id": engram_id, "reward": 1.0 if helpful else -0.3,
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    return rfile


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Operator-skill memory recall (semantic, RL-reinforced)")
    ap.add_argument("agent_root")
    ap.add_argument("query", nargs="*")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--outcome", nargs=2, metavar=("ENGRAM_ID", "0|1"),
                    help="record a route outcome (helpful=1) instead of recalling")
    ap.add_argument("--cycle", action="store_true", help="run the RL decay/reinforce cycle")
    ap.add_argument("--no-core", action="store_true", help="skip prepending core blocks")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.cycle:
        rep = run_cycle(args.agent_root)
        print(json.dumps(rep, indent=2, default=str))
        return
    if args.outcome:
        p = record_outcome(args.agent_root, args.outcome[0], args.outcome[1] == "1")
        print(f"✓ outcome recorded -> {p}")
        return
    q = " ".join(args.query).strip()
    if not q:
        print("usage: recall <agent_root> \"query\"")
        return
    out = recall(args.agent_root, q, k=args.k, use_core=not args.no_core)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(out["context"])
        st = out["stats"]
        print(f"\n# used={st.get('used')} tokens={st.get('tokens')}")


if __name__ == "__main__":
    main()
