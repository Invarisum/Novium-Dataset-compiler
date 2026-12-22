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


def recall(agent_root: str, query: str, k: int = 5, auto_refresh: bool = True,
           budget_tokens: int = 500, out_dir=None) -> dict:
    """Agent memory recall: stale->recompile, retrieve, touch, return context block."""
    agent_root = str(agent_root)
    check_compat(agent_root)
    out_dir = pathlib.Path(out_dir) if out_dir else engram_dir(agent_root)
    if auto_refresh and is_stale(agent_root, out_dir):
        compile_agent_memory(agent_root, out_dir)
    pack = find_pack(out_dir)
    if pack is None:
        return {"context": "", "hits": [], "stats": {"error": "no memory compiled"}}
    ctx, stats = context_for_query(pack, query, k=k, budget_tokens=budget_tokens)
    hits = []
    for h in stats.get("hits", []) if isinstance(stats.get("hits"), list) else []:
        hits.append(h)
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
    out = recall(args.agent_root, q, k=args.k)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(out["context"])
        st = out["stats"]
        print(f"\n# used={st.get('used')} tokens={st.get('tokens')}")


if __name__ == "__main__":
    main()
