"""Agent bridge — outcomes dashboard.

Aggregates route-outcome rewards (``agent_bridge/recall.py:record_outcome``) and
the scheduler report into a human- and machine-readable memory-health report::

    novium-ks outcomes-agent <agent_root> [--json] [--since 30d]

Reports:
  - recall hit rate (touched engrams / total engrams)
  - mean reward per engram (top 10 / bottom 10)
  - decay candidates: strength below floor AND reward ~= 0
    (joined against ``engram_schedule_report.json`` / pack strength)
  - memory growth / week (engrams created in the last 7 days)

Exit 0 on empty rewards (nothing recorded yet). Rewards are accumulated into an
append-only ``.novium/memory/outcomes.jsonl`` so the dashboard keeps meaning
after ``cycle-agent`` consumes (and deletes) ``rewards.jsonl``.
"""
import json, pathlib, time, logging, argparse
from datetime import datetime, timezone, timedelta
from collections import defaultdict

logger = logging.getLogger("rag_engine")

REWARDS_FILE = ".novium/memory/rewards.jsonl"
OUTCOMES_FILE = ".novium/memory/outcomes.jsonl"
SCHEDULE_REPORT = ".novium/engrams/engram_schedule_report.json"


def _parse_iso(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _now():
    return time.time()


def _read_jsonl(path: pathlib.Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def load_rewards(agent_root, since_days=None):
    """Return reward rows (newest first), optionally filtered to since_days.

    Combines fresh ``rewards.jsonl`` with the append-only history file
    (``outcomes.jsonl``) so the dashboard survives ``cycle-agent`` consuming
    ``rewards.jsonl``. Duplicate rows for the same engram_id are kept (each is a
    distinct recorded reward); callers dedupe by engram_id when computing means.
    """
    root = pathlib.Path(agent_root)
    rewards = _read_jsonl(root / REWARDS_FILE)
    # accumulate history so the dashboard survives cycle-agent consuming rewards.jsonl
    hist = _read_jsonl(root / OUTCOMES_FILE)
    all_rows = hist + rewards
    if since_days is not None:
        cutoff = _now() - since_days * 86400.0
        all_rows = [r for r in all_rows if _parse_iso(r.get("ts")) is not None
                    and _parse_iso(r.get("ts")) >= cutoff]
    all_rows.sort(key=lambda r: r.get("ts", ""), reverse=True)
    return all_rows


def _persist_outcome(agent_root, row):
    root = pathlib.Path(agent_root)
    p = root / OUTCOMES_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_outcome(agent_root, engram_id, helpful=True):
    """Record a route-outcome reward (mirrors recall.record_outcome, keeps history)."""
    root = pathlib.Path(agent_root)
    rfile = root / REWARDS_FILE
    rfile.parent.mkdir(parents=True, exist_ok=True)
    row = {"engram_id": engram_id, "reward": 1.0 if helpful else -0.3,
           "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(rfile, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _persist_outcome(agent_root, row)
    return rfile


def compute_outcomes(agent_root, since_days=None):
    """Build the outcomes report dict."""
    root = pathlib.Path(agent_root)
    rewards = load_rewards(agent_root, since_days=since_days)

    # pack + schedule report (for decay candidates)
    engrams_dir = root / ".novium" / "engrams"
    from ..engram.retriever import find_pack
    pack = find_pack(engrams_dir)
    engrams = []
    if pack:
        from ..engram.retriever import EngramRetriever
        retriever = EngramRetriever(pack)
        engrams = retriever.engrams
    by_id = {e["id"]: e for e in engrams}

    sched = {}
    sched_path = engrams_dir / "engram_schedule_report.json"
    if sched_path.exists():
        try:
            sched = json.loads(sched_path.read_text(encoding="utf-8"))
        except Exception:
            sched = {}

    # --- recall hit rate ---
    total = len(engrams)
    touched = sum(1 for e in engrams if int(e.get("access_count", 0)) > 0)
    hit_rate = round(touched / total, 4) if total else 0.0

    # --- mean reward per engram ---
    per_engram = defaultdict(list)
    for r in rewards:
        per_engram[r["engram_id"]].append(float(r.get("reward", 0.0)))
    mean_reward = {eid: round(sum(v) / len(v), 4) for eid, v in per_engram.items()}
    ranked = sorted(mean_reward.items(), key=lambda kv: -kv[1])
    top = ranked[:10]
    bottom = ranked[-10:][::-1]  # worst first

    # --- decay candidates: strength low AND reward ~= 0 ---
    floor = 0.05
    decay_candidates = []
    for eid, e in by_id.items():
        strength = float(e.get("strength", 0.5))
        mr = mean_reward.get(eid)
        if strength < floor and (mr is None or abs(mr) < 0.05):
            decay_candidates.append({
                "engram_id": eid,
                "strength": strength,
                "mean_reward": mr,
                "type": e.get("type"),
                "text": (e.get("text", "") or "")[:80],
            })
    decay_candidates.sort(key=lambda d: d["strength"])

    # --- memory growth / week ---
    week_ago = _now() - 7 * 86400.0
    growth_week = sum(1 for e in engrams
                      if _parse_iso(e.get("created_at")) is not None
                      and _parse_iso(e.get("created_at")) >= week_ago)

    report = {
        "agent_root": str(root),
        "since_days": since_days,
        "rewards_recorded": len(rewards),
        "recall": {
            "total_engrams": total,
            "touched_engrams": touched,
            "hit_rate": hit_rate,
        },
        "reward": {
            "per_engram_count": len(mean_reward),
            "top": [{"engram_id": eid, "mean_reward": mr} for eid, mr in top],
            "bottom": [{"engram_id": eid, "mean_reward": mr} for eid, mr in bottom],
        },
        "decay_candidates": decay_candidates,
        "growth": {
            "engrams_last_7d": growth_week,
            "total_engrams": total,
        },
    }
    return report


def fmt_report(report):
    """Human-readable rendering of the outcomes report."""
    lines = []
    lines.append(f"Outcomes dashboard — {report['agent_root']}")
    if report["since_days"] is not None:
        lines.append(f"window: last {report['since_days']} days")
    lines.append("")
    r = report["recall"]
    lines.append(f"recall hit rate : {r['hit_rate']*100:.1f}%  "
                 f"({r['touched_engrams']}/{r['total_engrams']} engrams touched)")
    lines.append("")
    rew = report["reward"]
    lines.append(f"rewards recorded : {report['rewards_recorded']}")
    lines.append(f"engrams with rewards : {rew['per_engram_count']}")
    if rew["top"]:
        lines.append("top rewarded engrams:")
        for d in rew["top"]:
            lines.append(f"  {d['mean_reward']:+.3f}  {d['engram_id']}")
    if rew["bottom"]:
        lines.append("bottom rewarded engrams:")
        for d in rew["bottom"]:
            lines.append(f"  {d['mean_reward']:+.3f}  {d['engram_id']}")
    lines.append("")
    dc = report["decay_candidates"]
    lines.append(f"decay candidates : {len(dc)} "
                 f"(strength < floor and reward ~= 0)")
    for d in dc[:10]:
        mr = "n/a" if d["mean_reward"] is None else f"{d['mean_reward']:+.3f}"
        lines.append(f"  strength={d['strength']:.3f} reward={mr}  {d['engram_id']}  {d['text']}")
    lines.append("")
    g = report["growth"]
    lines.append(f"memory growth : {g['engrams_last_7d']} new engrams last 7 days "
                 f"(total {g['total_engrams']})")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="outcomes-agent",
                                 description="Outcomes dashboard over agent route-outcome rewards")
    ap.add_argument("agent_root")
    ap.add_argument("--json", action="store_true", help="machine-readable JSON output")
    ap.add_argument("--since", type=int, default=None, metavar="DAYS",
                    help="only count rewards from the last N days")
    args = ap.parse_args(argv)
    report = compute_outcomes(args.agent_root, since_days=args.since)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(fmt_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
