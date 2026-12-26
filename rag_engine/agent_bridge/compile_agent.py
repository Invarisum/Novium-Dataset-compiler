"""Agent bridge — compile: agent memory -> engram substrate (the full loop).

``python -m rag_engine.agent_bridge.compile_agent <agent_root>``

Compiles the operator skill's memory layer into:
- ``<agent_root>/.novium/engrams/engram_pack.bpack``  (binary, recall-ready)
- ``brain.json`` (concept graph), ``cortex_vectors.json`` + cvec GGUFs
- ``qa_dataset.jsonl`` (skill-pack training rows, Gekhman-ready)
- ``agent_memory_manifest.json`` (stats + source mtimes for staleness)

Staleness: ``is_stale()`` compares ingested source mtimes against the
manifest — recall auto-refreshes when the agent has written new memory.
"""
import json, sys, pathlib, time, logging
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from ..engram.compiler import compile_engram
from ..engram.retriever import find_pack
from ..engram.steering import compile_cortex, MockBackend, TransformersBackend
from ..engram.scheduler import run_cycle as scheduler_cycle
from ..training.qa import build_qa_dataset
from ..utils.helpers import estimate_tokens
from .ingest import iter_agent_chunks, source_files

logger = logging.getLogger("rag_engine")

BRIDGE_VERSION = "1.0"


def engram_dir(agent_root) -> pathlib.Path:
    return pathlib.Path(agent_root) / ".novium" / "engrams"


def compile_agent_memory(agent_root, out_dir=None, pack_format: str = "binary",
                         llm_fn=None, cortex_backend=None, with_qa: bool = True,
                         with_cortex: bool = True) -> dict:
    agent_root = pathlib.Path(agent_root)
    out_dir = pathlib.Path(out_dir) if out_dir else engram_dir(agent_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = list(iter_agent_chunks(agent_root))
    if not chunks:
        raise ValueError(f"no agent memory found under {agent_root} "
                         f"(need .novium/memory/*.md or .skill/)")
    # core memory blocks: always-hot tier pinned by the `block: core` entry marker
    core_blocks = []
    for c in chunks:
        if c.metadata.get("block") == "core":
            tb = int(estimate_tokens(c.text))
            core_blocks.append({
                "name": c.metadata.get("entry_id") or c.id,
                "text": c.text,
                "budget_tokens": min(tb, 300),
                "sources": [{"source": c.source, "title": c.title}],
            })
    core_path = out_dir / "core_blocks.json"
    tmp = core_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"core_blocks": core_blocks,
                               "total_tokens": sum(cb["budget_tokens"] for cb in core_blocks)},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(core_path)
    stats = compile_engram(chunks, None, out_dir, consolidate=True,
                           pack_format=pack_format, pack_embed_mode="fp16")
    stats["bridge_version"] = BRIDGE_VERSION
    stats["agent_root"] = str(agent_root)
    stats["core_blocks"] = len(core_blocks)
    # cortex vectors from the agent's own concepts (behavioral steering)
    if with_cortex:
        try:
            cstats = compile_cortex(out_dir / "engram_pack.jsonl" if pack_format == "jsonl" else None or (find_pack(out_dir) or out_dir / "engram_pack.jsonl"),
                                    out_dir / "brain.json", out_dir,
                                    backend=cortex_backend or MockBackend(),
                                    model_hint=pathlib.Path(agent_root).name, top=8)
            stats["cortex"] = cstats
        except Exception as e:
            logger.debug(f"cortex compile skipped: {e}")
            stats["cortex"] = {"concepts": []}
    # QA rows for skill-pack training (Gekhman filter applied at train time)
    if with_qa:
        try:
            qstats = build_qa_dataset(find_pack(out_dir), out_dir / "qa_dataset.jsonl")
            stats["qa"] = qstats
        except Exception as e:
            logger.debug(f"qa build skipped: {e}")
    # manifest with source mtimes -> staleness detection
    manifest = {
        "version": BRIDGE_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agent_root": str(agent_root),
        "stats": {k: v for k, v in stats.items() if k != "rows"},
        "source_mtimes": {str(p): p.stat().st_mtime for p in source_files(agent_root)},
    }
    mpath = out_dir / "agent_memory_manifest.json"
    tmp = mpath.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(mpath)
    logger.info(f"agent memory compiled -> {out_dir} ({stats['engrams']} engrams)")
    return stats


def is_stale(agent_root, out_dir=None) -> bool:
    """True when agent memory changed after the last compile."""
    agent_root = pathlib.Path(agent_root)
    out_dir = pathlib.Path(out_dir) if out_dir else engram_dir(agent_root)
    mpath = out_dir / "agent_memory_manifest.json"
    if not mpath.exists():
        return True
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return True
    recorded = manifest.get("source_mtimes", {})
    current = {str(p): p.stat().st_mtime for p in source_files(agent_root)}
    if set(recorded) != set(current):
        return True
    return any(abs(current[k] - recorded[k]) > 1e-6 for k in current)


def run_cycle(agent_root, out_dir=None) -> dict:
    """RL cycle: consume pending recall/reward events, decay, prune, save."""
    agent_root = pathlib.Path(agent_root)
    out_dir = pathlib.Path(out_dir) if out_dir else engram_dir(agent_root)
    pack = find_pack(out_dir)
    if pack is None:
        raise ValueError("no engram pack — compile first")
    events = []
    rfile = agent_root / ".novium" / "memory" / "rewards.jsonl"
    if rfile.exists():
        for line in rfile.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                events.append((ev["engram_id"], float(ev.get("reward", 0.5))))
            except Exception:
                continue
    rep = scheduler_cycle(pack, prune=True)
    rep["consumed_rewards"] = len(events)
    if events:
        # rewards applied through the scheduler's reinforce path
        from ..engram.scheduler import EngramScheduler
        s = EngramScheduler(pack)
        s.reinforce(events=events)
        rep["reinforced"] = len(events)
        s.retriever.save()
    if rfile.exists():
        rfile.unlink()  # consumed
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Compile the Novium Operator Skill's memory into an engram substrate")
    ap.add_argument("agent_root")
    ap.add_argument("-o", "--out", default=None, help="output dir (default <agent_root>/.novium/engrams)")
    ap.add_argument("--pack-format", choices=["jsonl", "binary"], default="binary")
    ap.add_argument("--cycle", action="store_true", help="run the RL decay/reinforce cycle instead of compiling")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()
    if args.cycle:
        rep = run_cycle(args.agent_root, args.out)
    else:
        rep = compile_agent_memory(args.agent_root, args.out, pack_format=args.pack_format)
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(f"OK engrams={rep.get('engrams')} -> {rep.get('pack')}")


if __name__ == "__main__":
    main()
