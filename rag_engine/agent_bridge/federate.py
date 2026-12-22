"""Agent bridge — federation: recall across every project's compiled memory.

The operator skill's promise — "save a decision in one agent and find it in
another" — extended to projects: scan a workspace root for compiled engram
packs (engram_pack.jsonl / .bpack), recall from all of them, RRF-fuse.

``python -m rag_engine.agent_bridge.federate <workspace_root> "query"``
"""
import json, sys, pathlib, logging
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from ..engram.retriever import EngramRetriever
from ..retrieval.strategies import rrf_fuse_ids

logger = logging.getLogger("rag_engine")

PACK_NAMES = ("engram_pack.bpack", "engram_pack.jsonl")


def discover_packs(workspace_root, max_depth: int = 4) -> list[pathlib.Path]:
    """Find compiled engram packs under a workspace (skips hidden/vendor dirs)."""
    root = pathlib.Path(workspace_root)
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
    packs = []
    base = len(root.parts)
    for p in sorted(root.rglob("*")):
        if len(p.parts) - base > max_depth + 1:
            continue
        if any(part in skip or part.startswith(".novium$") for part in p.parts):
            continue
        if p.is_file() and p.name in PACK_NAMES and ".novium" in str(p.parent):
            packs.append(p)
    return packs


class FederatedRetriever:
    """Recall across multiple projects' memory packs, RRF-fused."""

    def __init__(self, packs: list):
        self.retrievers = []
        for p in packs:
            try:
                root = pathlib.Path(p).parent
                # project name = first path segment above .novium/engrams
                proj = root
                while proj.name in (".novium", "engrams") or proj.name.startswith("."):
                    proj = proj.parent
                self.retrievers.append((root, EngramRetriever(p), proj.name))
            except Exception as e:
                logger.debug(f"federation skipping {p}: {e}")

    def __len__(self):
        return len(self.retrievers)

    def recall(self, query: str, k: int = 6, per_pack: int = 4) -> list[dict]:
        rank_lists, metas = [], {}
        for root, retr, project in self.retrievers:
            hits = retr.recall(query, k=per_pack, touch=True)
            ids = []
            for h in hits:
                eid = h["engram"]["id"]
                ids.append(eid)
                metas[eid] = {"engram": h["engram"], "activation": h["activation"],
                              "project": project}
            rank_lists.append(ids)
        fused = rrf_fuse_ids(rank_lists, k=60)
        order = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for eid, s in order:
            m = metas[eid]
            e = m["engram"]
            out.append({"id": eid, "text": e.get("text", ""), "score": round(s, 4),
                        "activation": m["activation"], "project": m["project"],
                        "type": e.get("type"),
                        "source": (e.get("sources") or [{}])[0].get("title", "?")})
        return out


def federated_recall(workspace_root, query: str, k: int = 6, max_depth: int = 4) -> dict:
    packs = discover_packs(workspace_root, max_depth=max_depth)
    fed = FederatedRetriever(packs)
    hits = fed.recall(query, k=k)
    return {"n_packs": len(fed), "hits": hits}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Federated recall across all compiled agent memories in a workspace")
    ap.add_argument("workspace_root")
    ap.add_argument("query", nargs="+")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    q = " ".join(args.query)
    res = federated_recall(args.workspace_root, q, k=args.k)
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return
    print(f"federated recall over {res['n_packs']} pack(s): {q}")
    for h in res["hits"]:
        print(f"\n[{h['score']:.4f}] ({h['type']}) @{h['project']} :: {h['source']}")
        print("  " + h["text"][:300].replace("\n", "\n  "))


if __name__ == "__main__":
    main()
