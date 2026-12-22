"""Agent bridge tests — memory->engram loop, recall, RL rewards, federation."""
import json, sys, pathlib, tempfile, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.agent_bridge import (iter_agent_chunks, compile_agent_memory, is_stale,
                                     recall, record_outcome, run_cycle, engram_dir,
                                     discover_packs, FederatedRetriever)
from rag_engine.engram.retriever import EngramRetriever

def make_agent_root(td: pathlib.Path, name="agentA"):
    root = td / name
    mem = root / ".novium" / "memory"
    mem.mkdir(parents=True, exist_ok=True)
    (mem / "decisions.md").write_text(
        "# Novium Decisions\n\nDated decision log. Append-only.\n\n"
        "## 2026-12-20 — chose SQLite over Postgres for the agent memory\n"
        "We picked SQLite + FTS5 because the substrate must run on SSD without a server. Outcome: worked.\n\n"
        "## 2026-12-21 — adopted binary engram packs\n"
        "Switched to .bpack binary storage to fit ~1M engrams per GB. Outcome: 2.1x smaller.\n", encoding="utf-8")
    (mem / "learnings.md").write_text(
        "# Novium Learnings\n\nPatterns that worked / didn't. Append-only.\n"
        "- Engram recall costs 0.23ms and 0.002MB — use it instead of re-reading files. source: bench\n"
        "- Silent context truncation in Ollama causes most 'it forgot' reports. source: reddit\n"
        "- Gekhman filter prevents training on unknown facts. source: paper\n", encoding="utf-8")
    sk = root / ".skill" / "skills"
    sk.mkdir(parents=True, exist_ok=True)
    (sk / "ship.md").write_text("# NOVIUM SHIP SKILL v1.0\n\n## ROLE\nShip: run tests, create PR with evidence.\n\n## HOW\nRun pytest, then commit, then push.\n", encoding="utf-8")
    core = root / ".skill"
    (core / "skill.md").write_text("# NOVIUM OPERATOR SKILL v1.0\n\n## MEMORY\nCheck your own notes before the web. Write back what you learn.\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("# NOVIUM OPERATOR\n\nMemory first: check notes before web.\n", encoding="utf-8")
    return root

def test_ingest_parses_all_layers():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        chunks = list(iter_agent_chunks(root))
        kinds = {}
        for c in chunks:
            kinds[c.metadata["kind"]] = kinds.get(c.metadata["kind"], 0) + 1
        assert kinds.get("decision", 0) >= 2, f"decisions parsed: {kinds}"
        assert kinds.get("learning", 0) >= 3, "one trace per learning line"
        assert kinds.get("skill", 0) >= 1, "skill library is procedural"
        assert kinds.get("core", 0) >= 2, "doctrine + AGENTS.md"
        for c in chunks:
            assert c.metadata["source_path"], "every claim cites its source"
        print(f"ingest ok: {len(chunks)} chunks {kinds}")

def test_compile_and_recall():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        stats = compile_agent_memory(root)
        assert stats["engrams"] >= 6
        assert pathlib.Path(stats["pack"]).exists()
        assert (pathlib.Path(td) / "agentA" / ".novium" / "engrams" / "brain.json").exists()
        out = recall(root, "why did we choose SQLite for memory")
        assert out["stats"]["used"] >= 1, "recall finds the SQLite decision"
        assert "SQLite" in out["context"] or "sqlite" in out["context"].lower()
        assert out["stats"]["tokens"] <= 500, "context bill stays tiny"
        print(f"recall ok: used={out['stats']['used']} tokens={out['stats']['tokens']}")

def test_staleness_auto_refresh():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        compile_agent_memory(root)
        assert not is_stale(root), "fresh compile is not stale"
        time.sleep(0.02)
        mem = root / ".novium" / "memory" / "learnings.md"
        mem.write_text(mem.read_text(encoding="utf-8") +
                       "- New learning: federation lets one operator recall across projects. source: design\n", encoding="utf-8")
        assert is_stale(root), "edited memory must be stale"
        out = recall(root, "federation across projects", k=3)  # auto_refresh=True
        assert not is_stale(root), "recall refreshed the pack"
        assert "federation" in out["context"].lower(), "new learning is recallable after refresh"
        print("staleness ok: edit -> stale -> auto-refresh -> recallable")

def test_rl_rewards_strengthen():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        compile_agent_memory(root)
        pack = root / ".novium" / "engrams" / "engram_pack.bpack"
        r = EngramRetriever(pack)
        target = r.engrams[0]["id"]
        s_before = r.engrams[0]["strength"]
        record_outcome(root, target, helpful=True)
        record_outcome(root, target, helpful=True)
        rep = run_cycle(root)
        assert rep["consumed_rewards"] == 2, f"rewards consumed: {rep}"
        r2 = EngramRetriever(pack)
        s_after = [e["strength"] for e in r2.engrams if e["id"] == target][0]
        assert s_after > s_before, f"rewarded engram strengthened: {s_before} -> {s_after}"
        assert not (root / ".novium" / "memory" / "rewards.jsonl").exists(), "rewards consumed and cleared"
        print(f"RL ok: strength {s_before} -> {s_after} after 2 helpful outcomes")

def test_federation_across_projects():
    with tempfile.TemporaryDirectory() as td:
        rootA = make_agent_root(pathlib.Path(td), "projectA")
        rootB = make_agent_root(pathlib.Path(td), "projectB")
        compile_agent_memory(rootA)
        compile_agent_memory(rootB)
        packs = discover_packs(td)
        assert len(packs) >= 2, f"discovered packs: {packs}"
        fed = FederatedRetriever(packs)
        assert len(fed) >= 2
        hits = fed.recall("why sqlite over postgres", k=4)
        assert hits
        assert any("projectA" in h["project"] or "projectB" in h["project"] for h in hits)
        projects = {h["project"] for h in hits}
        assert len(projects) >= 1
        print(f"federation ok: {len(packs)} packs, projects={sorted(projects)}")

def test_cortex_and_qa_artifacts():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        stats = compile_agent_memory(root)
        edir = engram_dir(root)
        assert (edir / "qa_dataset.jsonl").exists(), "skill-pack training rows built"
        qa_rows = [json.loads(l) for l in (edir / "qa_dataset.jsonl").read_text(encoding="utf-8").splitlines()]
        assert qa_rows and all("question" in r for r in qa_rows)
        assert stats.get("qa", {}).get("rows", 0) >= 1
        assert "cortex" in stats, "cortex vectors compiled from agent concepts"
        print(f"artifacts ok: qa={len(qa_rows)} rows, cortex={stats['cortex'].get('concepts', [])[:3]}")

def test_eval_runs_on_agent_memory():
    with tempfile.TemporaryDirectory() as td:
        root = make_agent_root(pathlib.Path(td))
        compile_agent_memory(root)
        from rag_engine.evaluation.knowledge_eval import run_eval
        def gen_fn(prompt):
            if "### Notes:" in prompt:
                notes = prompt.split("### Notes:")[1].split("### Question")[0]
                line = next((l for l in notes.splitlines() if l.strip().startswith("- ")), "")
                return " ".join(line.replace("- ", "").split()[:18])
            return "unknown"
        rep = run_eval(engram_dir(root), generate_fn=gen_fn, strategy="engram", n=10)
        assert rep["substrate_accuracy"] >= rep["bare_accuracy"]
        print(f"agent eval ok: bare={rep['bare_accuracy']} substrate={rep['substrate_accuracy']}")

if __name__ == "__main__":
    test_ingest_parses_all_layers()
    test_compile_and_recall()
    test_staleness_auto_refresh()
    test_rl_rewards_strengthen()
    test_federation_across_projects()
    test_cortex_and_qa_artifacts()
    test_eval_runs_on_agent_memory()
    print("ALL AGENT BRIDGE TESTS PASS")
