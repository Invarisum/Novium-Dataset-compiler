"""Engram scheduler tests: decay, RL reinforcement (delta rule), prune/restore."""
import json, sys, pathlib, tempfile, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.scheduler import EngramScheduler, run_cycle

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-20T00:00:00Z"})

DOCS = [
    mk("c1", "Neural networks train with gradient descent over many epochs minimizing loss."),
    mk("c2", "Quantum computing uses qubits in superposition for exponential speedups."),
    mk("c3", "The Novium Runtime ships with the Universal Package Manager and SDK."),
]

def build(td: pathlib.Path):
    compile_engram(DOCS, None, td, consolidate=False)
    return td / "engram_pack.jsonl"

def test_decay_fades_untouched():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        s = EngramScheduler(pack, decay_days=30.0)
        # backdate the memories 60 days so the half-life has something to eat
        old = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60 * 86400))
        for e in s.retriever.engrams:
            e["created_at"] = old
        before = {e["id"]: e["strength"] for e in s.retriever.engrams}
        rep = s.decay()
        assert rep["decayed"] == len(before)
        for e in s.retriever.engrams:
            expected = round(before[e["id"]] * (0.5 ** 2), 4)  # 60d = 2 half-lives, pure decay no floor
            assert e["strength"] == expected, f"60 days at 30d half-life -> 25%: {before[e['id']]} -> {expected}"
            assert e["importance"] < before[e["id"]], "importance fades slower but fades"
        print(f"decay ok: {list(before.values())} -> {[e['strength'] for e in s.retriever.engrams]}")

def test_reinforce_delta_rule():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        s = EngramScheduler(pack, learn_rate=0.2)
        # explicit reward event
        eid = s.retriever.engrams[0]["id"]
        s0 = s.retriever.engrams[0]["strength"]
        rep = s.reinforce(events=[(eid, 0.9)])
        assert rep["reinforced"] == 1 and rep["avg_reward"] == 0.9
        e = s.retriever._by_id[eid]
        expected = round(min(1.0, s0 + 0.2 * (0.9 - s0)), 4)
        assert e["strength"] == expected, f"delta rule s<-s+a(R-s): {s0} -> {expected}"
        assert e["r_ema"] == round(0.0 * 0.8 + 0.9 * 0.2, 4), "reward EMA updated"
        assert e["last_reinforced"]
        # converges toward reward over repeated events
        for _ in range(30):
            s.reinforce(events=[(eid, 0.9)])
        assert s.retriever._by_id[eid]["strength"] > 0.85, "strength converges to reward"
        print(f"reinforce ok: {s0} -> {s.retriever._by_id[eid]['strength']} after 31 rewards")

def test_retriever_leaves_reward_signal():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        r = EngramRetriever(pack)
        hits = r.recall("quantum qubits superposition", k=1)
        assert hits[0]["engram"].get("last_activation") == hits[0]["activation"]
        r.save()
        # scheduler consumes pending rewards automatically
        s = EngramScheduler(pack)
        rep = s.cycle()
        assert rep["reinforced"] == 1, f"pending reward consumed, got {rep['reinforced']}"
        top = [e for e in s.retriever.engrams if "Quantum" in e["text"]][0]
        assert top["strength"] > 0.5, "recalled engram strengthened"
        assert "last_activation" not in top, "reward consumed"
        print(f"rl loop ok: reinforced={rep['reinforced']} avg_reward={rep['avg_reward']}")

def test_prune_and_restore():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        s = EngramScheduler(pack)
        # crush one engram below floor -> prune archives it
        victim = s.retriever.engrams[0]
        victim["strength"] = 0.02
        arch = pack.parent / "engram_pruned.jsonl"
        assert not arch.exists()
        rep = s.cycle()
        assert rep["prune"]["pruned"] == 1 and arch.exists()
        assert len(s.retriever.engrams) == 2
        rows = [json.loads(l) for l in arch.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["id"] == victim["id"] and rows[0]["pruned_at"]
        # pack saved without the victim
        live = [json.loads(l) for l in pack.read_text(encoding="utf-8").splitlines()]
        assert len(live) == 2
        # restore brings it back with rehearsal bonus
        n = s.restore([victim["id"]])
        assert n == 1 and not arch.exists()
        back = s.retriever._by_id[victim["id"]]
        assert back["strength"] == 0.12, "restore adds rehearsal bonus (floor 0.05 + 0.10 -> capped at strength+0.1)"
        live = [json.loads(l) for l in pack.read_text(encoding="utf-8").splitlines()]
        assert len(live) == 3
        print(f"prune/restore ok: pruned 1 -> restored 1, pack back to {len(live)}")

def test_run_cycle_report():
    with tempfile.TemporaryDirectory() as td:
        pack = build(pathlib.Path(td))
        rep = run_cycle(pack, prune=False)
        assert rep["engrams"] == 3 and rep["decayed"] == 3
        report_file = pack.parent / "engram_schedule_report.json"
        assert report_file.exists()
        r2 = json.loads(report_file.read_text(encoding="utf-8"))
        assert r2["version"] == "1.0" and "stats" in r2
        print(f"cycle report ok: {rep['engrams']} engrams, avg_reward={rep['avg_reward']}")

if __name__ == "__main__":
    test_decay_fades_untouched()
    test_reinforce_delta_rule()
    test_retriever_leaves_reward_signal()
    test_prune_and_restore()
    test_run_cycle_report()
    print("ALL SCHEDULER TESTS PASS")
