"""Live cross-repo integration test — runs against the real Novium Agent skill
sibling folder when present; skips cleanly otherwise. Guards the repo seam."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

SKILL_ROOT = pathlib.Path(__file__).resolve().parents[2] / "Novium Website" / "Novium Agent skill"

def _available():
    return SKILL_ROOT.exists() and (SKILL_ROOT / ".skill").exists()

def test_live_compat_handshake():
    if not _available():
        print("SKIP: sibling skill repo not present")
        return
    from rag_engine.agent_bridge.recall import check_compat
    c = check_compat(SKILL_ROOT)
    assert c["status"] == "ok", f"skill/bridge drift: {c}"
    assert c["skill_declares"], "skill novium.json should declare agent_bridge"
    print(f"handshake ok: skill declares {c['skill_declares']}, bridge {c['bridge_version']}")

def test_live_compile_and_recall():
    if not _available():
        print("SKIP: sibling skill repo not present")
        return
    from rag_engine.agent_bridge import compile_agent_memory, recall, is_stale
    stats = compile_agent_memory(SKILL_ROOT)
    assert stats["engrams"] > 0
    out = recall(SKILL_ROOT, "how should the agent handle memory", k=3)
    assert out["stats"]["used"] >= 1, "live recall should surface memory skills"
    assert not is_stale(SKILL_ROOT), "recall should have refreshed"
    print(f"live ok: {stats['engrams']} engrams, recall used={out['stats']['used']}")

if __name__ == "__main__":
    test_live_compat_handshake()
    test_live_compile_and_recall()
    print("LIVE BRIDGE TESTS PASS")
