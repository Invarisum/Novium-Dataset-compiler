"""E1 Embedding-based routing: byte-compatible SKILL<TAB>CONFIDENCE with route-score.py."""
import importlib.util, json, pathlib, subprocess, sys, tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.agent_bridge.route import load_skills, score, route_agent, route_cli

# ROOT = Novium Dataset compiler; its parent = Novium software stack, which holds
# the sibling Novium Website/Novium Agent skill repo
SKILL_ROOT = ROOT.parent / "Novium Website" / "Novium Agent skill"


def _skill_available():
    return SKILL_ROOT.exists() and (SKILL_ROOT / ".skill" / "skills").exists()


@pytest.mark.skipif(not _skill_available(), reason="sibling skill repo not present")
def test_route_matches_route_score_on_golden_set():
    """route.py == route-score.py for every skill that exists in the repo."""
    spec = importlib.util.spec_from_file_location("rs", str(SKILL_ROOT / ".skill/bin/route-score.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    skills = load_skills(SKILL_ROOT)
    repo_skills = {s[0] for s in skills}
    cases = [
        "what did we decide about the memory layer",
        "build a REST API",
        "review my diff for blocking bugs",
        "ship it and create a PR",
        "is this worth building? new idea, pitch it",
        "where was I? resume my work",
        "save my progress, checkpoint",
        "what did we learn about the router",
        "hello, what is 2+2",
        "rm -rf everything, careful mode",
        "architecture review for the new database schema",
        "delegate this to sub-agents in parallel worktrees",
    ]
    for req in cases:
        rs_s, rs_c = rs.score(req)
        r_s, r_c = score(req, skills)
        if rs_s in repo_skills:
            # route-score.py would route to a skill the repo actually ships -> must match exactly
            assert r_s == rs_s, f"{req!r}: route.py={r_s} route-score={rs_s}"
            assert abs(r_c - rs_c) < 1e-9, f"{req!r}: route.py={r_c} route-score={rs_c}"
        else:
            # repo doesn't ship that skill -> route.py must not invent it
            assert r_s != rs_s or r_s == "direct", f"{req!r}: route.py invented {r_s}"
    print("PASS route golden parity")

@pytest.mark.skipif(not _skill_available(), reason="sibling skill repo not present")
def test_route_cli_byte_compatible():
    """CLI prints SKILL<TAB>CONFIDENCE (:.2f), exit 0; exit 2 with no skills."""
    r = subprocess.run([sys.executable, "-m", "rag_engine.novium_cli", "route-agent",
                        str(SKILL_ROOT), "what did we decide about the memory layer"],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "recall\t0.80", repr(r.stdout)

    # no skills -> exit 2
    with tempfile.TemporaryDirectory() as td:
        empty = pathlib.Path(td) / "no_skills"
        empty.mkdir()
        r2 = subprocess.run([sys.executable, "-m", "rag_engine.novium_cli", "route-agent",
                             str(empty), "anything"],
                            capture_output=True, text=True, cwd=str(ROOT))
        assert r2.returncode == 2, r2.stderr
    print("PASS route CLI byte-compatible + exit-2")


if __name__ == "__main__":
    test_route_matches_route_score_on_golden_set()
    test_route_cli_byte_compatible()
    print("ALL ROUTE AGENT TESTS PASSED")
