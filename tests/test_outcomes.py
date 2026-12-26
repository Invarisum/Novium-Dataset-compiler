"""Outcomes dashboard (D5): synthetic rewards fixture -> correct means."""
import json, pathlib, sys, tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.agent_bridge.outcomes import compute_outcomes, load_rewards


def _make_agent_root(td):
    root = pathlib.Path(td)
    mem = root / ".novium" / "memory"
    mem.mkdir(parents=True)
    eng = root / ".novium" / "engrams"
    eng.mkdir(parents=True)
    # pack with 4 engrams: two touched (high strength), two weak/untouched
    pack = [
        {"id": "eng-good-1", "type": "semantic", "text": "good memory one",
         "strength": 0.9, "importance": 0.8, "access_count": 5,
         "created_at": "2026-12-20T00:00:00Z", "sources": []},
        {"id": "eng-good-2", "type": "semantic", "text": "good memory two",
         "strength": 0.85, "importance": 0.7, "access_count": 3,
         "created_at": "2026-12-20T00:00:00Z", "sources": []},
        {"id": "eng-weak-1", "type": "semantic", "text": "weak memory one",
         "strength": 0.02, "importance": 0.4, "access_count": 0,
         "created_at": "2026-12-20T00:00:00Z", "sources": []},
        {"id": "eng-weak-2", "type": "semantic", "text": "weak memory two",
         "strength": 0.01, "importance": 0.3, "access_count": 0,
         "created_at": "2026-12-20T00:00:00Z", "sources": []},
    ]
    (eng / "engram_pack.jsonl").write_text(
        "\n".join(json.dumps(e) for e in pack) + "\n", encoding="utf-8")
    # rewards: good-1 rewarded twice (1, 1), good-2 once (1), weak-1 never, weak-2 once negative (-0.3)
    rewards = [
        {"engram_id": "eng-good-1", "reward": 1.0,
         "ts": "2026-12-23T10:00:00Z"},
        {"engram_id": "eng-good-1", "reward": 1.0,
         "ts": "2026-12-23T11:00:00Z"},
        {"engram_id": "eng-good-2", "reward": 1.0,
         "ts": "2026-12-23T12:00:00Z"},
        {"engram_id": "eng-weak-2", "reward": -0.3,
         "ts": "2026-12-23T13:00:00Z"},
    ]
    (mem / "rewards.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rewards) + "\n", encoding="utf-8")
    return root


def test_outcomes_means():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        rep = compute_outcomes(root)
        assert rep["rewards_recorded"] == 4
        assert rep["recall"]["total_engrams"] == 4
        assert rep["recall"]["touched_engrams"] == 2
        assert rep["recall"]["hit_rate"] == 0.5
        means = {d["engram_id"]: d["mean_reward"] for d in rep["reward"]["top"] + rep["reward"]["bottom"]}
        assert means["eng-good-1"] == 1.0
        assert means["eng-good-2"] == 1.0
        assert means["eng-weak-2"] == -0.3
        # eng-weak-1 has no rewards -> not in mean_reward
        assert "eng-weak-1" not in means
        # decay candidates: weak engrams with low strength AND reward ~= 0.
        # eng-weak-1 has no rewards -> candidate. eng-weak-2 has reward -0.3
        # (not ~= 0) -> excluded.
        dc_ids = {d["engram_id"] for d in rep["decay_candidates"]}
        assert "eng-weak-1" in dc_ids
        assert "eng-weak-2" not in dc_ids  # has non-zero reward
        assert "eng-good-1" not in dc_ids
        print("PASS outcomes means", rep["reward"])


def test_outcomes_empty_rewards_exit_zero():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / ".novium" / "engrams").mkdir(parents=True)
        rep = compute_outcomes(root)
        assert rep["rewards_recorded"] == 0
        assert rep["recall"]["total_engrams"] == 0
        assert rep["recall"]["hit_rate"] == 0.0
        assert rep["reward"]["top"] == []
        assert rep["decay_candidates"] == []
        print("PASS outcomes empty")


def test_outcomes_since_window():
    with tempfile.TemporaryDirectory() as td:
        root = _make_agent_root(td)
        # only rewards within last 100 days (all are Dec 23, within window) -> 4
        rep = compute_outcomes(root, since_days=100)
        assert rep["rewards_recorded"] == 4
        # window of 0 days -> none (all rewards are in the past relative to now)
        rep0 = compute_outcomes(root, since_days=0)
        assert rep0["rewards_recorded"] == 0
        print("PASS outcomes since window")


if __name__ == "__main__":
    test_outcomes_means()
    test_outcomes_empty_rewards_exit_zero()
    test_outcomes_since_window()
    print("ALL OUTCOMES TESTS PASSED")
