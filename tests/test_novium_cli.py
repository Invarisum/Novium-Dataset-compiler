"""novium-ks CLI plug-and-play tests: status, positional args, agent commands, hints."""
import json, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine import novium_cli
from rag_engine.agent_bridge import compile_agent_memory

def test_status_report_shape():
    rep = novium_cli._status_report()
    assert "engine" in rep and "deps" in rep and "backends" in rep and "packs" in rep
    assert isinstance(rep["deps"], dict) and "numpy" in "".join(rep["deps"].keys())
    print("status ok")

def test_pick_auto_model_none_when_down():
    assert novium_cli.pick_auto_model("http://127.0.0.1:9") is None, "no ollama -> no auto model"
    print("auto-pick ok (ollama down -> None)")

def test_model_missing_hints():
    try:
        novium_cli.make_generate_fn("does/not/exist.gguf")
        assert False
    except FileNotFoundError as e:
        assert "gguf not found" in str(e)
    hint = novium_cli._model_missing_hint("qwen3:0.6b", Exception("404"))
    assert "ollama pull" in hint
    hint2 = novium_cli._model_missing_hint("m.gguf", Exception("no module"))
    assert "novium-substrate[runtime]" in hint2
    print("hints ok")

def test_cli_ask_positional_context_mode():
    with tempfile.TemporaryDirectory() as td:
        docs = pathlib.Path(td) / "docs"
        docs.mkdir()
        (docs / "note.md").write_text("# Note\n\nThe deployment uses SSD-first storage with 46-token recall bills.\n", encoding="utf-8")
        rc = novium_cli.main(["ask", "what storage does deployment use?", str(docs),
                              "-o", str(pathlib.Path(td) / "out")])
        assert rc == 0
        print("ask positional ok (context mode, no model)")

def test_cli_status_runs():
    assert novium_cli.main(["status"]) == 0
    print("cli status ok")

def test_cli_agent_commands_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td) / "agent"
        mem = root / ".novium" / "memory"
        mem.mkdir(parents=True, exist_ok=True)
        (mem / "learnings.md").write_text(
            "# Learnings\n\n- The substrate recalls at 0.2 ms with tiny context bills. source: bench\n", encoding="utf-8")
        assert novium_cli.main(["build-agent", str(root)]) == 0
        assert (root / ".novium" / "engrams" / "engram_pack.bpack").exists()
        rc = novium_cli.main(["recall-agent", str(root), "how fast is recall",
                              "-o", str(root / ".novium" / "engrams")])
        assert rc == 0
        assert novium_cli.main(["cycle-agent", str(root)]) == 0
        print("agent CLI commands ok: build-agent / recall-agent / cycle-agent")

def test_version_alignment():
    pj = json.loads(pathlib.Path(__file__).resolve().parents[1].joinpath("pyproject.toml").read_text(encoding="utf-8").split("[project]", 1)[1].split("[project.optional", 1)[0] if False else "{}")
    # pyproject is toml — light check via novium.json instead
    nj = json.loads(pathlib.Path(__file__).resolve().parents[1].joinpath("novium.json").read_text(encoding="utf-8"))
    assert nj["version"] == "1.1.0", f"release version: {nj['version']}"
    print("version ok: novium.json 1.1.0")

if __name__ == "__main__":
    test_status_report_shape()
    test_pick_auto_model_none_when_down()
    test_model_missing_hints()
    test_cli_ask_positional_context_mode()
    test_cli_status_runs()
    test_cli_agent_commands_end_to_end()
    test_version_alignment()
    print("ALL NOVIUM CLI TESTS PASS")
