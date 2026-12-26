"""`novium` — the one-command entry point.

    novium demo                                 # 60-second wow (no model needed)
    novium build --docs ./my-notes              # compile the substrate
    novium ask "how do I X" --docs ./my-notes   # grounded answer + sources
    novium ask "..." --model qwen3:0.6b         # ...answered by your local model
    novium recall ./my-notes "query"            # raw memory context
    novium bench --docs ./my-notes              # latency / RAM / context-bill table
    novium eval --model tiny.gguf [--big 7b.gguf]

Model resolution for `ask`/`eval`:
- ``ollama:<name>``           -> Ollama HTTP API (localhost:11434) — no extra deps
- ``path/to/model.gguf``      -> llama-cpp-python (lazy import)
- ``<name>`` (no suffix)      -> treated as an Ollama model name
"""
import json, sys, pathlib, argparse, time

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1]))


# ---------------- backends ----------------
def make_generate_fn(model: str, ollama_url: str = "http://127.0.0.1:11434"):
    """model -> generate(prompt)->str. ollama:<name> | path.gguf | <ollama name>."""
    if model.startswith("ollama:"):
        return _ollama_fn(model.split(":", 1)[1], ollama_url)
    p = pathlib.Path(model)
    if p.suffix.lower() == ".gguf":
        if not p.exists():
            raise FileNotFoundError(f"gguf not found: {model}")
        try:
            from .evaluation.knowledge_eval import LlamaCppBackend
            return LlamaCppBackend(model).generate
        except ImportError as e:
            raise RuntimeError(_model_missing_hint(model, e))
    return _ollama_fn(model, ollama_url)


def _ollama_fn(name: str, ollama_url: str):
    import requests

    def generate(prompt: str, max_tokens: int = 200) -> str:
        try:
            r = requests.post(f"{ollama_url}/api/generate",
                              json={"model": name, "prompt": prompt, "stream": False,
                                    "options": {"temperature": 0.1, "num_predict": max_tokens}},
                              timeout=300)
            r.raise_for_status()
        except requests.exceptions.HTTPError as e:
            hint = _model_missing_hint(name, e)
            raise RuntimeError(f"ollama: {e} — {hint}") from e
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError("ollama not reachable — start it (ollama serve) or pass a .gguf path") from e
        return r.json().get("response", "").strip()
    return generate


def ollama_ok(url: str = "http://127.0.0.1:11434") -> bool:
    try:
        import requests
        return requests.get(f"{url}/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


def ollama_models(url: str = "http://127.0.0.1:11434") -> list[str]:
    try:
        import requests
        r = requests.get(f"{url}/api/tags", timeout=3)
        return [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
    except Exception:
        return []


def pick_auto_model(ollama_url: str = "http://127.0.0.1:11434") -> str | None:
    """Plug-and-play model pick: prefer a small instruct model if present, else first."""
    models = ollama_models(ollama_url)
    if not models:
        return None
    prefer = ("0.6b", "1.7b", "0.5b", "2b", "3b", "4b", "1b", "8b", "9b", "12b")
    for p in prefer:
        for m in models:
            if p in m.lower():
                return f"ollama:{m}"
    return f"ollama:{models[0]}"


def _model_missing_hint(model: str, err: Exception) -> str:
    if "ollama" in model.lower() or ":" in model:
        return f"model not found — run:  ollama pull {model.split(':')[-1] if not model.startswith('ollama:') else model.split(':', 1)[1]}"
    return (f"GGUF backend needs llama-cpp-python:  pip install \"novium-substrate[runtime]\"\n"
            f"  (original error: {err})")


def _status_report() -> dict:
    rep = {"engine": {"cpp": False}, "deps": {}, "backends": {}, "packs": []}
    try:
        import rag_engine_cpp
        rep["engine"]["cpp"] = True
        rep["engine"]["version"] = rag_engine_cpp.version()
    except Exception:
        pass
    for mod, label in [("numpy", "numpy"), ("sklearn", "embeddings(tfidf)"), ("gguf", "gguf"),
                       ("faiss", "faiss"), ("llama_cpp", "llama-cpp-python"),
                       ("pypdf", "pdf"), ("docx", "docx"), ("openpyxl", "xlsx"),
                       ("PIL", "images"), ("torch", "torch(capture/train)")]:
        try:
            __import__(mod)
            rep["deps"][label] = True
        except Exception:
            rep["deps"][label] = False
    rep["backends"]["ollama"] = ollama_ok()
    if rep["backends"]["ollama"]:
        rep["backends"]["ollama_models"] = ollama_models()[:5]
    from .engram.retriever import find_pack
    for base in (pathlib.Path.cwd(), pathlib.Path.cwd() / "output", pathlib.Path.cwd() / "novium_demo_out"):
        p = find_pack(base)
        if p:
            rep["packs"].append(str(p))
    return rep


# ---------------- build ----------------
def cmd_build(args):
    from .config import PipelineConfig
    from .pipeline import RAGPipeline
    fmts = ["engram"] + ([args.extra] if args.extra else [])
    cfg = PipelineConfig(input_paths=[pathlib.Path(args.docs)], output_dir=pathlib.Path(args.out),
                         output_formats=fmts, embedding_model=args.embedding,
                         pack_format=args.pack_format, incremental=True, log_level="WARNING")
    res = RAGPipeline(cfg).run()
    if not res:
        print("no files found in --docs")
        return 1
    _, _, m = res
    if not m.get("engrams"):
        print(f"WARNING substrate built but 0 memories — docs may be empty or unreadable ({args.docs})")
        return 1
    print(f"OK substrate built: {m['chunks']} chunks -> {m['engrams']} engrams ({args.pack_format}) -> {args.out}")
    return 0


def _ensure_substrate(docs: str, out: str, pack_format: str = "binary", embedding: str = "tfidf") -> pathlib.Path:
    """Build the substrate if missing/stale; return the pack path."""
    from .engram.retriever import find_pack
    outp = pathlib.Path(out)
    docs_dir = pathlib.Path(docs)
    pack = find_pack(outp)
    newest_doc = max((p.stat().st_mtime for p in docs_dir.rglob("*") if p.is_file()), default=0)
    stale = pack is None or (docs_dir.exists() and newest_doc > pack.stat().st_mtime)
    if stale:
        cmd_build(argparse.Namespace(docs=str(docs_dir), out=str(outp), extra=None,
                                     embedding=embedding, pack_format=pack_format))
        pack = find_pack(outp)
    return pack


# ---------------- ask ----------------
def cmd_ask(args):
    from .engram.retriever import EngramRetriever
    from .engram.context import build_context
    docs = args.docs or "novium_demo_docs"
    pack = _ensure_substrate(docs, args.out, embedding=args.embedding)
    r = EngramRetriever(pack, always_check=args.always_check)
    hits = r.recall(args.question, k=args.k)  # touch -> RL reward
    ctx, stats = build_context(hits, budget_tokens=args.budget)
    r.save()
    srcs = sorted({(h["engram"].get("sources") or [{}])[0].get("title", "?") for h in hits})
    model = args.model
    if model is None:  # plug-and-play: probe Ollama for any usable model
        model = pick_auto_model(args.ollama_url)
        if model:
            print(f"[auto] using Ollama model: {model.split(':', 1)[1]}")
    if not stats.get("used"):
        print("no relevant memory found for that question — try different words or add docs.")
        return 1
    if not args.model:
        print(ctx)
        print(f"\n# context only ({stats['tokens']} tokens) — pass --model to get a generated answer")
        return 0
    gen = make_generate_fn(args.model, args.ollama_url)
    prompt = (f"Answer the question using ONLY the notes. Cite the note's source file. "
              f"If the notes don't contain the answer, say: not in my notes.\n\n"
              f"{ctx}\n\n### Question:\n{args.question}\n\n### Answer:\n")
    t0 = time.perf_counter()
    answer = gen(prompt)
    dt = (time.perf_counter() - t0) * 1000
    print(answer)
    print(f"\n# sources: {', '.join(srcs) if srcs else '?'} | context: {stats['tokens']} tok | gen: {dt:.0f} ms")
    return 0


# ---------------- demo ----------------
DEMO_DOCS = {
    "deployment.md": ("# Deployment\n\nNovium deployments run on SSD-first storage. The substrate is\n"
                      "compiled once and recalled at query time with 46-token context bills.\n"
                      "A 12 GB GPU runs a 14B model with the full substrate hot tier.\n"),
    "engram.md": ("# Engrams\n\nAn engram is a typed memory trace: semantic facts, episodic events,\n"
                  "procedural how-tos. Recall activation = relevance x importance x recency.\n"
                  "Rewarded memories strengthen; unused ones decay with a 30-day half-life.\n"),
    "gguf.md": ("# GGUF runtime\n\nCortex control vectors load natively with --control-vector in\n"
                "llama.cpp. The kNN decode leg blends datastore token mass into logits:\n"
                "p = (1-lambda) p_model + lambda p_knn, entropy-gated to rare SSD reads.\n"),
}


def cmd_demo(args):
    docs = pathlib.Path(args.docs or "novium_demo_docs")
    if args.docs is None and not docs.exists():
        docs.mkdir(parents=True, exist_ok=True)
        for name, text in DEMO_DOCS.items():
            (docs / name).write_text(text, encoding="utf-8")
        print(f"[demo] wrote sample docs -> {docs}")
    out = args.out or "novium_demo_out"
    print("[demo] compiling substrate...")
    _ensure_substrate(str(docs), out)
    # three questions, no model needed — context mode is the free flex
    questions = ["how does recall activation work?",
                 "what loads natively in llama.cpp?",
                 "what GPU size runs the full substrate?"]
    model = args.model
    if model is None and ollama_ok():
        print("[demo] Ollama detected — pass --model <name> for generated answers; showing context mode")
    for q in questions:
        print(f"\n=== Q: {q}")
        ns = argparse.Namespace(docs=str(docs), out=out, question=q, model=model,
                                k=3, budget=400, embedding="tfidf", ollama_url=args.ollama_url,
                                always_check=False)
        cmd_ask(ns)
    print("\n=== resource bench (tiny mode) ===")
    cmd_bench(argparse.Namespace(docs=str(docs), out=out, resource_mode="tiny", k=3,
                                 strategies=None))
    print("\n[demo] done — that is the whole product: compile once, recall cheap, cite sources.")


# ---------------- bench ----------------
def cmd_bench(args):
    from .retrieval.strategies import bench
    docs = pathlib.Path(args.docs or "novium_demo_docs")
    out = pathlib.Path(args.out or "novium_demo_out")
    _ensure_substrate(str(docs), str(out))
    rows = bench(out, strategies=args.strategies, resource_mode=args.resource_mode, k=args.k)
    print(f"{'strategy':<14} {'kind':<8} {'ram':<5} {'lat ms':>8} {'RAM MB':>8} {'ctx tok':>8}")
    for r in rows:
        print(f"{r['strategy']:<14} {r['kind']:<8} {r['ram_class']:<5} "
              f"{r['latency_ms_avg']:>8.2f} {r['peak_ram_mb']:>8.3f} {r['context_tokens_avg']:>8.1f}")
    return 0


def cmd_status(args):
    rep = _status_report()
    eng = rep["engine"]
    print("engine :", f"C++ {eng.get('version')}" if eng.get("cpp") else "python fallback (cpp/ optional)")
    missing = [k for k, v in rep["deps"].items() if not v]
    have = [k for k, v in rep["deps"].items() if v]
    print("deps   :", ", ".join(have) if have else "(none)")
    if missing:
        print("missing:", ", ".join(missing), '- extras: pip install "novium-substrate[all]"')
    print("ollama :", "running" if rep["backends"].get("ollama") else "not running (optional)")
    if rep["backends"].get("ollama_models"):
        print("         models:", ", ".join(rep["backends"]["ollama_models"]))
    if rep["packs"]:
        print("packs  :", "; ".join(rep["packs"]))
    else:
        print("packs  : none here yet — novium-ks demo or novium-ks build --docs <folder>")
    auto = pick_auto_model()
    print("auto   :", f"would use {auto}" if auto else "no auto model (ollama off) — context mode still works")
    return 0


# ---------------- recall / eval ----------------
def cmd_recall(args):
    from .engram.context import build_context
    from .engram.retriever import EngramRetriever
    from .engram.retriever import find_pack
    from .engram.binary_pack import BinaryPack
    pack_path = pathlib.Path(args.docs)
    if not pack_path.exists():
        print(f"pack not found: {pack_path}")
        return 1
    pack = find_pack(pack_path) if pack_path.is_dir() else pack_path
    r = EngramRetriever(pack, always_check=args.always_check)
    if pack_path.suffix == ".bpack":
        bp = BinaryPack(pack_path)
        hits = []
        for e in bp.iter_engrams():
            hits.append({"engram": e, "activation": e.get("importance", 0.5)})
        # simple activation sort
        hits.sort(key=lambda h: -h["engram"].get("importance", 0))
        hits = hits[:args.k]
        ctx, stats = build_context(hits, budget_tokens=args.budget)
        print(ctx)
        print(f"\n# used={len(hits)} tokens={stats.get('tokens', 0)}")
    else:
        r = EngramRetriever(pack)
        hits = r.recall(args.query, k=args.k)  # touch -> RL reward
        ctx, stats = build_context(hits, budget_tokens=args.budget)
        r.save()
        print(ctx)
        print(f"\n# used={stats.get('used', 0)} tokens={stats.get('tokens', 0)}")
    return 0


def cmd_eval(args):
    from .evaluation.knowledge_eval import run_eval, compare_models, write_report
    from .engram.retriever import find_pack
    from .evaluation.knowledge_eval import build_eval_questions
    gen = make_generate_fn(args.model, args.ollama_url)
    rep = run_eval(args.out, generate_fn=gen, strategy=args.strategy, n=args.n, k=args.k)
    rep_out = dict(rep)
    if args.big:
        big_gen = make_generate_fn(args.big, args.ollama_url)
        qs = build_eval_questions(find_pack(args.out), n=args.n)
        from .evaluation.knowledge_eval import _grade_lexical, _pass_at_threshold
        acc_big = round(sum(1 for q in qs if _pass_at_threshold(
            _grade_lexical(q["reference"], big_gen(
                f"### Question:\n{q['question']}\n\n### Answer:\n")))) / max(len(qs), 1), 3)
        rep_out["equivalence"] = compare_models(rep, acc_big)
    print(json.dumps({k: v for k, v in rep_out.items() if k != "rows"}, indent=2, default=str))
    write_report(rep_out, args.report)
    return 0


def cmd_compare(args):
    """Official comparison battery: generalization, reasoning, efficiency."""
    from .evaluation.comparison_tests import (ComparisonSuite, write_report,
                                              build_generalization_questions,
                                              build_reasoning_questions,
                                              grade_lexical)
    from .engram.retriever import find_pack, EngramRetriever
    import pathlib

    gen = make_generate_fn(args.model, args.ollama_url)
    out = pathlib.Path(args.out)
    pack = find_pack(out)
    if pack is None:
        print(f"no engram pack found in {out} — build one first with `novium-ks build-pack`")
        return 1
    r = EngramRetriever(pack)

    # --- base QA from the pack (generalization source) ---
    from .training.qa import engram_to_qa
    base_qas = []
    for e in r.engrams:
        for row in engram_to_qa(e, max_per_engram=2):
            if row["meta"]["kind"] == "fact":
                base_qas.append({"question": row["question"], "reference": row["answer"]})
                if len(base_qas) >= args.n:
                    break
        if len(base_qas) >= args.n:
            break

    # --- pack contexts keyed by question (retrieval) ---
    from .retrieval.strategies import RagRegistry
    registry = RagRegistry(out, resource_mode="tiny")
    pack_ctx = {}
    for qa in base_qas:
        try:
            hits = registry.get(args.strategy).retrieve(qa["question"], k=args.k)
        except Exception:
            hits = []
        parts = [f"- {h.get('text', '')[:400]}" for h in hits]
        pack_ctx[qa["question"]] = ("Notes:\n" + "\n".join(parts)) if parts else ""

    # --- reasoning pairs (multi-hop) ---
    reasoning = [
        {"fact_a": "RAG is retrieval augmented generation.",
         "fact_b": "The Novium physics engine simulates qubits.",
         "composed_question": "Does the Novium physics engine use retrieval-augmented generation to simulate qubits?",
         "reference": "Novium physics engine simulates qubits and RAG is retrieval augmented generation."},
    ]

    suite = ComparisonSuite(gen)
    report = suite.run(
        base_qas=base_qas,
        fact_pairs=reasoning,
        pack_contexts=pack_ctx,
        queries_for_efficiency=[qa["question"] for qa in base_qas[:8]],
        bpack_path=pack if pack.suffix == ".bpack" else out / "engram_pack.bpack",
        jsonl_path=out / "engram_pack.jsonl",
        retriever_bare=lambda q, k: [],
        retriever_substrate=lambda q, k: r.recall(q, k=k) if hasattr(r, "recall") else [],
        k=args.k,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2, default=str))
    path = write_report(report, args.report)
    print(f"\nreport -> {path}")
    return 0


def cmd_test(args):
    """Official Engram test suite — Priority 1 correctness battery."""
    from .evaluation.engram_test_suite import EngramTestSuite, write_report
    from .packcompiler import compile_pack
    import pathlib

    gen = make_generate_fn(args.model, args.ollama_url)
    big_gen = None
    if args.big:
        big_gen = make_generate_fn(args.big, args.ollama_url)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    suite = EngramTestSuite(gen, compile_pack)
    report = suite.run_all(small_gen=gen, big_gen=big_gen, out_root=out)

    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2, default=str))
    print("\n--- per-test results ---")
    for name, res in report["results"].items():
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"  [{status}] {name}")
    path = write_report(report, args.report)
    print(f"\nreport -> {path}")
    return 0 if report["all_passed"] else 1


def cmd_build_agent(args):
    from .agent_bridge.compile_agent import compile_agent_memory
    stats = compile_agent_memory(args.agent_root, args.out, pack_format=args.pack_format)
    print(f"OK agent memory: {stats['engrams']} engrams -> {stats['pack']}")
    return 0


def cmd_recall_agent(args):
    from .agent_bridge.recall import recall
    out = recall(args.agent_root, args.query, k=args.k, out_dir=args.out)
    print(out["context"])
    st = out["stats"]
    print(f"\n# used={st.get('used')} tokens={st.get('tokens')}")
    return 0


def cmd_build_pack(args):
    from .packcompiler import compile_pack
    stats = compile_pack(args.name, args.out, args.budget_gb,
                         paths=args.docs, urls=args.urls,
                         pack_format=args.pack_format, pack_embed_mode=args.pack_embed_mode)
    st = stats.get("pack_stats", stats)
    print(f"OK pack '{st['name']}': {st['engrams']} engrams -> {st['pack']} "
          f"({st['budget_used']/1_000_000_000:.2f} GB / {st['budget_gb']} GB)")
    return 0


def cmd_pack_status(args):
    from .packcompiler import PackCompiler
    pc = PackCompiler(args.name, pathlib.Path(args.out), args.budget_gb)
    m = json.loads(pc.manifest_path.read_text(encoding="utf-8"))
    print(json.dumps(m, indent=2))
    return 0


def cmd_cycle_agent(args):
    from .agent_bridge.compile_agent import run_cycle
    rep = run_cycle(args.agent_root, args.out)
    print(f"OK cycle: decayed={rep.get('decayed')} reinforced={rep.get('reinforced')} "
          f"engrams={rep.get('engrams')}")
    return 0


def cmd_outcomes_agent(args):
    from .agent_bridge.outcomes import compute_outcomes, fmt_report
    report = compute_outcomes(args.agent_root, since_days=args.since)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(fmt_report(report))
    return 0


def cmd_route_agent(args):
    from .agent_bridge.route import route_agent_llm
    res = route_agent_llm(args.agent_root, args.query, llm=args.llm,
                          threshold=args.threshold)
    if res is None:
        print("error: no skills found under <agent_root>/.skill/skills/",
              file=sys.stderr)
        return 2
    skill, conf = res
    print(f"{skill}\t{conf:.2f}")
    return 0


# ---------------- parser ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="novium-ks",
                                 description="Novium Knowledge Substrate — RAG (all kinds) + engram memory for local GGUF models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="60-second self-contained demo")
    p.add_argument("--docs", default=None); p.add_argument("--out", default=None)
    p.add_argument("--model", default=None); p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("status", help="plug-and-play state: engine, deps, backends, packs")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("build", help="compile a folder into the substrate")
    p.add_argument("docs", nargs="?", default=None, help="folder with your documents")
    p.add_argument("-o", "--out", default="output")
    p.add_argument("--extra", default=None, help="extra format besides engram (jsonl/csv/...)")
    p.add_argument("--embedding", default="tfidf")
    p.add_argument("--pack-format", choices=["jsonl", "binary"], default="binary")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("ask", help="grounded answer from your docs (model auto-detected)")
    p.add_argument("question"); p.add_argument("docs", nargs="?", default=None)
    p.add_argument("-o", "--out", default="novium_demo_out")
    p.add_argument("--model", default=None, help="ollama:<name>, <name>, path/to.gguf — auto-detects Ollama if omitted")
    p.add_argument("--k", type=int, default=3); p.add_argument("--budget", type=int, default=400)
    p.add_argument("--embedding", default="tfidf"); p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--always-check", action="store_true", help="always probe n-gram index for keyword matches (always-check mode)")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("recall", help="raw memory context for a query")
    p.add_argument("query"); p.add_argument("docs", nargs="?", default=None)
    p.add_argument("-o", "--out", default="novium_demo_out"); p.add_argument("--k", type=int, default=5)
    p.add_argument("--budget", type=int, default=400)
    p.add_argument("--always-check", action="store_true", help="always probe n-gram index for keyword matches (always-check mode)")
    p.set_defaults(fn=cmd_recall)

    p = sub.add_parser("bench", help="latency / RAM / context-bill per strategy")
    p.add_argument("--docs", default=None); p.add_argument("-o", "--out", default="novium_demo_out")
    p.add_argument("--resource-mode", choices=["tiny", "low", "balanced", "full"], default="tiny")
    p.add_argument("--k", type=int, default=3); p.add_argument("--strategies", nargs="*", default=None)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("eval", help="knowledge-equivalence eval (needs a GGUF + llama-cpp-python or Ollama)")
    p.add_argument("--model", required=True); p.add_argument("--big", default=None)
    p.add_argument("-o", "--out", default="output"); p.add_argument("--strategy", default="compression")
    p.add_argument("--n", type=int, default=30); p.add_argument("--k", type=int, default=3)
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--report", default="output/knowledge_eval_report.json")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("compare", help="official comparison battery: generalization, reasoning, efficiency")
    p.add_argument("--model", required=True, help="GGUF path or ollama:<name>")
    p.add_argument("-o", "--out", default="output", help="dir containing the engram pack")
    p.add_argument("--strategy", default="compression", help="retrieval strategy")
    p.add_argument("--n", type=int, default=30, help="base QA questions from pack")
    p.add_argument("--k", type=int, default=3, help="retrieval hits per question")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--report", default="output/comparison_report.json")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("test", help="official Engram test suite (Priority 1 correctness battery)")
    p.add_argument("--model", required=True, help="GGUF path or ollama:<name> for the small model")
    p.add_argument("--big", default=None, help="GGUF path or ollama:<name> for the big comparison model (optional)")
    p.add_argument("-o", "--out", default="output/engram_tests", help="output directory for test reports")
    p.add_argument("--n", type=int, default=30, help="max QA questions derived from pack")
    p.add_argument("--k", type=int, default=3, help="retrieval hits per question")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--report", default="output/engram_tests/test_report.json")
    p.set_defaults(fn=cmd_test)

    p = sub.add_parser("build-agent", help="compile an operator-skill project's memory into its substrate")
    p.add_argument("agent_root"); p.add_argument("-o", "--out", default=None)
    p.add_argument("--pack-format", choices=["jsonl", "binary"], default="binary")
    p.set_defaults(fn=cmd_build_agent)

    p = sub.add_parser("recall-agent", help="operator-skill semantic memory recall")
    p.add_argument("agent_root"); p.add_argument("query"); p.add_argument("--k", type=int, default=5)
    p.add_argument("-o", "--out", default=None)
    p.set_defaults(fn=cmd_recall_agent)

    p = sub.add_parser("cycle-agent", help="RL decay/reinforce/prune cycle for an agent's memory")
    p.add_argument("agent_root"); p.add_argument("-o", "--out", default=None)
    p.set_defaults(fn=cmd_cycle_agent)

    p = sub.add_parser("outcomes-agent", help="outcomes dashboard over agent route-outcome rewards")
    p.add_argument("agent_root")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("--since", type=int, default=None, metavar="DAYS",
                   help="only count rewards from the last N days")
    p.set_defaults(fn=cmd_outcomes_agent)

    p = sub.add_parser("route-agent", help="route a request to a Novium Agent Skill (SKILL<TAB>CONFIDENCE)")
    p.add_argument("agent_root")
    p.add_argument("query")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="auto-route threshold (default 0.35, matches router.md)")
    p.add_argument("--llm", default="none",
                   help="none|local|openrouter:<model> — gray-zone LLM router (E2, needs E1)")
    p.set_defaults(fn=cmd_route_agent)

    p = sub.add_parser("build-pack", aliases=["pack"], help="compile files/URLs into an engram pack (budgeted, resumable)")
    p.add_argument("name"); p.add_argument("-o", "--out", default="packs")
    p.add_argument("--docs", nargs="*", default=[], help="files/folders to ingest")
    p.add_argument("--urls", nargs="*", default=[], help="URLs to fetch and ingest")
    p.add_argument("--budget-gb", type=float, default=1.0, help="byte budget in GB")
    p.add_argument("--pack-format", choices=["jsonl", "binary"], default="binary")
    p.add_argument("--pack-embed-mode", choices=["fp16", "int8", "none"], default="fp16")
    p.set_defaults(fn=cmd_build_pack)

    p = sub.add_parser("pack-status", help="show pack manifest state")
    p.add_argument("name"); p.add_argument("-o", "--out", default="packs")
    p.add_argument("--budget-gb", type=float, default=1.0)
    p.set_defaults(fn=cmd_pack_status)

    args = ap.parse_args(argv)
    if getattr(args, "docs", None) is None and args.cmd in ("build",):
        ap.error("build requires a docs folder")
    if args.cmd == "build" and args.docs is None:
        args.docs = "novium_demo_docs"
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
