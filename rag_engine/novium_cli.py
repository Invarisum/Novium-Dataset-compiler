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
    if model.lower().endswith(".gguf") and pathlib.Path(model).exists():
        from .evaluation.knowledge_eval import LlamaCppBackend
        return LlamaCppBackend(model).generate
    return _ollama_fn(model, ollama_url)


def _ollama_fn(name: str, ollama_url: str):
    import requests

    def generate(prompt: str, max_tokens: int = 200) -> str:
        r = requests.post(f"{ollama_url}/api/generate",
                          json={"model": name, "prompt": prompt, "stream": False,
                                "options": {"temperature": 0.1, "num_predict": max_tokens}},
                          timeout=300)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    return generate


def ollama_ok(url: str = "http://127.0.0.1:11434") -> bool:
    try:
        import requests
        return requests.get(f"{url}/api/tags", timeout=2).status_code == 200
    except Exception:
        return False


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
    print(f"✓ substrate built: {m['chunks']} chunks -> {m['engrams']} engrams ({args.pack_format}) -> {args.out}")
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
    pack = _ensure_substrate(args.docs, args.out, embedding=args.embedding)
    r = EngramRetriever(pack)
    hits = r.recall(args.question, k=args.k)  # touch -> RL reward
    ctx, stats = build_context(hits, budget_tokens=args.budget)
    r.save()
    srcs = sorted({(h["engram"].get("sources") or [{}])[0].get("title", "?") for h in hits})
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
    questions = ["how does recall activation work?",
                 "what loads natively in llama.cpp?",
                 "what GPU size runs the full substrate?"]
    model = args.model
    if model is None and ollama_ok():
        print("[demo] Ollama detected — pass --model <name> for generated answers; showing context mode")
    for q in questions:
        print(f"\n=== Q: {q}")
        ns = argparse.Namespace(docs=str(docs), out=out, question=q, model=model,
                                k=3, budget=400, embedding="tfidf", ollama_url=args.ollama_url)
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


# ---------------- recall / eval ----------------
def cmd_recall(args):
    from .engram.context import context_for_query
    pack = _ensure_substrate(args.docs, args.out)
    ctx, stats = context_for_query(pack, args.query, k=args.k)
    print(ctx)
    print(f"\n# used={stats['used']} tokens={stats['tokens']}")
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


# ---------------- parser ----------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="novium",
                                 description="Novium Knowledge Substrate — RAG (all kinds) + engram memory for local GGUF models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="60-second self-contained demo")
    p.add_argument("--docs", default=None); p.add_argument("--out", default=None)
    p.add_argument("--model", default=None); p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("build", help="compile a folder into the substrate")
    p.add_argument("--docs", required=True); p.add_argument("-o", "--out", default="output")
    p.add_argument("--extra", default=None, help="extra format besides engram (jsonl/csv/...)")
    p.add_argument("--embedding", default="tfidf")
    p.add_argument("--pack-format", choices=["jsonl", "binary"], default="binary")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("ask", help="grounded answer from your docs (model optional)")
    p.add_argument("question"); p.add_argument("--docs", default=None)
    p.add_argument("-o", "--out", default="novium_demo_out")
    p.add_argument("--model", default=None, help="ollama:<name>, <name>, or path/to.gguf")
    p.add_argument("--k", type=int, default=3); p.add_argument("--budget", type=int, default=400)
    p.add_argument("--embedding", default="tfidf"); p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("recall", help="raw memory context for a query")
    p.add_argument("query"); p.add_argument("--docs", required=True)
    p.add_argument("-o", "--out", default="novium_demo_out"); p.add_argument("--k", type=int, default=5)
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

    args = ap.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
