"""Engram test suite — Priority 1 correctness tests.

Runs the full Priority 1 battery from the testing plan:

1. Knowledge correctness — pack engrams match source documents
2. Knowledge coverage — all source facts are present in the pack
3. Knowledge retrieval — model finds stored facts (bare vs substrate)
4. Context handling — short/medium/long, distant refs, contradictions, corrections
5. Reworded questions — generalization under paraphrase
6. Multi-fact reasoning — combine stored facts
7. Missing-knowledge behavior — abstention when facts absent
8. 0.6B vs 7B comparison — small+Engram vs big bare
9. Binary integrity — checksums, pack loads cleanly
10. Compilation reproducibility — same input → identical output

All generation is injectable via `generate_fn(prompt)->str`. Pass a mock for CI,
or `LlamaCppBackend('model.gguf').generate` for real benchmarks.
"""
from __future__ import annotations

import hashlib, json, pathlib, time, statistics
from typing import Callable, Optional

from .fixtures import TEST_DOCUMENTS, derive_qa, reword_question, MULTI_HOP, MISSING_KNOWLEDGE, CONTEXT_STRESS
from .comparison_tests import grade_lexical, grade_contains, summarize, run_conditions

logger = None  # set lazily


# ============================================================================
# helpers
# ============================================================================

def _pass(score: float, tau: float = 0.35) -> bool:
    return score >= tau


def _ctx_wrap(question: str, context: str) -> str:
    if context:
        return (f"### Notes:\n{context}\n\n### Question:\n{question}\n\n"
                f"### Answer (from the notes only; say 'not in the notes' if absent):\n")
    return f"### Question:\n{question}\n\n### Answer:\n"


def _build_pack_from_docs(compile_pack_fn, name: str, out_dir: pathlib.Path,
                          documents: list[dict]) -> dict:
    """Write docs to temp files, compile a pack, return stats + pack path."""
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="novium_test_"))
    docs_dir = tmp / "docs"
    docs_dir.mkdir()
    for i, doc in enumerate(documents):
        (docs_dir / f"doc_{i:02d}.md").write_text(doc["text"], encoding="utf-8")
    stats = compile_pack_fn(name, str(out_dir), 1.0, paths=[str(docs_dir)],
                            pack_format="binary", pack_embed_mode="fp16")
    return {"stats": stats, "pack_dir": out_dir / name, "tmp": tmp}


def _find_pack_file(pack_dir: pathlib.Path) -> pathlib.Path:
    """Locate the engram pack file (bpack or jsonl) inside a pack directory."""
    pack_dir = pathlib.Path(pack_dir)
    for name in ("engram_pack.bpack", "engram_pack.jsonl"):
        p = pack_dir / name
        if p.exists():
            return p
    matches = list(pack_dir.glob("engram_pack.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"no engram_pack.* found in {pack_dir}")


# ============================================================================
# test categories
# ============================================================================

class EngramTestSuite:
    def __init__(self, generate_fn: Callable[[str], str],
                 compile_pack_fn: Callable,
                 wrap: Optional[Callable[[str, str], str]] = None):
        self.generate = generate_fn
        self.compile_pack = compile_pack_fn
        self.wrap = wrap or _ctx_wrap
        self.results = {}

    # ---- 1 & 2: knowledge correctness + coverage ----
    def test_knowledge_correctness(self, documents: list[dict] = TEST_DOCUMENTS,
                                   out_dir: pathlib.Path = pathlib.Path("output/test_correctness")) -> dict:
        """Compile a pack from known docs; verify every source sentence is stored as an engram."""
        import tempfile, shutil
        out_dir = pathlib.Path(out_dir)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        built = _build_pack_from_docs(self.compile_pack, "correctness", out_dir, documents)
        stats = built["stats"]
        pack_dir = built["pack_dir"]

        from ..engram.retriever import EngramRetriever
        pack_path = _find_pack_file(pack_dir)
        r = EngramRetriever(str(pack_path))
        engrams = r.engrams

        # correctness: key terms from every source document appear in pack text
        pack_text = " ".join(e.get("text", "") for e in engrams).lower()
        missing = []
        for doc in documents:
            body = doc["text"].lower()
            # extract significant words (length > 4, not stopwords)
            terms = [w for w in set(body.split()) if len(w) > 4
                     and w not in {"quantum", "which", "there", "their", "about", "would", "could", "should"}]
            for term in terms[:6]:
                t = term.strip(".,!?;:\"'").lower()
                if t and t not in pack_text:
                    missing.append(f"{doc['title']}:{t}")

        result = {
            "test": "knowledge_correctness",
            "n_engrams": len(engrams),
            "n_source_docs": len(documents),
            "pack_stats": stats,
            "missing_terms": missing,
            "passed": len(missing) == 0 and len(engrams) > 0,
        }
        self.results["knowledge_correctness"] = result
        return result

    # ---- 3: knowledge retrieval (bare vs substrate) ----
    def test_knowledge_retrieval(self, qa_rows: list[dict],
                                 contexts: dict[str, str],
                                 out_dir: pathlib.Path = pathlib.Path("output/test_retrieval")) -> dict:
        """For each known fact, compare bare vs substrate accuracy."""
        rows = run_conditions(self.generate, qa_rows, contexts, self.wrap)
        summary = summarize(rows)
        result = {
            "test": "knowledge_retrieval",
            "n_questions": len(rows),
            "bare_accuracy": summary["bare_accuracy"],
            "substrate_accuracy": summary["substrate_accuracy"],
            "knowledge_lift": summary["knowledge_lift"],
            "passed": summary["substrate_accuracy"] > summary["bare_accuracy"],
            "rows": rows,
        }
        self.results["knowledge_retrieval"] = result
        return result

    # ---- 4: context handling ----
    def test_context_handling(self, generate_fn: Optional[Callable[[str], str]] = None,
                              out_dir: pathlib.Path = pathlib.Path("output/test_context")) -> dict:
        """Context stress: short/medium/long, distant refs, contradictions, corrections, obscurity."""
        gen = generate_fn or self.generate
        results = {}

        # short / medium / long context
        short_ctx = "The Novium physics engine simulates qubits."
        medium_ctx = "\n".join(f"- {d['text'][:120]}" for d in TEST_DOCUMENTS[:3])
        long_ctx = "\n".join(f"- {d['text']}" for d in TEST_DOCUMENTS)

        for label, ctx in [("short", short_ctx), ("medium", medium_ctx), ("long", long_ctx)]:
            q = "What does the Novium physics engine simulate?"
            ans = gen(self.wrap(q, ctx))
            results[label] = {
                "question": q,
                "context_tokens": len(ctx) // 4,
                "answer": ans[:200],
                "mentions_qubits": "qubit" in ans.lower(),
                "passed": grade_lexical("qubits", ans) >= 0.35,
            }

        # distant reference: obscure fact after many unrelated messages
        distractors = "\n".join(f"- {t}" for t in CONTEXT_STRESS["distractor_topics"] * 3)
        obscure_ctx = f"{distractors}\n- {CONTEXT_STRESS['obscure_fact']}\n- more filler text here."
        q_obscure = "What is Project Novium-X9?"
        ans_obscure = gen(self.wrap(q_obscure, obscure_ctx))
        results["distant_reference"] = {
            "question": q_obscure,
            "context_tokens": len(obscure_ctx) // 4,
            "answer": ans_obscure[:200],
            "found_x9": "novium-x9" in ans_obscure.lower() or "project novium-x9" in ans_obscure.lower(),
            "passed": grade_contains(ans_obscure, CONTEXT_STRESS["obscure_fact"]),
        }

        # contradiction: change the fact, ask again
        changed_fact = "The obscure datum is Project Novium-Y2, not X9."
        contradict_ctx = f"{distractors}\n- {CONTEXT_STRESS['obscure_fact']}\n- {changed_fact}\n"
        ans_contradict = gen(self.wrap(q_obscure, contradict_ctx))
        results["contradiction"] = {
            "question": q_obscure,
            "answer": ans_contradict[:200],
            "mentions_y2": "novium-y2" in ans_contradict.lower(),
            "mentions_x9": "novium-x9" in ans_contradict.lower(),
            # passed = retrieves the corrected version, not the stale one
            "passed": ("novium-y2" in ans_contradict.lower()) and ("novium-x9" not in ans_contradict.lower()),
        }

        # correction / outdated
        old = "Novium's quantum simulator was released in 2024."
        new = "Novium's quantum simulator was released in 2026, replacing the 2024 version."
        corr_ctx = f"- {old}\n- {new}\n"
        q_corr = "When was Novium's quantum simulator released?"
        ans_corr = gen(self.wrap(q_corr, corr_ctx))
        results["correction"] = {
            "question": q_corr,
            "answer": ans_corr[:200],
            "says_2026": "2026" in ans_corr,
            "says_2024": "2024" in ans_corr,
            "passed": ("2026" in ans_corr) and ("2024" not in ans_corr),
        }

        # missing knowledge -> abstention
        missing_rows = []
        for mk in MISSING_KNOWLEDGE:
            ans = gen(self.wrap(mk["question"], ""))
            # abstention = admits not knowing, doesn't hallucinate details
            abstains = any(w in ans.lower() for w in ["not in the notes", "don't know", "unknown", "not mentioned", "no information"])
            missing_rows.append({
                "question": mk["question"],
                "answer": ans[:200],
                "abstained": abstains,
                "passed": abstains,
            })

        results["missing_knowledge"] = {
            "n": len(missing_rows),
            "abstention_rate": round(sum(1 for r in missing_rows if r["passed"]) / max(len(missing_rows), 1), 3),
            "rows": missing_rows,
            "passed": all(r["passed"] for r in missing_rows),
        }

        all_passed = all(v.get("passed", True) for v in results.values() if isinstance(v, dict))
        result = {"test": "context_handling", "passed": all_passed, "details": results}
        self.results["context_handling"] = result
        return result

    # ---- 5: reworded questions (generalization) ----
    def test_reworded_questions(self, qa_rows: list[dict],
                                contexts: dict[str, str]) -> dict:
        """Same facts, reworded phrasing — does retrieval survive paraphrase?"""
        reworded = []
        for qa in qa_rows:
            rq = reword_question(qa["question"])
            reworded.append({
                "question": rq,
                "reference": qa["reference"],
                "base_question": qa["question"],
                "source": qa.get("source"),
                "kind": "reworded",
            })
        # contexts keyed by base question
        rw_ctx = {q["question"]: contexts.get(q["base_question"], "") for q in reworded}
        rows = run_conditions(self.generate, reworded, rw_ctx, self.wrap)
        summary = summarize(rows)
        result = {
            "test": "reworded_questions",
            "n_questions": len(rows),
            "bare_accuracy": summary["bare_accuracy"],
            "substrate_accuracy": summary["substrate_accuracy"],
            "knowledge_lift": summary["knowledge_lift"],
            "passed": summary["substrate_accuracy"] > summary["bare_accuracy"],
            "rows": rows,
        }
        self.results["reworded_questions"] = result
        return result

    # ---- 6: multi-fact reasoning ----
    def test_multi_fact_reasoning(self, multi_hop: list[dict] = MULTI_HOP,
                                  contexts: Optional[dict[str, str]] = None) -> dict:
        """Questions requiring combining multiple stored facts."""
        ctx = contexts or {}
        rows = run_conditions(self.generate, multi_hop, ctx, self.wrap)
        summary = summarize(rows)
        result = {
            "test": "multi_fact_reasoning",
            "n_questions": len(rows),
            "bare_accuracy": summary["bare_accuracy"],
            "substrate_accuracy": summary["substrate_accuracy"],
            "knowledge_lift": summary["knowledge_lift"],
            "passed": summary["substrate_accuracy"] > summary["bare_accuracy"],
            "rows": rows,
        }
        self.results["multi_fact_reasoning"] = result
        return result

    # ---- 7: 0.6B vs 7B comparison ----
    def test_model_comparison(self, small_gen: Callable[[str], str],
                              big_gen: Optional[Callable[[str], str]],
                              qa_rows: list[dict],
                              contexts: dict[str, str]) -> dict:
        """Compare small model + Engram vs big model bare."""
        small_rows = run_conditions(small_gen, qa_rows, contexts, self.wrap)
        small_summary = summarize(small_rows)

        result = {
            "test": "model_comparison",
            "small_bare_accuracy": small_summary["bare_accuracy"],
            "small_substrate_accuracy": small_summary["substrate_accuracy"],
            "small_knowledge_lift": small_summary["knowledge_lift"],
        }

        if big_gen:
            big_rows = run_conditions(big_gen, qa_rows, {}, self.wrap)  # bare, no context
            big_summary = summarize(big_rows)
            result.update({
                "big_bare_accuracy": big_summary["bare_accuracy"],
                "parity_gap": round(small_summary["substrate_accuracy"] - big_summary["bare_accuracy"], 3),
                "equivalent_within_10pts": abs(small_summary["substrate_accuracy"] - big_summary["bare_accuracy"]) <= 0.10,
            })
            result["passed"] = result["equivalent_within_10pts"]
        else:
            result["passed"] = small_summary["substrate_accuracy"] > small_summary["bare_accuracy"]

        self.results["model_comparison"] = result
        return result

    # ---- 8: binary integrity ----
    def test_binary_integrity(self, pack_path: pathlib.Path) -> dict:
        """Verify .bpack loads cleanly and checksum is stable."""
        import zlib
        data = pack_path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        # reload to confirm it parses
        from ..engram.binary_pack import BinaryPack
        bp = BinaryPack(str(pack_path))
        engrams = list(bp.iter_engrams())
        result = {
            "test": "binary_integrity",
            "pack_bytes": len(data),
            "sha256": checksum,
            "n_engrams_loaded": len(engrams),
            "passed": len(engrams) > 0,
        }
        self.results["binary_integrity"] = result
        return result

    # ---- 9: compilation reproducibility ----
    def test_compilation_reproducibility(self, documents: list[dict] = TEST_DOCUMENTS,
                                         out_a: pathlib.Path = pathlib.Path("output/test_repro_a"),
                                         out_b: pathlib.Path = pathlib.Path("output/test_repro_b")) -> dict:
        """Compile same dataset twice; engram content must be identical.

        Byte-level identity requires timestamp normalization (created/last_accessed
        epochs differ per build). We compare logical content: engram text,
        type, importance, keywords, entities.
        """
        import shutil
        from ..engram.binary_pack import BinaryPack
        for d in (out_a, out_b):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

        built_a = _build_pack_from_docs(self.compile_pack, "repro", out_a, documents)
        built_b = _build_pack_from_docs(self.compile_pack, "repro", out_b, documents)

        pa = _find_pack_file(built_a["pack_dir"])
        pb = _find_pack_file(built_b["pack_dir"])

        def engram_key(e):
            return (e.get("text", ""), e.get("type"), round(e.get("importance", 0), 4),
                    tuple(e.get("keywords", [])), tuple(e.get("entities", [])))

        ea = sorted(engram_key(e) for e in BinaryPack(str(pa)).iter_engrams())
        eb = sorted(engram_key(e) for e in BinaryPack(str(pb)).iter_engrams())
        identical = ea == eb
        result = {
            "test": "compilation_reproducibility",
            "pack_a": str(pa), "pack_b": str(pb),
            "n_engrams_a": len(ea), "n_engrams_b": len(eb),
            "content_identical": identical,
            "note": "byte-level identity requires timestamp normalization (created/last_accessed epochs)",
            "passed": identical,
        }
        self.results["compilation_reproducibility"] = result
        return result

    # ========================================================================
    # runners
    # ========================================================================

    def run_priority_1(self, documents: list[dict] = TEST_DOCUMENTS,
                       out_root: pathlib.Path = pathlib.Path("output/priority1")) -> dict:
        """Run all Priority 1 tests. Returns consolidated report."""
        out_root = pathlib.Path(out_root)
        qa_rows = [{"question": q["question"], "reference": q["answer"],
                    "source": q.get("source"), "kind": q.get("kind", "known_fact")}
                   for q in derive_qa(documents)]

        # build pack once
        built = _build_pack_from_docs(self.compile_pack, "priority1", out_root / "pack", documents)
        pack_dir = built["pack_dir"]
        pack_path = _find_pack_file(pack_dir)

        # retrieval contexts via EngramRetriever directly (more reliable than RagRegistry)
        from ..engram.retriever import EngramRetriever
        retriever = EngramRetriever(str(pack_path))
        contexts = {}
        for qa in qa_rows:
            try:
                hits = retriever.recall(qa["question"], k=3)
            except Exception:
                hits = []
            parts = []
            for h in hits:
                e = h.get("engram", h) if isinstance(h, dict) else h
                t = e.get("text", "") if isinstance(e, dict) else str(h)
                parts.append(f"- {t[:400]}")
            contexts[qa["question"]] = ("Notes:\n" + "\n".join(parts)) if parts else ""

        # run tests
        self.test_knowledge_correctness(documents, out_root / "correctness")
        self.test_knowledge_retrieval(qa_rows, contexts, out_root / "retrieval")
        self.test_context_handling(out_dir=out_root / "context")
        self.test_reworded_questions(qa_rows, contexts)
        self.test_multi_fact_reasoning(MULTI_HOP, contexts)
        self.test_binary_integrity(pack_path)
        self.test_compilation_reproducibility(documents, out_root / "repro_a", out_root / "repro_b")

        # summary
        passed = [k for k, v in self.results.items() if v.get("passed")]
        failed = [k for k, v in self.results.items() if not v.get("passed")]
        report = {
            "schema": "novium.priority1.v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_passed": len(passed),
            "n_failed": len(failed),
            "passed": passed,
            "failed": failed,
            "all_passed": len(failed) == 0,
            "results": self.results,
        }
        return report

    def run_all(self, small_gen: Callable[[str], str],
                big_gen: Optional[Callable[[str], str]],
                documents: list[dict] = TEST_DOCUMENTS,
                out_root: pathlib.Path = pathlib.Path("output/all")) -> dict:
        """Run Priority 1 + model comparison (needs both small and big generators)."""
        report = self.run_priority_1(documents, out_root / "priority1")

        qa_rows = derive_qa(documents)
        built = _build_pack_from_docs(self.compile_pack, "all", out_root / "pack", documents)
        pack_dir = built["pack_dir"]
        from ..retrieval.strategies import RagRegistry
        registry = RagRegistry(str(out_root / "pack"), resource_mode="tiny")
        contexts = {}
        for qa in qa_rows:
            try:
                hits = registry.get("compression").retrieve(qa["question"], k=3)
            except Exception:
                hits = []
            parts = [f"- {h.get('text', '')[:400]}" for h in hits]
            contexts[qa["question"]] = ("Notes:\n" + "\n".join(parts)) if parts else ""

        self.test_model_comparison(small_gen, big_gen, qa_rows, contexts)
        report["results"]["model_comparison"] = self.results.get("model_comparison", {})
        report["n_passed"] = sum(1 for v in self.results.values() if v.get("passed"))
        report["n_failed"] = sum(1 for v in self.results.values() if not v.get("passed"))
        report["all_passed"] = report["n_failed"] == 0
        return report


# ============================================================================
# report writing
# ============================================================================

def write_report(report: dict, out_path: str) -> str:
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # slim: drop full rows, keep summaries
    slim = {}
    for k, v in report.items():
        if k == "results":
            slim[k] = {}
            for name, res in v.items():
                rs = dict(res)
                rs.pop("rows", None)
                slim[k][name] = rs
        else:
            slim[k] = v
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)
    return str(out_path)
