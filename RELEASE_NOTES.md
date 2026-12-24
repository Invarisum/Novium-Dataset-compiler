# Release Notes — Novium Knowledge Substrate v1.1.0

<!-- release notes are real, the beta tag is real too. we are honest-ish -->

> *(yes it is actually shipped, no vaporware lah)*

**Ship date: 2026-12-23, 20:00** · ships together with Novium Agent Skill v1.1.0
**Base:** v1.0.0 (Universal RAG Dataset Engine v3 — C++ accelerated, 10 loaders, 8 export formats)

## Headline

The compiler is now a **knowledge substrate**: it still builds RAG datasets (better than ever — 14 retrieval strategies), and additionally compiles **engram memory packs** that attach to any GGUF model at runtime — SSD-first, minimal RAM/VRAM, no post-training of the base model.

## Added

### Engram memory (`rag_engine/engram/`)
- Typed memory traces (semantic / episodic / procedural) with importance, strength, keywords, entities, associations, provenance — compiled from any corpus the loaders already ingest
- **RL scheduler**: decay (half-life), delta-rule reinforcement from recall rewards, archive-prune + restore, cycle reports — memory sharpens where used, fades where ignored
- **Binary `.bpack` pack format**: 56 B fixed-stride records + mmap sections; measured **1,220 B/engram fp16 (2.1× smaller than JSONL)**, int8 at 838 B; streaming writer → **~950k engrams per GB**

### All kinds of RAG (`rag_engine/retrieval/strategies.py`)
- 14-strategy registry: bm25, naive_vector, hybrid, rag_fusion, hyde, decompose, parent_child, compression, graph_rag, **hipporag** (Personalized PageRank), ensemble, **engram**, **engram_rag**, adaptive (signal router)
- Resource modes `tiny|low|balanced|full`; per-strategy bench — evidence: **engram recall = 0.23 ms, 0.002 MB, 46 context tokens** (tiny)

### GGUF substrate (P-GGUF)
- `.nengram` shards (GGUF container: fingerprint + engram index + control vectors + kNN refs)
- **Cortex control vectors** — llama.cpp-native `--control-vector` GGUF export, no training
- **kNN-LM decode leg** with entropy gating (`KnnDecoder` — dataset-as-weights at inference)
- Skill packs (Gekhman-filtered LoRA/DoRA + DARE/TIES composition), distilled soft prompts, gated AlphaEdit-style fact edits with rollback

### Agent bridge (`rag_engine/agent_bridge/`)
- Compiles the **Novium Operator Skill's** memory layer (`.novium/memory/`, `.skill/`) into the substrate; recall with staleness auto-refresh; route outcomes feed the RL scheduler; cross-project federated recall

### Evaluation
- **Knowledge-equivalence harness** (`rag_engine/evaluation/`) — bare vs +substrate vs bare-big-model, lexical F1 grading; capacity grounding: 2 bits/param law → 1 GB substrate ≈ 3–7B-class knowledge storage (see `SMALL_WEIGHTS_RESEARCH.md` §12)

### Launch layer (`pip install`, `novium-ks` CLI)
- **Installable package** (`pyproject.toml`, console script `novium-ks`) — core deps: numpy + requests + tqdm only; extras for ingest/embed/gguf/ann/runtime
- **`novium-ks ask`** — grounded answer + sources from any folder; models via **Ollama HTTP** (zero extra deps) or GGUF paths (llama-cpp-python, lazy); context-only mode works with no model at all
- **`novium-ks demo`** — self-contained 60-second wow: sample docs → compile → 3 answered questions → bench table
- **`novium-ks build | recall | bench | eval`** — the full surface, one command each

## Changed
- Embeddings: local `bge` / `minilm` aliases with query-prefix handling; faiss ANN export (`--format faiss`)
- CLI: `--formats engram faiss`, `--embedding bge|minilm`, `--pack-format binary`, `--pack-embed-mode`, `--no-consolidate`; `search.py` = strategy picker
- C++ accelerated paths unchanged and verified (2.0.0-cpp16.1-parallel)

## Fixed
- `web_drop.py` was broken on Python 3.13 (`cgi` removed) — replaced with a streaming multipart parser; cp1252-safe console output
- CSV exporter deprecation; silent-truncation traps documented

## Quality
- **98 tests passed, 1 skipped** (env-gated) across 13 suites — incl. live cross-repo integration against the Agent Skill repo (the 1 skipped is shy, don't bully it)
- Verified end-to-end on real corpora: ingest → engram → recall → cortex GGUFs → shard → kNN blend → skill pack → distill → gated edit → RL cycle

## Known limits (honest)
- Reasoning/math/generation quality are the base model's — the substrate adds knowledge, not intelligence (your model still dumb, now it just remembers things lah)
- Real-GPU validation of cortex capture pending (`TransformersBackend` is code-complete, mock-verified); runtime decode shim needs `llama-cpp-python` installed
- English-centric entity extraction; multilingual leaks are a base-model issue (see research §11–13)
