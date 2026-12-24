# Novium Dataset Compiler — Technical Reference

Deep-dive on the knowledge substrate: control vectors, `.nengram` shards, kNN decode gating, RL scheduler, capacity math, and the agent-bridge contract. This is the "nerd everything out" companion to [`README.md`](./README.md). *(bring snacks, this one is long)*

<!-- if you understand everything here, you are legally a nerd now -->

---

## 1. Architecture overview

```
+---------------------+      plug (cable)      +---------------------+
|   Neural net (docs) | <====================> |   External SSD      |
|  (ingest + chunk)   |   engram pulses flow   |  (.nengram shards)  |
+---------------------+                        +---------------------+
        |                                               ^
        v                                               |
+---------------------+      recall (0.2 ms)      +---------------------+
|   GGUF model        | <======================== |   kNN decode leg  |
| (llama.cpp control  |                           |   + control vectors |
|  vectors / prompt   |                           |   + prompt injection|
+---------------------+                           +---------------------+
```

The compiler turns any folder into engram memory packs stored on SSD. At recall time, the GGUF model reads straight from the compiled pack — no re-reading source files, no API calls.

---

## 2. Ingest pipeline

### 2.1 Loaders (10)
PDF, DOCX, PPTX, XLSX, EPUB, audio (+whisper), images (+OCR), code, URLs, plain text.

### 2.2 Chunkers (3)
- `recursive` — character-aware splitting
- `token` — token-budget splitting
- `semantic` — embedding-similarity splitting

### 2.3 Export formats (8)
JSONL, JSON, CSV, MD, Parquet, Chroma, SQLite+FTS5, BM25.

### 2.4 Incremental builds
Fingerprinted inputs; only changed files are reprocessed. Drop-zone desktop + web UIs included.

---

## 3. Engram memory pack (`.nengram`)

Each shard is a fingerprinted GGUF container:
- **Model family** + **tokenizer hash** embedded in the header
- **~1k engrams ≈ 25 KB index**
- **Binary pack: ~950k engrams per GB** (measured 50k streaming write, 1,126 B/engram)
- Embed modes: `fp16` / `int8` / `none`
- Markdown files stay authoritative; the pack is a derived, gitignored index

---

## 4. Recall

### 4.1 Latency
**0.2 ms** per recall, returning a cited context block of **46–120 tokens**.

### 4.2 Activation formula
```
Recall activation = relevance × importance × recency
```
with one-hop association spread. Rewarded memories strengthen; unused ones decay with a **30-day half-life** (RL scheduler).

### 4.3 Delivery to GGUF model
Three legs, entropy-gated so the SSD is touched only when the model is unsure:

| Leg | Mechanism |
|-----|-----------|
| **Cortex control vectors** | Compiled from docs, loaded natively: `llama-server -m base.gguf --control-vector cortex_X.gguf` (PCA over activation pairs, no training) |
| **Prompt injection** | Grounded, sourced context block prepended to the prompt |
| **kNN decode blend** | `p = (1−λ)·p_model + λ·p_kNN` |

Works with **Ollama** (`--model qwen3:0.6b`, zero extra deps) or **GGUF paths** (`--model model.gguf`, via `llama-cpp-python`). No model attached? `ask` prints the grounded, sourced context block anyway.

---

## 5. Knowledge capacity (2 bits/param law, ICLR 2025)

| Model | Substrate size | Equivalent storage |
|-------|---------------|-------------------|
| 0.6 B | ≈ 150 MB | 3–7B-class storage |
| 3 B   | ≈ 750 MB | 3–7B-class storage |
| 7 B   | ≈ 1.75 GB | 3–7B-class storage |

A 1 GB substrate is **100% extractable** vs ~10–40% parametric. Retrieval ≈ **10–25× parameter equivalence** on covered knowledge (kNN-LM, RETRO — ICLR/ICML).

Included eval: `novium eval --model tiny.gguf --big 7b.gguf` measures lift on your own corpus.

---

## 6. Strategy comparison (14 strategies)

| Strategy | Kind | RAM | Index | Lat (ms) | RAM MB | CTX Tok |
|----------|------|-----|-------|----------|--------|---------|
| engram | memory | low | none | 0.20 | 0.002 | 46.0 |
| hipporag | corpus | med | graph | 2.39 | 0.014 | 25.5 |
| hybrid | corpus | med | tfidf | 2.60 | 0.007 | 82.0 |
| … | … | … | … | … | … | … |

Full matrix with `path:line` refs in `FEATURES.md`.

---

## 7. Agent bridge (Novium Operator Skill)

The compiler plugs into the [Novium Agent skill](https://github.com/Invarisum/Novium-Agent-skill):
- The skill's markdown memory (`.skill/`, `.novium/memory/`) compiles into this substrate
- `novium-ks recall-agent <agent_root> "query"` — cited context block
- `novium-ks cycle-agent <agent_root>` — decay / reinforce / prune
- `novium-ks build-agent <agent_root>` — compile fresh

Pair both with `nupm install agent-improve` (installs skill + compiler together).

---

## 8. Performance & constraints

- **Local inference ($0, offline):** Qwen3-0.6B-Q4_K_M (397 MB) loads in 0.6 s at ~36–41 tok/s; Qwen3-4B-Q4_K_M (2.5 GB) loads in 2.9 s at ~10 tok/s.
- **Small-model ceiling:** Below ~7 B, models (a) miss classic reasoning traps, (b) can echo system-prompt traces under injection despite doctrine, (c) drop protocol markers first. Use the local tier for classification/recall, not as the enforcement layer.
- **No post-training.** No API keys required for install, routing, mock A/B tests, or local-model runs.

---

## 9. File reference

| File | Purpose |
|------|---------|
| `cli.py` | RAG engine CLI (ingest / ask / eval / bench) |
| `app.py` | Drop-zone desktop + web UI |
| `search.py` | Search over compiled packs |
| `rag_engine/` | Core engine (pipeline, retrieval strategies, vectorstore exporter) |
| `novium_rag_plugin.cpp` | Native GGUF plugin port |
| `novium.json` | NUPM manifest (`kind: dataset`) |
| `install.sh` / `install.ps1` | One-line installers |
| `pyproject.toml` | Python packaging (`novium-ks` console script) |

---

<p align="center"><sub>Maintained by Invarisum · #RAG #KnowledgeSubstrate #GGUF #llama-cpp #LocalAI #Novium</sub></p>
