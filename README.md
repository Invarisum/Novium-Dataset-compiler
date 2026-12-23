# Novium Knowledge Substrate

**Give a local GGUF model more knowledge — with 0.2 ms recall, 0.002 MB RAM, and ~46 context tokens per query. No post-training. SSD-first.**

Turn any folder — notes, PDFs, code, videos, links — into an **engram memory pack**: typed memory traces (semantic facts / episodic events / procedural how-tos) with importance, associations, and an RL scheduler that strengthens what you use and forgets what you don't. Then recall it from **any GGUF model** via native llama.cpp control vectors, prompt injection, or a kNN decode blend.

## 30-second start

```bat
pip install novium-substrate        # or: pip install -e . from a clone
novium demo                         # compiles sample docs, answers 3 questions, prints the bench
```

That's the whole product — compile once, recall cheap, cite sources.

## Ask your docs (with your local model)

```bat
novium ask "how does recall activation work?" --docs ./my-notes --model qwen3:0.6b
```

```text
Recall activation = relevance × importance × recency, with one-hop association
spread. Rewarded memories strengthen; unused ones decay with a 30-day half-life.

# sources: engram.md | context: 98 tok | gen: 412 ms
```

Works with **Ollama** (`--model qwen3:0.6b`, zero extra deps) or **GGUF paths** (`--model model.gguf`, via llama-cpp-python). No model attached? `ask` prints the grounded, sourced context block anyway — the knowledge layer works standalone.

## Measured, not claimed

```
strategy       kind   ram   index    lat ms   RAM MB  ctx tok
engram         memory low   none     0.20     0.002     46.0
hipporag       corpus med   graph    2.39     0.014     25.5
hybrid         corpus med   tfidf    2.60     0.007     82.0
...            (14 strategies — novium bench --docs ./my-notes)
```

- **Binary pack: ~950k engrams per GB** (measured 50k streaming write, 1,126 B/engram; fp16/int8/none embed modes)
- **Knowledge capacity** (2 bits/param law, ICLR 2025): 0.6B ≈ 150 MB, 3B ≈ 750 MB, 7B ≈ 1.75 GB — a 1 GB substrate is 3–7B-class *storage*, 100% extractable vs ~10–40% parametric
- **Retrieval ≈ 10–25× parameter equivalence on covered knowledge** (kNN-LM, RETRO — ICLR/ICML)
- **Knowledge-equivalence eval included**: `novium eval --model tiny.gguf --big 7b.gguf` measures the lift on your own corpus instead of trusting claims

## What it is / what it isn't

| ✅ | ❌ |
|---|---|
| Domain factuality with citations | reasoning / math / generation polish (model's job) |
| Memory that sharpens with use (RL) | general world knowledge beyond your corpus |
| Native llama.cpp control vectors | fine-tuning the base model (that's skill packs, opt-in) |
| 12 GB-class hardware, SSD-first | VRAM-hogging indexes |

## The GGUF substrate

- **Cortex control vectors** — compiled from your docs, load natively: `llama-server -m base.gguf --control-vector cortex_X.gguf` (no training; PCA over activation pairs)
- **`.nengram` shards** — fingerprinted GGUF containers (model family, tokenizer hash), 1k engrams ≈ 25 KB index
- **kNN decode leg** — `p = (1−λ)·p_model + λ·p_kNN`, entropy-gated so the SSD is touched only when the model is unsure
- **Skill packs** — Gekhman-filtered LoRA/DoRA (never trains on unknown facts — that teaches hallucination), DARE/TIES composition, GGUF-LoRA export

## Also a full RAG engine

10 ingest loaders (PDF/DOCX/PPTX/XLSX/EPUB/audio+whisper/images+OCR/code/URLs), 3 chunkers, 8 export formats (JSONL/JSON/CSV/MD/Parquet/Chroma/SQLite+FTS5/BM25), C++-accelerated hot paths, incremental builds, drop-zone UIs (desktop + web), and an agent bridge that turns the [Novium Operator Skill](https://github.com/Invarisum/Novium-Agent-skill)'s markdown memory into this substrate.

## Install

```bat
pip install git+https://github.com/Invarisum/Novium-RAG-Dataset-compiler.git   # core + CLI (novium-ks)
pip install -e ".[all]"                # from a clone: + ingest loaders, embeddings, gguf, faiss
pip install -e ".[runtime]"            # + llama-cpp-python for direct GGUF answering
```

Python 3.10–3.13 · Windows/Linux/macOS · Apache-2.0 models, MIT code. (PyPI release queued right after the GitHub ship.)

### One-line installers

\`\`\`bash
# Linux / macOS
bash install.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File install.ps1
\`\`\`

Clones the repo to `~/.novium/rag-compiler` and runs `pip install -r requirements.txt`. Afterward:

\`\`\`bash
py -3 cli.py --help        # full RAG engine CLI
nupm x dataset-compiler --help   # one-off run from any project, no install
\`\`\`

Or via [NUPM](https://github.com/Invarisum/Novium-Universal-Package-Manager):

\`\`\`bash
nupm install dataset-compiler     # install this compiler into a project
nupm install agent-improve        # install compiler + agent skill together
\`\`\`

## Docs

- `FEATURES.md` — full feature matrix with `path:line` refs
- `SMALL_WEIGHTS_RESEARCH.md` — the research: RAG/engram/steering/LoRA/editing/memory-layers, capacity math, hardware reality, community model digest
- `TODO.md` — done vs pending · `RELEASE_NOTES.md` — v1.1.0 changelog
