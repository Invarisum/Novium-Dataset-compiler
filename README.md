<p align="center">
  <img src="docs/assets/logo-novium-dataset-compiler.gif" width="190" alt="Novium Dataset Compiler logo — teal hexagon whose progress bar snakes around and an N fades in"/>
</p>

<p align="center">
  <a href="https://github.com/Invarisum/Novium-Dataset-compiler/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-passing-22d3ee.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22d3ee.svg" alt="License: MIT"></a>
  <a href="https://github.com/Invarisum/Novium-Dataset-compiler/releases/latest"><img src="https://img.shields.io/github/v/release/Invarisum/Novium-Dataset-compiler?label=latest" alt="Latest release"></a>
  <a href="#-local--offline-tier"><img src="https://img.shields.io/badge/local%20tier-%240%20%C2%B7%20offline-fbbf24.svg" alt="Local tier: $0 offline"></a>
  <a><img src="https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.13-22d3ee.svg" alt="Python"></a>
</p>

<h1 align="center">Novium Dataset Compiler</h1>

<p align="center">
  <img src="docs/assets/demo.gif" width="900" alt="demo — novium demo compiles docs into engram packs, then novium ask recalls in 0.2 ms"/>
</p>

<p align="center">
  Turn any folder — notes, PDFs, code, videos, links — into an <b>engram memory pack</b>: typed memory traces (semantic facts / episodic events / procedural how-tos) with importance, associations, and an RL scheduler that strengthens what you use and forgets what you don't. Then recall it from <b>any GGUF model</b> via native llama.cpp control vectors, prompt injection, or a kNN decode blend — <b>0.2 ms recall, ~46 context tokens, SSD-first, no post-training.</b>
</p>

<details open>
<summary><b>🔗 Quick links</b></summary>

| | |
|---|---|
| **Install** | `nupm install dataset-compiler`  ·  `bash install.sh`  ·  `pip install git+https://github.com/Invarisum/novium-dataset-compiler.git` |
| **One-liner** | `bash install.sh` (Linux/macOS) · `powershell -ExecutionPolicy Bypass -File install.ps1` (Windows) |
| **Run** | `py -3 cli.py --help` · `nupm x dataset-compiler --help` |
| **Pair with** | [Novium Agent skill](https://github.com/Invarisum/Novium-Agent-skill) via `nupm install agent-improve` |
| **Docs** | `FEATURES.md` · `TODO.md` · `RELEASE_NOTES.md` · `SECURITY_AUDIT.md` |

</details>

## 30-second start

```bat
pip install novium-substrate        # or: pip install -e . from a clone
novium demo                         # compiles sample docs, answers 3 questions, prints the bench
```

That's the whole product â€” compile once, recall cheap, cite sources.

## Ask your docs (with your local model)

```bat
novium ask "how does recall activation work?" --docs ./my-notes --model qwen3:0.6b
```

```text
Recall activation = relevance Ã— importance Ã— recency, with one-hop association
spread. Rewarded memories strengthen; unused ones decay with a 30-day half-life.

# sources: engram.md | context: 98 tok | gen: 412 ms
```

Works with **Ollama** (`--model qwen3:0.6b`, zero extra deps) or **GGUF paths** (`--model model.gguf`, via llama-cpp-python). No model attached? `ask` prints the grounded, sourced context block anyway â€” the knowledge layer works standalone.

## Measured, not claimed

```
strategy       kind   ram   index    lat ms   RAM MB  ctx tok
engram         memory low   none     0.20     0.002     46.0
hipporag       corpus med   graph    2.39     0.014     25.5
hybrid         corpus med   tfidf    2.60     0.007     82.0
...            (14 strategies â€” novium bench --docs ./my-notes)
```

- **Binary pack: ~950k engrams per GB** (measured 50k streaming write, 1,126 B/engram; fp16/int8/none embed modes)
- **Knowledge capacity** (2 bits/param law, ICLR 2025): 0.6B â‰ˆ 150 MB, 3B â‰ˆ 750 MB, 7B â‰ˆ 1.75 GB â€” a 1 GB substrate is 3â€“7B-class *storage*, 100% extractable vs ~10â€“40% parametric
- **Retrieval â‰ˆ 10â€“25Ã— parameter equivalence on covered knowledge** (kNN-LM, RETRO â€” ICLR/ICML)
- **Knowledge-equivalence eval included**: `novium eval --model tiny.gguf --big 7b.gguf` measures the lift on your own corpus instead of trusting claims

## What it is / what it isn't

| âœ… | âŒ |
|---|---|
| Domain factuality with citations | reasoning / math / generation polish (model's job) |
| Memory that sharpens with use (RL) | general world knowledge beyond your corpus |
| Native llama.cpp control vectors | fine-tuning the base model (that's skill packs, opt-in) |
| 12 GB-class hardware, SSD-first | VRAM-hogging indexes |

## The GGUF substrate

- **Cortex control vectors** â€” compiled from your docs, load natively: `llama-server -m base.gguf --control-vector cortex_X.gguf` (no training; PCA over activation pairs)
- **`.nengram` shards** â€” fingerprinted GGUF containers (model family, tokenizer hash), 1k engrams â‰ˆ 25 KB index
- **kNN decode leg** â€” `p = (1âˆ’Î»)Â·p_model + Î»Â·p_kNN`, entropy-gated so the SSD is touched only when the model is unsure
- **Skill packs** â€” Gekhman-filtered LoRA/DoRA (never trains on unknown facts â€” that teaches hallucination), DARE/TIES composition, GGUF-LoRA export

## Also a full RAG engine

10 ingest loaders (PDF/DOCX/PPTX/XLSX/EPUB/audio+whisper/images+OCR/code/URLs), 3 chunkers, 8 export formats (JSONL/JSON/CSV/MD/Parquet/Chroma/SQLite+FTS5/BM25), C++-accelerated hot paths, incremental builds, drop-zone UIs (desktop + web), and an agent bridge that turns the [Novium Operator Skill](https://github.com/Invarisum/Novium-Agent-skill)'s markdown memory into this substrate.

## Install

```bat
pip install git+https://github.com/Invarisum/novium-dataset-compiler.git   # core + CLI (novium-ks)
pip install -e ".[all]"                # from a clone: + ingest loaders, embeddings, gguf, faiss
pip install -e ".[runtime]"            # + llama-cpp-python for direct GGUF answering
```

Python 3.10â€“3.13 Â· Windows/Linux/macOS Â· Apache-2.0 models, MIT code. (PyPI release queued right after the GitHub ship.)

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

- `FEATURES.md` â€” full feature matrix with `path:line` refs
- `SMALL_WEIGHTS_RESEARCH.md` â€” the research: RAG/engram/steering/LoRA/editing/memory-layers, capacity math, hardware reality, community model digest
- `TODO.md` â€” done vs pending Â· `RELEASE_NOTES.md` â€” v1.1.0 changelog

