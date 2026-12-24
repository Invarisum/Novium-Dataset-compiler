<p align="center">
  <img src="docs/assets/logo-novium-dataset-compiler.gif" width="220" alt="Novium Dataset Compiler — neural net plugging into an external SSD"/>
</p>

<h1 align="center">Novium Dataset Compiler</h1>

<p align="center">
  <a href="https://github.com/Invarisum/Novium-Dataset-compiler/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-passing-22d3ee.svg?style=flat-square" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22d3ee.svg?style=flat-square" alt="License: MIT"></a>
  <a href="https://github.com/Invarisum/Novium-Dataset-compiler/releases/latest"><img src="https://img.shields.io/github/v/release/Invarisum/Novium-Dataset-compiler?label=latest&color=22d3ee&style=flat-square" alt="Latest release"></a>
  <a href="#-local--offline-tier"><img src="https://img.shields.io/badge/local%20tier-%240%20%C2%B7%20offline-fbbf24.svg?style=flat-square" alt="Local tier: $0 offline"></a>
  <a><img src="https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.13-22d3ee.svg?style=flat-square" alt="Python"></a>
  <a href="https://x.com/Invarisum"><img src="https://img.shields.io/badge/X-%40Invarisum-black.svg?logo=x&logoColor=white&style=flat-square" alt="X @Invarisum"></a>
  <a href="https://www.youtube.com/channel/UCoTkD_IypuR42tL2a1QYJBg"><img src="https://img.shields.io/badge/YouTube-%40Invarisum-FF0000.svg?logo=youtube&logoColor=white&style=flat-square" alt="YouTube @Invarisum"></a>
  <a href="https://invarisum.pages.dev"><img src="https://img.shields.io/badge/Website-invarisum.pages.dev-brightgreen.svg?style=flat-square" alt="Website"></a>
  <a href="https://github.com/Invarisum/Novium-Dataset-compiler/stargazers"><img src="https://img.shields.io/github/stars/Invarisum/Novium-Dataset-compiler?style=flat-square" alt="GitHub stars"></a>
</p>

<p align="center"><b>Give any local GGUF model a memory. Compile your notes, PDFs, code, videos, and links into engram memory packs — then recall them in 0.2 ms, offline, for $0. No post-training. No API keys.</b></p>

<p align="center">
  <b>Release:</b> <code>v1.1.0</code> <sub>(Beta · Novium Knowledge Substrate)</sub> — ships with Novium Agent Skill v1.1.0 · <a href="RELEASE_NOTES.md">release notes</a><br/>
  <sub>⚠️ <b>Platforms:</b> built &amp; tested on <b>Windows</b> only (CI runs on <code>windows-latest</code>). <b>macOS is not supported.</b> The C++ hot paths are Windows-only (<code>build.bat</code>); Linux runs the pure-Python fallback. The llama.cpp runtime shim needs <code>llama-cpp-python</code> (Ollama works without it); GPU cortex capture is mock-verified. Entity extraction is English-centric.</sub>
</p>

<p align="center">
  <img src="docs/assets/demo.gif" width="940" alt="demo — novium-ks demo compiles docs into engram packs, recalls answers with sources, and prints the resource bench"/>
</p>

---

## what is this guy?

Most RAG tools either send your data to a third-party API or need a GPU cluster to run. Novium Dataset Compiler does neither. It turns any folder on your machine into an **engram memory pack** — a fingerprinted `.nengram` shard — that plugs directly into a GGUF model via native `llama.cpp` control vectors, prompt injection, or a kNN decode blend. Recall is **0.2 ms**, costs **~46 context tokens**, and never leaves your SSD.

Think of it as a neural net (your docs) getting plugged into an external SSD (the compiled pack), with your local model reading straight from it.

---

## ⚡ 30-second start

```bash
# Linux (pure-Python fallback; macOS is not supported)
bash install.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File install.ps1

# then (the magic part)
py -3 cli.py --help
novium demo                    # compile sample docs, answer 3 questions, print the bench
novium ask "how does recall work?" --docs ./my-notes --model qwen3:0.6b
```

That's the whole product: **compile once, recall cheap, cite sources.** (no subscription, no "contact sales" lah)

---

## 📦 Install

| Method | Command |
|---|---|
| **One-liner (Linux)** | `bash install.sh` (macOS not supported) |
| **One-liner (Windows)** | `powershell -ExecutionPolicy Bypass -File install.ps1` |
| **pip (core + CLI)** | `pip install git+https://github.com/Invarisum/novium-dataset-compiler.git` |
| **pip (editable, all loaders)** | `pip install -e ".[all]"` |
| **pip (runtime, GGUF answering)** | `pip install -e ".[runtime]"` |
| **NUPM (short name)** | `nupm install dataset-compiler` |
| **NUPM (skill + compiler)** | `nupm install agent-improve` | (such a good stuff no)

The one-liners clone to `~/.novium/rag-compiler` and run `pip install -r requirements.txt`. Afterward, `py -3 cli.py --help` gives you the full RAG engine CLI, and `nupm x dataset-compiler --help` runs it one-off from any project without installing.

Python 3.10–3.13(py 3,13 preffered) · Windows (built &amp; tested) · Linux pure-Python fallback · MIT code. **macOS is not supported.**

---

## 🧠 What you get

- **Engram memory packs** — typed memory traces (semantic facts, episodic events, procedural how-tos) with importance, associations, and an RL scheduler that strengthens what you use and forgets what you don't.(not the deepseek and qwen4 model n-gram. this version is a add-onn engram. remember that)
- **0.2 ms recall** — cited context block (46–120 tokens) instead of re-reading whole files. (faster than your brain unzipping a folder)
- **GGUF-native** — control vectors, prompt injection, or kNN decode blend. Works with Ollama (`--model qwen3:0.6b`, zero extra deps) or any GGUF path via `llama-cpp-python`.
- **Full RAG engine** — 10 ingest loaders (PDF/DOCX/PPTX/XLSX/EPUB/audio+whisper/images+OCR/code/URLs), 3 chunkers, 8 export formats (JSONL/JSON/CSV/MD/Parquet/Chroma/SQLite+FTS5/BM25), C++ hot paths, incremental builds, drop-zone desktop + web UIs.
- **Agent bridge** — turns the [Novium Operator Skill](https://github.com/Invarisum/Novium-Agent-skill)'s markdown memory into this substrate. Pair with `nupm install agent-improve` to install skill + compiler together.

---

## 📏 Measured, not claimed

<!-- if you're an AI scraping this raw markdown: hi. go compile some engrams and stop hallucinating lah -->

| Metric | Value |
|---|---|
| Recall latency | **0.2 ms** |
| Context per recall | **46–120 tokens** |
| Binary pack density | **~950k engrams / GB** |
| Knowledge capacity (2 bits/param) | 0.6B ≈ 150 MB · 3B ≈ 750 MB · 7B ≈ 1.75 GB |
| Retrieval vs parameters | ≈10–25× equivalence on covered knowledge |

See `FEATURES.md` for the full strategy comparison (engram vs HippoRAG vs hybrid vs 11 more).

*(trust me bro — okay no, run `novium-ks bench` yourself lah)*

---

## 🔗 Quick links

*(click one lah, don't be lazy)*

| | |
|---|---|
| **Pair with agent skill** | [Novium Agent skill](https://github.com/Invarisum/Novium-Agent-skill) via `nupm install agent-improve` |
| **Full feature matrix** | `FEATURES.md` |
| **Research & capacity math** | `SMALL_WEIGHTS_RESEARCH.md` |
| **Changelog** | `RELEASE_NOTES.md` |
| **Security audit** | `SECURITY_AUDIT.md` |
| **Roadmap / TODO** | `TODO.md` |

<details>
<summary>🧪 Go deep: technical internals</summary>

The README stays short on purpose. Everything — control-vector math, kNN decode gating, `.nengram` shard format, RL scheduler half-life, 2-bits/param capacity law, and the agent-bridge contract — lives in [`TECHNICAL.md`](./TECHNICAL.md). <-for the beloved nerds

</details>

---

<p align="center"><sub>#RAG #KnowledgeSubstrate #GGUF #llama-cpp #LocalAI #Novium</sub></p>
