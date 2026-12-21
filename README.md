# Universal RAG Dataset Engine v3.5 — C++ Accelerated + RAG **or Engram**

Turn **notes, videos, links, books, PDFs, PPTX, DOCX, XLSX, photos, code** into a RAG dataset **or an agent memory (engram pack + brain)**. **C++ 3-5x hot paths**, **hybrid retrieval (BM25+vector+RRF)**, **FAISS ANN export**, **BGE/MiniLM local embeddings**, **skeleton drop zone** (no CLI).

**Rating: 9.3/10** — see `ERRORS_AND_BUGS.md` for fixes & `TODO.md` for remaining to reach 10.

## Docs (each in its own .md)
- **README.md** (this) — quick start, skeleton, CLI, C++ build, outputs
- **FEATURES.md** — full feature matrix with `path:line` refs
- **TODO.md** — done vs pending checklist
- **ERRORS_AND_BUGS.md** — fixed bugs + known issues + repro
- **skeleton/README.md** — drop zone 3 ways
- **cpp/README.md** — C++ acceleration details

## Skeleton (recommended) — No CLI, Just Drop

```
skeleton/
  01_drop_here/  videos/ photos/ documents/ books/ notes/ code/ links.txt
  03_dataset/    ← your chosen file appears here (jsonl/json/csv/md)
```

```bat
watch.bat                  # or python skeleton/watch.py — auto-watch, incremental, burst queue
python skeleton/drop_app.py   # desktop: 6 zones + Save as… + Output [jsonl/json/csv/md] + C++ badge threads
python skeleton/web_drop.py   # browser http://127.0.0.1:8000 — drag + Output chooser + /search
```

Drop any file → auto-routed by ext, OCR (tesseract), whisper (ffmpeg if present), dedup (SHA256), incremental (`file_hash`).

## CLI — Pick Your File

```bat
# choose format
python cli.py -i ingest -o output --format csv       # -> output/rag_dataset.csv
python cli.py -i ingest -o output --format json      # -> rag_dataset.json (array, schema-validated)
python cli.py -i ingest -o output --format md        # -> rag_dataset.md (TOC + per-file stats)

# ENGRAM — compile the same corpus into agent memory (pack + brain)
python cli.py -i ingest --formats engram             # -> output/engram_pack.jsonl + brain.json
python cli.py -i ingest --formats engram --embedding bge   # neural recall quality

# firepower
python cli.py -i ingest --formats jsonl faiss --embedding bge  # + FAISS ANN index
python search.py "how do I extract text from a photo"          # engram recall / hybrid search
```
See `FEATURES.md:10` for all formats (`jsonl,json,csv,md,parquet,hf,chroma,sqlite,bm25,engram,faiss`).

## C++ Acceleration

`cpp/rag_engine_cpp.cpp:1` (MinGW g++16.1 + pybind11 v3.1) — 8 funcs: `clean_text`, `file_hash`/`content_hash`/`sha256`, `chunk_recursive`, `chunk_token`, `batch_file_hash` (parallel threads), `batch_clean`, `dedup_indices`, `estimate_tokens`. Auto-used in `rag_engine/utils/helpers.py:8` (`cpp_available()`), fallback to Python if `rag_engine_cpp.pyd` missing. Build `cpp/build.bat:1` → `rag_engine_cpp.cp313-win_amd64.pyd` + `libwinpthread-1.dll`. Verified `2.0.0-cpp16.1-parallel` threads=6. Speed: `clean 100x 0.009s`, `chunk 20x 0.009s`, `cpp 100x 0.004s` (`tests/test_benchmark.py:1`).

## Quick Start

```bat
pip install -r requirements.txt
# optional: pip install pymupdf pytesseract sentence-transformers chromadb pyarrow faster-whisper ebooklib watchdog tkinterdnd2 faiss-cpu
pip install pybind11 && cpp\build.bat
python tests/test_pipeline.py && python tests/test_exporters.py && python tests/test_cpp.py  # all PASS
python tests/test_engram.py && python tests/test_hybrid.py  # engram + retrieval PASS
python cli.py -i skeleton/01_drop_here -o output --format csv --log INFO
python search.py  # engram recall or hybrid search over the built dataset
```

Config via `config.example.json:1` or `--config`, ignore via `.ragignore:1`, hidden-path safe for workspace `..... to dataset` `utils/helpers.py:43`.

## Outputs — Your Choosing

- **.csv** `vectorstore/exporter.py:38` — `id,text,source,doc_type,title,chunk_index,metadata,char_len,est_tokens,embedding` (full if <2000 rows else preview + `.npy` sidecar)
- **.json** `exporter.py:21` — array + schema assert
- **.md** `exporter.py:57` — summary + per-file + TOC anchors + page/token
- **.jsonl** — `qa` flags, **.parquet** — HF, **chroma_db/**, **.db** — SQLite+FTS5
- **.faiss** `exporter.py:export_faiss` — ANN index (flat exact <20k rows, IVF above) + `.meta.jsonl` sidecar

## Engram Mode — RAG **or** Memory

Same pipeline, different brain: `--formats engram` compiles chunks into an **agent memory pack** `rag_engine/engram/compiler.py:1`:

- **engram_pack.jsonl** — memory traces, each with `type` (semantic/episodic/procedural), `importance` + `strength` scores, `keywords`/`entities`, `associations` (semantic cosine + shared-entity + sequence links), `sources`, `tags`
- **brain.json** — concept graph (shared entities/topics), co-occurrence edges, topic clusters, timeline
- **Consolidation** — near-duplicate chunks merge into stronger engrams (`strength` 0.5→1.0, `--no-consolidate` to disable)
- **Recall** — `rag_engine/engram/retriever.py:1` `EngramRetriever.pack.recall(query)` — activation = relevance × importance × recency (half-life `engram_decay_days`) + one-hop association spread; `touch()` access stats persist via `save()`

```python
from rag_engine.engram.retriever import EngramRetriever
r = EngramRetriever("output/engram_pack.jsonl")
hits = r.recall("how to extract text from a photo", k=3)   # [{engram, activation}]
```

## Hybrid Retrieval — BM25 + Vector + RRF

`rag_engine/retrieval/hybrid.py:1` `HybridSearcher` — Okapi BM25 + cosine vector leg + **Reciprocal Rank Fusion** + lexical rerank (keyword coverage + exact-phrase bonus). No heavy deps; vector leg activates when you pass `query_embed_fn` (use `Embedder.embed_query` for BGE-prefixed queries). `search.py` auto-picks engram recall if a pack exists, else hybrid over `rag_dataset.jsonl`.

## Project Tree

```
rag_engine/  loaders/ chunking/ embeddings/ vectorstore/ engram/ retrieval/ utils/
cpp/  skeleton/  tests/  ingest/  output/  examples/
cli.py  search.py  app.py  config.example.json  requirements.txt
FEATURES.md  TODO.md  ERRORS_AND_BUGS.md  README.md
```

## Verification

```bat
python cli.py -i ingest -o my.csv --format csv && cat output/rag_dataset.csv | head
python cli.py -i ingest --formats engram && python search.py "ocr photo text"
python tests/test_engram.py && python tests/test_hybrid.py && python tests/test_faiss_export.py
python -c "import rag_engine_cpp; print(rag_engine_cpp.version())"  # 2.0.0-cpp16.1-parallel
```
