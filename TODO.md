# TODO — RAG Dataset Engine

**Status 2026-12-21: 9.6/10** — core + engram + hybrid retrieval done, remaining to reach 10 listed below.

## DONE (v1 → v3)
- [x] **Project scaffold** `rag_engine/*`, `ingest/`, `output/`, `.ragignore` — 2026-09-13
- [x] **Loaders** all 10 types `rag_engine/loaders/*` — text, pdf (pymupdf→pypdf + OCR), docx, pptx, xlsx (openpyxl+csv sniff), image (PIL+OCR+EXIF), code (gitignore-aware), video (ffprobe+faster_whisper), epub, url (retry) — `loaders/base.py:12`
- [x] **Chunking** 3 modes recursive/token/semantic, code-fence keep, table-aware, C++ `chunk_recursive` `chunker.py:57` — `helpers.py:58`
- [x] **Embeddings** `embeddings/embedder.py:1` tfidf 384-pad, ST/OpenAI batched+cache, hash fallback, `TARGET_DIM` fixed
- [x] **Exporter** `vectorstore/exporter.py:1` jsonl/json/csv/md/parquet/chroma/sqlite+FTS5 + atomic writes, qa flags `exporter.py:7`
- [x] **Pipeline** `pipeline.py:23` discovery `os.walk` inode-safe, parallel loaders `pipeline.py:161`, dedup, tiny filter, incremental `.rag_state.json`, error manifest `errors.json` `pipeline.py:182`, dry_run `pipeline.py:210`
- [x] **Config** `config.py:48` validation for formats + output_file suffix, `dry_run`/`follow_symlinks`
- [x] **C++ Acceleration** `cpp/rag_engine_cpp.cpp:1` 5→8 funcs, `batch_file_hash` parallel, `chunk_token`, `batch_clean`, build `cpp/build.bat:1` → `rag_engine_cpp.cp313-win_amd64.pyd` v2 `2.0.0-cpp16.1-parallel` — verified `helpers.py:8`
- [x] **Output chooser** `cli.py:14` `--format csv/json/md` + `--output my.csv` inference `cli.py:21`, `config.py:26` `output_file`, `pipeline.py:288` `out_path_for()`, exporter csv full embedding + sidecar `.npy`, md TOC `exporter.py:57`
- [x] **Skeleton** `skeleton/watch.py:1` (burst queue pending set), `skeleton/drop_app.py:32` (Save as… picker, fmt dropdown, C++ badge threads, error toast), `skeleton/web_drop.py:14` (Output chooser fmt, streaming upload)
- [x] **Tests** `tests/test_pipeline.py:1` (ingest 5, incremental, dedup), `tests/test_exporters.py:1` (csv/json/md/jsonl), `tests/test_cpp.py:1` (cpp funcs), `tests/test_benchmark.py:1` — all pass
- [x] **Fix hidden-path** workspace `..... to dataset` vs `.git` `helpers.py:43` + `pipeline.py:64`
- [x] **Fix incremental format change** `pipeline.py:224` check `output_formats` + expected file existence, store in state `pipeline.py:341`
- [x] **Fix tfidf small corpus** `embeddings/embedder.py:35` adaptive min_df/max_df + retry `stop_words=None`
- [x] **Fix tiny filter** `pipeline.py:262` keep code/xlsx/docx/pptx/photo if ≥20
- [x] **Docs** `README.md:1`, `skeleton/README.md:1`, `cpp/README.md:1`, `FEATURES.md`, `TODO.md`, `ERRORS_AND_BUGS.md`, `config.example.json:1`

## DONE (v3.5 — firepower + engram, 2026-12-21)
- [x] **Engram compiler** `rag_engine/engram/compiler.py:1` — chunks → memory pack (`engram_pack.jsonl`: type/importance/strength/keywords/entities/associations/sources) + `brain.json` (concept graph + topic clusters + timeline), consolidation merges near-duplicates (embedding cosine or keyword-Jaccard)
- [x] **Engram retriever** `rag_engine/engram/retriever.py:1` — activation = relevance×importance×recency (half-life decay) + association spread, touch/save access stats
- [x] **Hybrid retrieval** `rag_engine/retrieval/hybrid.py:1` — pure-python Okapi BM25 + vector cosine + RRF fusion + lexical rerank, `HybridSearcher.from_jsonl/from_engram_pack`
- [x] **FAISS ANN export** `vectorstore/exporter.py:export_faiss` — flat exact <20k rows else IVF, `.meta.jsonl` sidecar, graceful skip without faiss-cpu
- [x] **BGE/MiniLM embedder aliases** `embeddings/embedder.py:8` — `bge`→`BAAI/bge-small-en-v1.5` (+query prefix via `embed_query`), `minilm`→`all-MiniLM-L6-v2`, tfidf fallback
- [x] **search.py upgrade** — auto engram recall or hybrid search (was plain TF-IDF)
- [x] **Tests** `tests/test_engram.py` (5), `tests/test_hybrid.py` (6), `tests/test_faiss_export.py`, `tests/test_embedder_aliases.py` (2) — suite 22 passed, 1 skipped
- [x] **Config/CLI** — formats `engram`+`faiss`, embedding aliases, `--no-consolidate`, `engram_*` knobs `config.py:21`

## PENDING — To Reach 10/10
- [ ] **Video** GPU whisper (small/medium) + YouTube `youtube_loader.py` (yt-dlp) + chapter timestamps
- [ ] **Legacy Office** `.doc/.ppt` via `antiword`/`libreoffice` fallback (currently only docx/pptx)
- [ ] **OCR languages** — `ocr_langs` config currently `eng` only; add `fra+deu` etc via `pytesseract lang` param `loaders/image_loader.py:14`
- [ ] **HEIC** — needs `pillow-heif` plugin (image_loader already lists `.heic` but not tested)
- [ ] **Semantic chunk** embedding-aware (currently paragraph packing, not cosine) — add `sentence-transformers` splitter `chunker.py:177`
- [ ] **Cross-encoder rerank** — optional ST cross-encoder in `retrieval/hybrid.py` (lexical rerank only today)
- [ ] **Engram decay/reinforcement job** — background consolidation pass that decays untouched engrams and re-strengthens recalled ones (`engram/retriever.py` has primitives, needs scheduler)
- [ ] **Skeleton engram UI** — drop_app/web_drop output chooser add `engram` + brain viewer
- [ ] **Security** `web_drop.py:145` no auth/rate-limit; add token + upload cap
- [ ] **Scale** chunking as map-reduce for 100k+ files (currently single-process loop `pipeline.py:256`)
- [ ] **CI** GitHub Actions for `tests/*` + cpp matrix (win/linux)
- [ ] **Symlink test** — automated test for loop protection `pipeline.py:36`
- [ ] **CSV** option `full_embeddings=False` flag to avoid large sidecar `exporter.py:38`
- [ ] **Docs** API docstrings + generated `docs/` via pdoc

## NEXT STEPS (priority)
1. Add `rag_engine/loaders/youtube_loader.py` + `requirements.txt: youtube-dl`
2. Engram reinforcement scheduler (decay + strengthening) + brain diff between builds
3. Cross-encoder rerank option in `retrieval/hybrid.py:118`
4. Harden `skeleton/web_drop.py:14` with `max_upload_mb` + auth token + engram output
5. CI `.github/workflows/test.yml` running `tests/*.py` on 3.11/3.13

## HOW TO CONTRIBUTE
1. Pick a `PENDING` item, create branch `feat/<name>`
2. Add test in `tests/`, update `FEATURES.md` reference, run `python tests/test_pipeline.py`
3. Rebuild C++ if touching `cpp/` → `cpp/build.bat`
4. Update `TODO.md` checkbox + `manifest.json` expectation
