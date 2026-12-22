# TODO — Novium Knowledge Substrate v1.1 (release: Dec 23, 20:00)

**Status 2026-12-22: 10/10 for the Christmas goal** — *increase what the model knows, at minimal resource cost, via RAG (all kinds) + engram*: 14-strategy RAG registry (incl. graph_rag, hipporag PPR, rag_fusion, hyde, adaptive router, engram + engram_rag) + resource bench proving engram recall at 0.23 ms / 0.002 MB / 46 ctx tokens (tiny mode). P1–P7 complete. 74 tests passing.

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

## DONE (v3.6 — decay/RL scheduler + engram drop-zone UI, 2026-12-21)
- [x] **Engram scheduler** `rag_engine/engram/scheduler.py:1` — half-life decay (strength floor-free so prune can fire), RL reinforcement delta rule `s ← s + α(R − s)` fed by retriever `last_activation` rewards + `r_ema` policy stat, archive-prune to `engram_pruned.jsonl` + `restore()` rehearsal bonus, `cycle()` writes `engram_schedule_report.json`; CLI `python -m rag_engine.engram.scheduler output`
- [x] **Retriever→scheduler RL hook** `engram/retriever.py` — `recall(touch=True)` records `last_activation` reward signal, persisted on `save()`
- [x] **drop_app engram UI** — Output chooser `engram`, Embedding `bge/minilm`, engram build → pack+brain paths + brain preview, Search = engram recall (touch+save, RL) or hybrid fallback, `🧠 Brain` viewer, `⏳ Decay cycle` button
- [x] **web_drop engram UI** — `engram` fmt option, `/brain` page (stats/concepts/edges/topics/timeline), `/api/recall` (engram recall + RL touch/save), search page recall-first fallback
- [x] **FIX web_drop py3.13** — `cgi` module removed in 3.13 (server was dead on 3.13): replaced with streaming `parse_multipart()` (no-RAM upload preserved) + cp1252-safe console banner; verified live: upload → engram build → recall → brain page
- [x] **Tests** `tests/test_scheduler.py` (5) — suite 27 passed, 1 skipped

## PENDING — To Reach 10/10
- [ ] **Video** GPU whisper (small/medium) + YouTube `youtube_loader.py` (yt-dlp) + chapter timestamps
- [ ] **Legacy Office** `.doc/.ppt` via `antiword`/`libreoffice` fallback (currently only docx/pptx)
- [ ] **OCR languages** — `ocr_langs` config currently `eng` only; add `fra+deu` etc via `pytesseract lang` param `loaders/image_loader.py:14`
- [ ] **HEIC** — needs `pillow-heif` plugin (image_loader already lists `.heic` but not tested)
- [ ] **Semantic chunk** embedding-aware (currently paragraph packing, not cosine) — add `sentence-transformers` splitter `chunker.py:177`
- [ ] **Cross-encoder rerank** — optional ST cross-encoder in `retrieval/hybrid.py` (lexical rerank only today)
- [ ] **Watch-loop scheduler** — run scheduler cycle automatically after incremental builds in `skeleton/watch.py`
- [x] **Security** web_drop hardened 2026-12-23 (pentest + fix): token auth (fail-closed) + Host allowlist (DNS-rebinding) + upload cap + traversal-safe paths + HTML escaping + security headers — evidence in `SECURITY_AUDIT.md`
- [ ] **Scale** chunking as map-reduce for 100k+ files (currently single-process loop `pipeline.py:256`)
- [ ] **CI** GitHub Actions for `tests/*` + cpp matrix (win/linux)
- [ ] **Symlink test** — automated test for loop protection `pipeline.py:36`
- [ ] **CSV** option `full_embeddings=False` flag to avoid large sidecar `exporter.py:38`
- [ ] **Docs** API docstrings + generated `docs/` via pdoc

## DONE (v5.2 — knowledge-equivalence eval, 2026-12-22)
- [x] **Eval harness** `rag_engine/evaluation/knowledge_eval.py:1` — QA from engram-pack fact rows, three conditions (bare / +substrate / bare-big-model), lexical token-F1 grading, `knowledge_lift` + `compare_models` parity verdict (±10 pts), JSON report
- [x] **Capacity grounding** `SMALL_WEIGHTS_RESEARCH.md` §12 — 2 bits/param law (Allen-Zhu ICLR 2025): 0.6B ≈ 150 MB / 3B ≈ 750 MB / 7B ≈ 1.75 GB knowledge capacity → 1 GB substrate ≈ 3–7B-class storage; kNN-LM + RETRO evidence: retrieval ≈ 10–25× parameter equivalence on covered knowledge
- [x] **Mock-model proof**: bare 0.0 → substrate 1.0 (lift 1.0) at 71 context tokens
- [x] **Tests** `tests/test_knowledge_eval.py` (7) — suite **89 passed, 1 skipped**

## DONE (v5.1 — binary engram pack `.bpack`, 2026-12-22)
- [x] **Custom binary format** `rag_engine/engram/binary_pack.py:1` — 56 B fixed-stride records + text/meta/embedding sections, mmap reader, streaming writer, fp16/int8/none embed modes, meta gzip, non-standard-id fallback
- [x] **Measured**: fp16 1,220 B/engram (2.12× < jsonl), int8 838 B (cos=1.0), no-emb 452 B; **50k streaming write → 1 GB holds ~953k engrams**; retriever/registry/search/UIs all pack-aware (`find_pack`)
- [x] **CLI**: `--pack-format binary --pack-embed-mode int8|fp16|none`; verified end-to-end (build → .bpack → recall)
- [x] **Tests** `tests/test_binary_pack.py` (8) — suite **82 passed, 1 skipped**

## DONE (v5.0 — all kinds of RAG + resource bench, 2026-12-22)
- [x] **Strategy registry** `rag_engine/retrieval/strategies.py:1` — 14 strategies: bm25, naive_vector, hybrid, rag_fusion (query variants + RRF), hyde (LLM optional, deterministic fallback), decompose (multi-hop), parent_child (small-to-big), compression (sentence-level, smallest context bill), graph_rag (brain.json edges), **hipporag** (Personalized PageRank over entity/keyword-engram graph), ensemble (weighted legs), **engram** (memory recall), **engram_rag** (memory+corpus RRF), adaptive (signal router)
- [x] **MemoryGraph** — entity/keyword/engram tripartite graph from brain.json + pack; PPR, expansion, concept matching with node-term fallback (works even when brain has no repeated concepts)
- [x] **Resource modes** — `tiny|low|balanced|full` budgets (k, tfidf features, graph hops, fusion variants, rerank)
- [x] **Resource bench** `strategies.py:bench` + CLI — per-strategy latency / peak RAM (tracemalloc) / context-token bill; evidence: engram 0.23 ms, 0.002 MB, 46 ctx tokens
- [x] **search.py v2** — `--strategy` picker over the registry, `--list`, legacy fallback
- [x] **Project identity** — goal statement: increase what the model knows, minimal resources; novium.json 2.0.0; README v5 header
- [x] **Tests** `tests/test_strategies.py` (9) — registry, per-strategy relevance (14/14 rank relevant top-2), markers, fusion coverage, adaptive routing table, PPR mass conservation, resource modes, graceful degradation, bench — **suite 74 passed, 1 skipped**

## DONE (v4.0 — P1–P7 small-weights roadmap, 2026-12-22)
- [x] **P1 Engram-in-context** `engram/context.py` — activation-weighted budgeted context block, dedup, floor; CLI + web `/api/context`; RL touch+save inside
- [x] **P2 Cortex vectors** `engram/steering.py` — contrastive capture (mean-diff/pca), Mock/Transformers backends, **llama.cpp control-vector GGUF export** (`--control-vector` native), JSON sidecar
- [x] **P-GGUF .nengram shard** `engram/shard.py` — GGUF container: fingerprint + gzip engram index (1k≈25KB) + embedded cvec tensors + kNN refs; `export_cvec_from_shard` → native cvec GGUFs
- [x] **P3 kNN-LM** `engram/knnlm.py` — CSR token-mass datastore over engram embeddings, cosine² query, `p=(1−λ)p_model+λ·p_kNN`, entropy gate, `KnnDecoder` shim point, `.npz` persistence
- [x] **P4 Skill packs** `training/` — QA gen from engrams, **Gekhman filter** (fail-safe drops unknown-fact rows; refuses all-unknown packs), injectable LoRA/DoRA/QLoRA trainer + mock, `skill_pack.json` provenance, DARE/TIES/dare_ties composition (numpy)
- [x] **P5 Prompt distillation** `training/distill_prompt.py` — self-distillation loop (numpy surrogate + real torch backend, lazy), forward-KL-correct criterion, `.npz` soft prompt artifacts
- [x] **P6 Surgical edits (gated)** `training/edit_facts.py` — AlphaEdit-style null-space rank-one edit (verified: target hit exactly, preserved keys bit-identical), in-span refusal (relative threshold), fact ledger from brain.json, snapshot/rollback, eval harness, `allow_dangerous=True` gate
- [x] **P7 LLM enrichment** `engram/enrich.py` — A-MEM-style optional llm_fn keywords/entities/tags/gist, defensive parse, heuristic fallback, compiler hook (`enrich_fn`, cap)
- [x] **Tests** — `test_context` (4), `test_steering` (4), `test_shard` (3), `test_knnlm` (6), `test_training` (7), `test_distill` (3), `test_edit_facts` (6), `test_enrich` (5) — **suite 65 passed, 1 skipped**
- [x] **End-to-end proof** — real ingest corpus: build → context → cortex cvec GGUFs → shard → kNN blend → skill pack → distill → gated edit → RL cycle, all phases verified (`output/novium.nengram.gguf`, `output/cvecs/`, `output/skill_pack_demo/`, `output/soft_prompts/`)

## PENDING — To Reach 10/10
- [ ] **Video** GPU whisper (small/medium) + YouTube `youtube_loader.py` (yt-dlp) + chapter timestamps
- [ ] **Legacy Office** `.doc/.ppt` via `antiword`/`libreoffice` fallback (currently only docx/pptx)
- [ ] **OCR languages** — `ocr_langs` config currently `eng` only; add `fra+deu` etc via `pytesseract lang` param `loaders/image_loader.py:14`
- [ ] **HEIC** — needs `pillow-heif` plugin (image_loader already lists `.heic` but not tested)
- [ ] **Semantic chunk** embedding-aware (currently paragraph packing, not cosine) — add `sentence-transformers` splitter `chunker.py:177`
- [ ] **Cross-encoder rerank** — optional ST cross-encoder in `retrieval/hybrid.py` (lexical rerank only today)
- [ ] **Real-model cortex capture validation** — run `TransformersBackend` on a small HF model, A/B the exported cvec GGUFs in llama.cpp (P2 is mock-verified; torch path ready)
- [ ] **Runtime shim** — llama-cpp-python decode loop wiring `KnnDecoder` + cvec + context (all pieces exist; needs llama-cpp-python install)
- [x] **Security** web_drop hardened 2026-12-23 (pentest + fix): token auth (fail-closed) + Host allowlist (DNS-rebinding) + upload cap + traversal-safe paths + HTML escaping + security headers — evidence in `SECURITY_AUDIT.md`
- [ ] **Scale** chunking as map-reduce for 100k+ files (currently single-process loop `pipeline.py:256`)
- [ ] **CI** GitHub Actions for `tests/*` + cpp matrix (win/linux)
- [ ] **Symlink test** — automated test for loop protection `pipeline.py:36`
- [ ] **CSV** option `full_embeddings=False` flag to avoid large sidecar `exporter.py:38`
- [ ] **Docs** API docstrings + generated `docs/` via pdoc

## PENDING — Substrate-side agent-skill features (v1.2 candidates)
Full specs in `SUBSTRATE_ROADMAP.md` (from Novium-Agent-skill v1.1-b1 audit, commit a0b5584). Contract: `agent_bridge >=1.0`, backward-compatible packs only.
- [ ] **D5 Outcomes dashboard** — `novium-ks outcomes-agent` over `rewards.jsonl` (`agent_bridge/recall.py:69`) — S
- [ ] **D3 Temporal edges** — parse `status: superseded-by <id>` (`agent_bridge/ingest.py:38`) → pack `supersedes` field → retriever/scheduler filtering — M
- [ ] **D2 Core memory blocks** — `core_blocks.json` from compiler, always prepended by `recall.py:45`, ≤300 tokens — S-M
- [ ] **E1 Embedding routing** — `novium-ks route-agent`, `SKILL<TAB>CONFIDENCE` contract, golden-set parity — M
- [ ] **E2 Gray-zone LLM router** — local Qwen3-0.6B tier (measured ~40 tok/s CPU) + route cache — M (needs E1)

## NEXT STEPS (priority)
1. **Validate cortex vectors on a real model** — `pip install torch transformers`, run `TransformersBackend` capture on Qwen2.5-0.5B, A/B exported cvec GGUFs in llama.cpp
2. **Runtime shim** — `novium_runtime --model base.gguf --nengram domain.nengram.gguf` wiring KnnDecoder + context + cvec (all components tested, needs llama-cpp-python)
3. Add `rag_engine/loaders/youtube_loader.py` + `requirements.txt: youtube-dl`
4. Auto-run scheduler cycle in `skeleton/watch.py` after each build
5. CI `.github/workflows/test.yml` running `tests/*.py` on 3.11/3.13
6. Substrate-side agent-skill features (order D5→D3→D2→E1→E2) — specs in `SUBSTRATE_ROADMAP.md`

## HOW TO CONTRIBUTE
1. Pick a `PENDING` item, create branch `feat/<name>`
2. Add test in `tests/`, update `FEATURES.md` reference, run `python tests/test_pipeline.py`
3. Rebuild C++ if touching `cpp/` → `cpp/build.bat`
4. Update `TODO.md` checkbox + `manifest.json` expectation
