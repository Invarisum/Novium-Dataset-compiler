# FEATURES — Universal RAG Dataset Engine v4 (P1–P7 complete)

Comprehensive feature list with file references (`path:line`).

## 1. Multi-Format Ingestion
| Input | Extensions | Loader | Details |
|---|---|---|---|
| Notes | `.txt .md .markdown .rst .log .csv .json .yaml` | `rag_engine/loaders/text_loader.py:6` | UTF-8 → chardet → latin-1 fallback, `clean_text`, structured hint for json/yaml |
| PDF | `.pdf` | `rag_engine/loaders/pdf_loader.py:6` | pymupdf `fitz` first (fast), pypdf fallback, decrypt handling, 3-page OCR fallback via pytesseract if <50 chars, per-page `pages[]` |
| DOCX | `.docx .doc` | `rag_engine/loaders/docx_loader.py:6` | paragraphs + tables + header/footer, `docx.Document` core_properties title |
| PPTX | `.pptx .ppt` | `rag_engine/loaders/pptx_loader.py:6` | slides + tables + notes_slide, `[Slide N]` prefix, hidden-slide tolerant |
| XLSX | `.xlsx .xls .csv` | `rag_engine/loaders/xlsx_loader.py:6` | openpyxl `data_only+read_only`, sheet limit 20, row limit 500, CSV sniff delimiter `,;\t|`, `## Sheet: name (rows)` |
| Photos | `.png .jpg .jpeg .webp .bmp .tiff .gif .heic` | `rag_engine/loaders/image_loader.py:6` | PIL + pytesseract (upscale <800px, grayscale), EXIF via `ExifTags`, fallback metadata `size/mode/format` |
| Code | `.py .js .ts .jsx .tsx .java .cpp .c .go .rs ...` | `rag_engine/loaders/code_loader.py:6` | `LANG_MAP` 25 langs, `.gitignore` dirs `code_loader.py:12`, minified skip (`avg line >800`), header with imports, fenced ```lang |
| Video/Audio | `.mp4 .mkv .avi .mov .webm .mp3 .wav .m4a .flac` | `rag_engine/loaders/video_loader.py:6` | ffprobe duration/bitrate, `faster_whisper` tiny `vad_filter`, language prob |
| Books | `.epub .mobi .azw` | `rag_engine/loaders/epub_loader.py:6` | ebooklib ITEM_DOCUMENT, zip fallback, 800k truncate |
| Links | `http(s)://` | `rag_engine/loaders/url_loader.py:6` | requests retry 3, lxml/BS4 article/main/body priority, p fallback, link harvest 10, truncated 80k |

All loaders inherit `rag_engine/loaders/base.py:12` `BaseLoader` + `LoaderRegistry:19`.

## 2. Discovery & Filtering
- `rag_engine/pipeline.py:36` `discover_files()` — `os.walk` symlink-safe (`visited_inodes`, `follow_symlinks=False`), ignore patterns `.ragignore`+`.gitignore` via `utils/helpers.py:54`, hidden-path allowlist for workspace `..... to dataset`, size> `max_file_mb` skip, ext filter, dedupe by `resolve()`.
- `utils/helpers.py:69` `should_ignore()` fnmatch.

## 3. Chunking
`rag_engine/chunking/chunker.py:7` `Chunker` — 3 modes:
- **recursive** (default, C++ `chunk_recursive:139` if not table-heavy): hierarchical `\n\n→\n→. → `, word-boundary overlap, table-aware `split_tables:37`, dedup tiny merge.
- **token** `chunker.py:130` — 1 token≈4 chars, C++ `chunk_token_cpp` fast path, else sentence `(?<=[.!?])\s+` packing.
- **semantic** `chunker.py:177` — paragraph `\n\n` packing + overlap.
- Code-aware `split_preserving_code:26` keeps ``` fences whole or line-split with header carry.
- C++ auto-fallback via `helpers.py:58` `chunk_with_cpp()`.

## 4. Embeddings
`rag_engine/embeddings/embedder.py:1` — `tfidf` (default 384-dim, `n-gram 1-2`, `max_df 1.0` if n<10 else 0.95, pad to `TARGET_DIM:5`), **local neural aliases** `bge` → `BAAI/bge-small-en-v1.5` + query prefix "Represent this sentence…", `minilm` → `all-MiniLM-L6-v2` (`ST_ALIASES:8`, `embed_query()` applies the prefix for query-side), `sentence-transformers` batch 64, `openai` batch 100, `none`, disk cache `.emb_cache.json` LRU 10k, `hash_embed` fallback, ST-tolerant of list/array returns `embedder.py:115`.

## 5. Deduplication & Quality
- `pipeline.py:193` `dedup_chunks()` content_hash via C++ `helpers.py:16` (16-hex SHA256)
- Tiny filter `pipeline.py:262` keeps code/xlsx/docx/pptx/photo if ≥20 chars

## 6. C++ Acceleration
`cpp/rag_engine_cpp.cpp:1` (MinGW g++16.1 + pybind11 v3.1): `clean_text`, `file_hash`/`content_hash`/`sha256`, `chunk_recursive`, `chunk_token`, `batch_file_hash` (parallel threads), `batch_clean`, `dedup_indices`, `estimate_tokens`. Imported in `helpers.py:8` with `cpp_available()` fallback. Build `cpp/build.bat:1` → `rag_engine_cpp.cp313-win_amd64.pyd` + `libwinpthread-1.dll`. v2 `2.0.0-cpp16.1-parallel`.

## 7. Export — Choose Your File
`rag_engine/vectorstore/exporter.py:1` — all atomic `.tmp` replace:
- **jsonl** `export_jsonl:7` + `qa` flags
- **json** `export_json:21` schema-validated array
- **csv** `export_csv:38` `id,text,source,doc_type,title,chunk_index,metadata,char_len,est_tokens,embedding` (full JSON if <2000 rows else preview + `.npy` sidecar)
- **md** `export_md:57` summary table, per-file stats, TOC anchors, page/token meta, 4000-char truncate
- **parquet** `export_hf_parquet:92` pyarrow, **chroma** `export_chroma:118` persistent, **sqlite** `export_sqlite:147` + FTS5, **bm25** jsonl
- **faiss** `export_faiss:209` — ANN index, L2-normalized IP = cosine, `IndexFlatIP` exact <20k rows else `IndexIVFFlat` (nlist=4√n, nprobe≤16), + `.faiss.meta.jsonl` row→chunk sidecar; graceful skip if faiss-cpu missing

## 7b. Engram Compiler (agent memory)
`rag_engine/engram/compiler.py:1` `EngramCompiler.compile()` — chunks (+embeddings) → **engram_pack.jsonl** + **brain.json**:
- **Type classification** `_classify:63` — code/code-fence → `procedural`, video/photo/timestamped → `episodic`, else `semantic`
- **Keywords** `_keywords:50` — tf×idf top-8, ubiquitous terms dropped; **Entities** `_entities:70` — multi-word names (article-stripped: "The Novium SDK" → "Novium SDK"), ACRONYMS, snake_case, camelCase, emails, cap 12
- **Importance** `_importance:83` — 0.22·token-density + 0.18·length + 0.15·structure (heading/table/code/list) + 0.20·keyword rarity + 0.15·doc-type prior + 0.15 first-chunk bonus, clamp 0.05–1.0
- **Consolidation** `_consolidate:110` — embedding cosine ≥0.82 greedy clusters (numpy matmul), keyword-Jaccard ≥0.60 fallback; merged engram takes best text, strength 0.5+0.12·(members−1), importance max+0.05·(members−1), mean embedding, sources cap 12
- **Associations** `_associations:170` — semantic (top-k cosine ≥0.35 / keyword-Jaccard ≥0.25), entity (shared-entity Jaccard ×0.8), sequence (adjacent chunk_index same source, 0.5); edge-deduped, cap `engram_assoc_k` (8) per engram, kinds pipe-joined
- **IDs** — `eng-` + content_hash; identical content merges sources and bumps strength
- **brain.json** `_brain:216` — concept nodes (shared entities ≥2 mentions + kw: topics, cap 200), co-occurrence edges (cap 500), greedy topic clusters (Jaccard ≥0.35, cap 24) with summaries, monthly timeline; stats block
- Pack/brain writes atomic; manifest gains `engrams` count `pipeline.py:376`

## 7c. Engram Retriever (recall)
`rag_engine/engram/retriever.py:1` `EngramRetriever`:
- **Activation** — `0.60·relevance(BM25 over text+2×keywords+2×entities, normalized) + 0.25·importance + 0.15·recency`; recency = `0.5^(age_days/engram_decay_days)` from last_accessed→created_at
- **Association spread** — one hop: `+0.25·Σ(neighbor_weight·neighbor_activation)`, pool members only
- **touch()** — access_count++, last_accessed=now on returned hits; `save()` persists atomically; `neighbors(id)`, `stats()`
- `search.py:1` auto-uses engram recall when `output/engram_pack.jsonl` exists, decay read from manifest

## 7d. Hybrid Retrieval
`rag_engine/retrieval/hybrid.py:1` `HybridSearcher`:
- **BM25** `BM25:20` — Okapi k1=1.5 b=0.75, inverted index, pure Python; `tokenize()` strips stopwords
- **Vector leg** — cosine vs L2-normalized record embeddings via optional `query_embed_fn` (use `Embedder.embed_query` for BGE)
- **RRF fusion** `rrf_fuse:64` — `Σ w/(60+rank)`, BM25 w=1.0, vector w=1.2
- **Rerank** — +0.05·query-token coverage, +0.10 exact-phrase bonus (`search:118`)
- Constructors: `from_jsonl`, `from_engram_pack`; reports `score/bm25/vector_sim` per hit

## 7f. Engram-in-Context (P1)
`rag_engine/engram/context.py:1` — recall → budgeted system-prompt block:
- activation-ordered, near-duplicate collapse (`content_hash`), per-engram char cap (900), global token budget (`estimate_tokens`, C++ path), activation floor 0.05
- `context_for_query(pack, q)` = one-call recall→context with `touch+save` (RL reward persists)
- CLI `python -m rag_engine.engram.context <pack> "<query>"`; web `/api/context?q=` endpoint

## 7g. Cortex Vectors — steering from memory (P2)
`rag_engine/engram/steering.py:1` — brain concepts → control vectors:
- **Prompt pairs** `build_prompt_pairs` — + = engrams about the concept, − = unrelated (shared-token negatives filtered)
- **Backends** — `MockBackend` (deterministic hash activations, tests) / `TransformersBackend` (real mean-pooled hidden states, lazy torch)
- **Reduction** — `mean-diff` (ActAdd-style) or `pca` (repeng-style); unit-normalized per layer, runtime applies scale
- **Export** — llama.cpp-native control-vector GGUF per concept (`arch=controlvector`, `direction.N` F32, `controlvector.model_hint`) via `gguf` writer; JSON sidecar `cortex_vectors.json`
- `compile_cortex(pack, brain, out)` one-call; cvec files stack at runtime: `--control-vector a.gguf --control-vector-scaled b.gguf:0.6`

## 7h. The .nengram shard (P-GGUF)
`rag_engine/engram/shard.py:1` — GGUF container (`arch=novium.nengram`), SSD-first immutable artifact:
- metadata: schema `novium.nengram.v0`, built_at, **base-model fingerprint** (family/n_embd/n_layer/capture_layers/tokenizer_hash), RL state totals, brain stats, kNN refs
- engram index: gzip-compressed compact JSON records (id/scores/RL/sources/associations; text opt-in) — 1k engrams ≈ 25 KB
- embedded control vectors (`direction.{concept}.{L}` tensors) → `export_cvec_from_shard` writes llama.cpp-loadable cvec GGUFs
- `build_shard` / `read_shard` / `fingerprint_dict`; RAM/VRAM tiering = page cache + LRU by the consumer

## 7i. kNN-LM over the engram pack (P3)
`rag_engine/engram/knnlm.py:1` — the decode-time "dataset-as-weights" leg:
- `KNNDatastore` — normalized engram embeddings as keys + CSR sparse token mass (`TokenVocab`); `.npz` persistence, `build_store_from_pack` helper
- `query(qvec)` → top-k cosine²-weighted token distribution; `blend_probs/blend_logits` — `p = (1−λ)p_model + λ·p_kNN`
- `EntropyGate` — retrieve only when base-model top-prob < τ (SSD round-trips rare); `KnnDecoder.step()` = llama-cpp-python / proxy integration point
- limits per research: strongest on factual/verbatim domains (code/docs/tables)

## 7j. Engram Scheduler (decay + RL reinforcement)
`rag_engine/engram/scheduler.py:1` `EngramScheduler` — memory-as-policy loop over a compiled pack:
- **Decay** `decay()` — `strength *= 0.5^(age/half_life)` from `last_accessed`→`created_at`, no floor (must be able to sink below the prune threshold); importance fades `imp_decay_ratio` (4x) slower
- **Reinforce (RL)** `reinforce()` — recall activation = reward R; delta rule `s ← s + α(R − s)` (`learn_rate` α=0.15) + reward EMA `r_ema` per engram; rewards come from `EngramRetriever.recall()`'s `last_activation` marks (`retriever.py:touch`) or explicit `[(id, activation)]` events
- **Prune** `prune()` — engrams under `floor` (0.05) move to `engram_pruned.jsonl` (archive, reversible); `restore(ids)` reinstates with +0.10 rehearsal bonus
- **Cycle** `cycle()` — decay → reinforce → prune → atomic save + `engram_schedule_report.json`; CLI: `python -m rag_engine.engram.scheduler output [--decay-days 30] [--no-prune] [--restore]`
- `run_cycle()` one-liner; wired into drop_app "⏳ Decay cycle" button; LSM-style lifecycle: reinforced engrams = hot tier, compaction into immutable SSD shards

## 7l. Binary engram pack — `.bpack` custom format (large-scale)
`rag_engine/engram/binary_pack.py:1` — the ~1M-engrams-per-GB storage format:
- **Layout**: 96 B header (magic `NBPK`, version, flags, fingerprint dims, 8× section offset/len) + 56 B fixed-stride records + text blob + JSON-lines meta blob (optional gzip) + embeddings section — all mmap-able
- **Embed modes**: `fp16` (2 B/dim), `int8` (1 B/dim + per-row fp16 scale, cos≈1.0), `none` (kNN store owns vectors)
- **Measured**: 1,220 B/engram fp16 (2.12× smaller than jsonl), 838 B int8, 452 B no-emb; **50k streaming write = 56.3 MB → 1 GB holds ~953k engrams**; meta gzip 3.2×
- **Streaming writer** — converts multi-GB jsonl without holding it in RAM (only the 56 B/engram record array buffers); `convert_jsonl_to_binary` / `convert_binary_to_jsonl`
- **Reader** `BinaryPack` — lazy text/meta decode, zero-copy embedding views, context manager; non-16-hex ids round-trip via meta JSON
- **Wiring**: `EngramRetriever` auto-detects `NBPK` magic; `find_pack()` discovers jsonl-or-bpack (registry/search/UIs); `compile_engram(pack_format="binary", pack_embed_mode=...)`; CLI `--pack-format binary --pack-embed-mode int8|fp16|none`

## 7k. All Kinds of RAG — strategy registry (v5)
`rag_engine/retrieval/strategies.py:1` `RagRegistry` — every RAG variant + engram as one selectable strategy:
- **Corpus**: `bm25`, `naive_vector` (TF-IDF cosine), `hybrid` (RRF, auto TF-IDF vector leg), `rag_fusion` (query variants → RRF; optional llm_fn), `hyde` (hypothetical answer, deterministic pseudo-doc fallback), `decompose` (multi-part split → RRF), `parent_child` (small-to-big), `compression` (sentence extraction — smallest context bill), `graph_rag` (brain.json concept expansion), `hipporag` (Personalized PageRank `_personalized_pagerank` over the entity/keyword-engram tripartite `MemoryGraph`), `ensemble` (weighted normalized legs)
- **Memory**: `engram` (recall), `engram_rag` (memory+corpus RRF)
- **Router**: `adaptive` — signal-based cheapest-strategy picker (procedural→memory, multi-part→decompose, factoid→compression, default hybrid)
- **Resource modes** `tiny|low|balanced|full` (k, TF-IDF features, graph hops, fusion variants, rerank) + `ResourceProfile` per strategy (ram class, extra index, LLM calls)
- **Bench** `bench()` — latency / peak RAM (tracemalloc) / context-token bill per strategy; CLI `python -m rag_engine.retrieval.strategies output --bench`; evidence: engram 0.23 ms / 0.002 MB / 46 ctx tokens
- Graceful degradation: strategies activate only when their artifacts exist (`available()`); `search.py --strategy <name>` picker
- `MemoryGraph` node-term fallback: navigable even when brain.json has no repeated concepts

## 8. Pipeline Orchestration
`rag_engine/pipeline.py:23` `RAGPipeline` — `discover → load_documents (ThreadPool 4)` + `load_urls` → `chunk` → `embed` → `export` → manifest `pipeline.py:316` (`files_discovered/documents/chunks/by_type/avg_chunk_chars/est_tokens`) + incremental state `.rag_state.json` (files+output_formats) `pipeline.py:338`, supports `dry_run` `config.py:46` and `output_file` exact path `pipeline.py:288`.

## 9. Skeleton Drop Zone (No CLI)
` skeleton/README.md:1`
- `skeleton/watch.py:1` — poll/watchdog instant, `DEBOUNCE 1.5s`, burst queue `pending set` + `threading`, file-settle check, links.txt.
- `skeleton/drop_app.py:32` — Tkinter 6 zones (videos/photos/documents/books/notes/code), drag via `tkinterdnd2` else browse, `auto_category()`, `Save as…` file picker, Output `jsonl/json/csv/md/engram`, Embedding `tfidf/bge/minilm/st/openai/none`, C++ badge, error toast from `errors.json`; **Search** = engram recall (pack) or hybrid search (jsonl) with touch+save (RL loop); **🧠 Brain** viewer (concepts/edges/topics/timeline); **⏳ Decay cycle** runs the scheduler and shows the report.
- `skeleton/web_drop.py:14` — http.server `HTML` drag, **streaming multipart parser** (`parse_multipart`, cgi-free — `cgi` was removed in Python 3.13) → `DROP/sub`, `/dataset`, `/file`, `/view`, `/search` + `/api/search` + `/api/recall` (engram, touch+save), **`/brain`** page (stats/concepts/edges/topics/timeline), build `fmt` chooser incl. `engram`, cp1252-safe console banner.

## 10. CLI
`cli.py:1` — `argparse` with `--input/-i`, `--urls`, `--url-file`, `--output/-o` (dir or `my.csv`), `--format/--formats csv/json/md/jsonl/engram/faiss`, `--chunk-size/--overlap`, `--chunk-mode`, `--embedding tfidf/bge/minilm/sentence-transformers/openai/none`, `--no-ocr`, `--no-consolidate` (engram), `--transcribe`, `--config json/yaml`, `--incremental`, `--no-dedup`, `--log`, `--cpp` force. Infers `format` from `output` suffix.

## 11. Config
`rag_engine/config.py:5` `PipelineConfig` validate: chunk_size>100, overlap<size, chunk_mode 3 options, embedding 6 options (incl. bge/minilm), `output_formats` allowlist 12 (incl. `engram`, `faiss`), `output_file` suffix check, `dry_run`, `follow_symlinks`; engram knobs `engram_consolidate`, `engram_assoc_k`, `engram_decay_days` `config.py:21`.

## 12. Testing & Helpers
- `tests/test_pipeline.py:1` ingest 5, incremental, dedup
- `tests/test_exporters.py:1` csv/json/md/jsonl
- `tests/test_cpp.py:1` cpp funcs + helpers
- `tests/test_benchmark.py:1` clean/chunk bench
- `tests/test_engram.py:1` pack+brain structure, types, consolidation, recall, associations
- `tests/test_hybrid.py:1` tokenize, BM25, hybrid+RRF fusion, rerank, jsonl roundtrip
- `tests/test_scheduler.py:1` decay half-life, delta-rule reinforcement, RL loop via recall, prune/restore, cycle report
- `tests/test_context.py:1` P1 context ordering/budget/dedup/floor + RL save
- `tests/test_steering.py:1` P2 prompt pairs, capture separation, cvec GGUF roundtrip
- `tests/test_shard.py:1` P-GGUF shard roundtrip, cvec extraction, size sanity
- `tests/test_knnlm.py:1` P3 datastore, query, blend argmax flip, gate+decoder, save/load
- `tests/test_training.py:1` P4 QA gen, Gekhman filter, DARE/TIES math, mock-trainer skill pack
- `tests/test_distill.py:1` P5 surrogate distillation convergence + artifacts
- `tests/test_edit_facts.py:1` P6 nullspace edit math, refusals, guardrails, snapshot/rollback
- `tests/test_enrich.py:1` P7 LLM enrichment merge/failure-tolerance/compiler hook
- `tests/test_faiss_export.py:1` faiss index write + query (skip if faiss missing)
- `tests/test_embedder_aliases.py:1` bge/minilm routing + query prefix (mocked ST), tfidf fallback
- `utils/helpers.py:1` `file_hash`, `content_hash`, `clean_text` (C++ first), `estimate_tokens`, `is_hidden_path`, load_ignore.

## 12b. Training & Small-Weights (P4–P7)
`rag_engine/training/` — the weight side of the plan (`SMALL_WEIGHTS_RESEARCH.md` §8):
- **QA generation** `training/qa.py:1` — engram → SFT rows (`question/answer/known_required`), fact vs behavior kinds; `build_qa_dataset(pack, out)`
- **Gekhman filter** `train_lora.py:gekhman_filter` — drops fact rows the base model doesn't know (`probe_fn`); **no probe = drop all fact rows** (fail-safe, arXiv:2405.05904 — training on unknown facts teaches hallucination)
- **Skill packs** `train_lora.py:LoRATrainConfig/train_skill_pack` — LoRA/DoRA/QLoRA via injectable trainer (`TransformersTrainer` lazy peft/transformers; `MockTrainer` for tests); writes `skill_pack.json` (id/fingerprint/provenance) + `convert_lora_to_gguf.py` hint for runtime `--lora`
- **Composition** `training/merging.py:1` — pure-numpy `dare` (drop+rescale), `ties` (trim+sign-elect+merge), `dare_ties` (mergekit-style), `task_vector_add`
- **Prompt distillation** `training/distill_prompt.py:1` — self-distill engram recall into soft prompts (`LinearSurrogateBackend` numpy reference loop + `TorchDistillBackend` real KL distillation, lazy); artifacts `soft_prompts/<domain>.npz`
- **Surgical edits** `training/edit_facts.py:1` — EXPERIMENTAL/gated: AlphaEdit-style null-space rank-one edit `Δ=(v−Wk)(Pk)ᵀ/(kᵀPk)` (target hit exactly, preserved keys untouched), fact ledger from brain.json, `snapshot/rollback`, `eval_edit` harness, `edit_with_guardrails(allow_dangerous=True)` required
- **Enrichment** `engram/enrich.py:1` — A-MEM-style optional `llm_fn` pass (keywords/entities/tags/gist), defensive JSON parse, per-engram fallback, `enrich_max` cap; wired into `compile_engram(enrich_fn=...)`

## 12c. Knowledge-Equivalence Eval
`rag_engine/evaluation/knowledge_eval.py:1` — measures the project goal ("small model + substrate ≈ bigger model") instead of asserting it:
- **QA set** built from engram-pack fact rows (`build_eval_questions` via `training/qa.py`)
- **Three conditions**: bare model vs model+substrate context vs (optional) bare big model; context via any registry strategy (default `compression`, smallest bill)
- **Grading**: deterministic lexical token-F1 (`_grade_lexical`, pass τ=0.35) or injected judge
- **Report**: bare/substrate accuracy, `knowledge_lift` on contextual questions, avg context tokens; `compare_models` parity verdict (±10 pts = equivalent)
- CLI: `python -m rag_engine.evaluation.knowledge_eval output --model tiny.gguf [--big 7b.gguf]`; real generation via lazy llama-cpp-python (`LlamaCppBackend`), mock-injectable for tests
- Evidence: mock-model proof **bare 0.0 → substrate 1.0 (lift 1.0) at 71 context tokens**; capacity grounding in `SMALL_WEIGHTS_RESEARCH.md` §12 (2 bits/param law: 0.6B ≈ 150 MB, 3B ≈ 750 MB, 7B ≈ 1.75 GB knowledge capacity)

## 13. Requirements
`requirements.txt:1` core: pypdf, python-docx, python-pptx, openpyxl, bs4, requests, pillow, lxml, tqdm, numpy, sklearn; optional: pymupdf, pytesseract, sentence-transformers, chromadb, pyarrow, faster-whisper, ebooklib, watchdog, tkinterdnd2, openai.

