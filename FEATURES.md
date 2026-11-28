# FEATURES — Universal RAG Dataset Engine v3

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
`rag_engine/embeddings/embedder.py:1` — `tfidf` (default 384-dim, `n-gram 1-2`, `max_df 1.0` if n<10 else 0.95, pad to `TARGET_DIM:5`), `sentence-transformers` batch 64, `openai` batch 100, `none`, disk cache `.emb_cache.json` LRU 10k, `hash_embed` fallback.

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

## 8. Pipeline Orchestration
`rag_engine/pipeline.py:23` `RAGPipeline` — `discover → load_documents (ThreadPool 4)` + `load_urls` → `chunk` → `embed` → `export` → manifest `pipeline.py:316` (`files_discovered/documents/chunks/by_type/avg_chunk_chars/est_tokens`) + incremental state `.rag_state.json` (files+output_formats) `pipeline.py:338`, supports `dry_run` `config.py:46` and `output_file` exact path `pipeline.py:288`.

## 9. Skeleton Drop Zone (No CLI)
` skeleton/README.md:1`
- `skeleton/watch.py:1` — poll/watchdog instant, `DEBOUNCE 1.5s`, burst queue `pending set` + `threading`, file-settle check, links.txt.
- `skeleton/drop_app.py:32` — Tkinter 6 zones (videos/photos/documents/books/notes/code), drag via `tkinterdnd2` else browse, `auto_category()`, `Save as…` file picker `drop_app.py:119`, Output `jsonl/json/csv/md`, C++ badge, error toast from `errors.json`.
- `skeleton/web_drop.py:14` — http.server `HTML` drag, streaming `cgi.FieldStorage` → `DROP/sub`, `/dataset` list, `/file`, `/view`, `/search` + `/api/search`, build `fmt` chooser, status badge.

## 10. CLI
`cli.py:1` — `argparse` with `--input/-i`, `--urls`, `--url-file`, `--output/-o` (dir or `my.csv`), `--format/--formats csv/json/md/jsonl`, `--chunk-size/--overlap`, `--chunk-mode`, `--embedding`, `--no-ocr`, `--transcribe`, `--config json/yaml`, `--incremental`, `--no-dedup`, `--log`, `--cpp` force. Infers `format` from `output` suffix.

## 11. Config
`rag_engine/config.py:5` `PipelineConfig` validate: chunk_size>100, overlap<size, chunk_mode 3 options, embedding 4 options, `output_formats` allowlist 10, `output_file` suffix check, `dry_run`, `follow_symlinks`.

## 12. Testing & Helpers
- `tests/test_pipeline.py:1` ingest 5, incremental, dedup
- `tests/test_exporters.py:1` csv/json/md/jsonl
- `tests/test_cpp.py:1` cpp funcs + helpers
- `tests/test_benchmark.py:1` clean/chunk bench
- `utils/helpers.py:1` `file_hash`, `content_hash`, `clean_text` (C++ first), `estimate_tokens`, `is_hidden_path`, load_ignore.

## 13. Requirements
`requirements.txt:1` core: pypdf, python-docx, python-pptx, openpyxl, bs4, requests, pillow, lxml, tqdm, numpy, sklearn; optional: pymupdf, pytesseract, sentence-transformers, chromadb, pyarrow, faster-whisper, ebooklib, watchdog, tkinterdnd2, openai.

