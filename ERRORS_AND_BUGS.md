# ERRORS & BUGS — Log & Fixes

All issues hit during v1→v3, fixes with file:line, and remaining known bugs.

> *(errors happen lah — at least they're documented now)*

<!-- if you found a bug that's not listed here, congrats, you found a new one -->

## FIXED

### 1. Hidden-path filtered workspace `..... to dataset`
- **Error**: `pipeline.py:51` `any(part.startswith("."))` treated workspace `..... to dataset` as hidden → `Discovered 0 files` `pipeline.py:111`
- **Fix**: `utils/helpers.py:43` `is_hidden_path()` allowlist workspace, checks `part[1].isalnum()` only for real hidden like `.git` — verified `pipeline.py:64`
- **Verify**: `ingest/hello.md` now discovered (5→7 files)

### 2. Incremental skip ignoring format change
- **Bug**: `pipeline.py:225` early-return if files unchanged even when `--format csv` → `json` requested; missing file not recreated
- **Fix**: store `output_formats` in `.rag_state.json` `pipeline.py:341`, compare `prev_formats` vs `cur_formats` + check expected `rag_dataset.{fmt}` exists `pipeline.py:224`
- **Verify**: `cli.py --format csv` → `md` → `json` each forced rebuild after state delete, now auto-detects

### 3. TF-IDF small corpus `max_df < min_df`
- **Error**: `embedder.py:35` `max_df 0.95` with `n=5` + `min_df 2` → `ValueError: max_df corresponds to < documents than min_df` → fell back to hash, dim 2 not 384
- **Fix**: adaptive `min_df=1 if n<10 else 2`, `max_df=1.0 if n<10 else 0.95` + retry `stop_words=None` `embedder.py:35`
- **Verify**: `tests/test_pipeline.py:24` now 384-dim, no hash fallback

### 4. Tiny filter dropped valid docs
- **Bug**: `pipeline.py:251` `len(t)<80` filtered `t.xlsx` (60 chars), `code.py` (24 chars) → `chunks 2` not 5
- **Fix**: `pipeline.py:262` keep if `doc_type in (code,xlsx,docx,pptx,book,photo)` and `len>=20` or `|`/` ``` ` present
- **Verify**: `test_pipeline.py` now 5 chunks

### 5. MinGW pyd DLL load failed
- **Error**: `ImportError: DLL load failed ... rag_engine_cpp` — missing `libwinpthread-1.dll` after `g++ -static-libgcc -static-libstdc++` build `cpp/build.bat:1`
- **Fix**: copy `libwinpthread-1.dll` from `BrechtSanders.WinLibs.../mingw64/bin` to `dataset/` root, rebuild with `-pthread`, import now `2.0.0-cpp16.1-parallel` `helpers.py:8`
- **Verify**: `python -c "import rag_engine_cpp; print(version)"` → `2.0.0-cpp16.1-parallel`

### 6. CLI Unicode crash
- **Error**: `cli.py:96` `print(f"→ {path}")` `cp1252` `UnicodeEncodeError: '\u2192'`
- **Fix**: `cli.py:60` use ASCII `->`

### 7. PDF empty on scanned docs
- **Bug**: `pdf_loader.py:29` `pypdf` returned `""` for scanned 1933-byte pdf
- **Fix**: `_ocr_fallback:64` via `fitz` pixmap 150dpi + `pytesseract` for first 3 pages if `len(full)<50`

### 8. Incremental state missing new files after symlink walk
- **Bug**: `pipeline.py:36` `p.rglob` followed symlinks, inode loop possible
- **Fix**: `pipeline.py:36` `os.walk` with `visited_inodes` set + `follow_symlinks=False` default `config.py:46`

### 9. CSV embeddings truncated
- **Bug**: `exporter.py:46` `;join` first 8 dims + `...` losing vector
- **Fix**: full JSON if `len(chunks)<2000` else preview + `.npy` sidecar `exporter.py:38`

### 10. Skeleton burst drops parallel builds
- **Bug**: `watch.py:138` `on_any_event` called `build()` per file → overlapping pipelines
- **Fix**: `watch.py:138` `pending set` + `threading.Lock` + delayed thread coalesce `watch.py:6`

## KNOWN / REMAINING (not yet fixed)
- **Legacy .doc/.ppt** — `docx_loader.py:6` / `pptx_loader.py:6` return `[]` for old binary formats; need `antiword`/`libreoffice --headless` fallback — tracked `TODO.md: Pending`
- **Video OOM** — `video_loader.py:16` `WhisperModel("tiny")` loads 150MB on each file; parallel loaders 4 could OOM on 4 videos — TODO cap `parallel_loaders 1` for video or lazy singleton
- **HEIC** — `image_loader.py:6` lists `.heic` but `pillow-heif` not in `requirements.txt:1` — will fallback to metadata only
- **Symlink test missing** — loop protection added but no automated test `tests/test_pipeline.py` — add `tmp symlink` case
- **Web no auth** — `web_drop.py:145` accepts any upload; no `max_upload_mb` limit — risk large file DoS
- **OCR lang** — `config.py:29` `ocr_langs="eng"` hardcode; `image_loader.py:14` calls `lang="eng"` not from config
- **FTS5** — `exporter.py:111` SQLite FTS5 creation fails if `db` already has FTS table without `DROP` — now handles but logs `debug`
- **C++ MSVC compat** — `rag_engine_cpp` built with MinGW 16.1 vs CPython MSVC 1944 may fail on other Python versions; CI should build per version
- **Errors file location** — `pipeline.py:186` writes `output/errors.json` but `drop_app.py:270` looks at `OUT/errors.json` only, not `output_file.parent` for custom path — partial fix done for `drop_app` but `web_drop` still not surfacing
- **CSV quote** — `exporter.py:42` `csv.QUOTE_MINIMAL` may break text with newlines on Excel — consider `QUOTE_ALL`

## HOW TO REPRODUCE & CHECK LOGS
```bat
python tests/test_pipeline.py   # should PASS all
python tests/test_exporters.py  # csv/json/md/jsonl
python tests/test_cpp.py        # 2.0.0-cpp16.1-parallel
python tests/test_benchmark.py  # clean 100x ~0.009s, cpp 100x ~0.004s
# check errors
cat output/errors.json           # per-file load warnings
cat output/manifest.json         # by_type, deduped, incremental
cat output/.rag_state.json       # files hashes + output_formats
```

## REPORTING
Open issue at `https://github.com/anomalyco/opencode` with `rag_engine` label, include `errors.json` snippet + `manifest.json` + OS (`win32`/`mingw64`), or run `python cli.py --dry-run --log DEBUG` for discovery-only log.

## EXIT / ERROR CODES

Defined in `rag_engine/errors.py`; CLI prints `error[DC-E00n] ...` to stderr.

| Code | Tag | Meaning |
|---|---|---|
| 0 | DC-E000 | success |
| 2 | DC-E002 | usage / input error (bad args, missing input paths or URL file) |
| 3 | DC-E003 | configuration error (missing/invalid config file or values) |
| 4 | DC-E004 | nothing to process (no files/URLs found, zero documents loaded) |
| 5 | DC-E005 | processing failure (pipeline, loaders, chunking, embedding) |
| 6 | DC-E006 | output / export failure (cannot write dataset/manifest) |
| 7 | DC-E007 | dependency failure (missing optional package / native accelerator) |
| 8 | DC-E008 | interrupted (Ctrl+C) |

argparse usage errors also exit 2, matching DC-E002. Unexpected exceptions are mapped by `code_for_exception()` (FileNotFoundError->2, PermissionError/OSError->6, ImportError->7, ValueError->3, else 5).
