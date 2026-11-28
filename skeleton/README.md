# Skeleton - Drop Zone for RAG Dataset

No CLI needed. Just **drag & drop**.

## Layout
```
skeleton/
  01_drop_here/          <-- DROP EVERYTHING HERE (or subfolders)
    videos/              -> mp4, mkv, mov, mp3, wav
    photos/              -> jpg, png, webp, tiff
    documents/           -> pdf, docx, pptx, xlsx, csv
    books/               -> epub, mobi
    notes/               -> md, txt
    code/                -> py, js, ts, java, cpp, etc
    links.txt            -> one URL per line (auto-fetched)
  02_processing/         (temp, auto-cleaned)
  03_dataset/            <-- YOUR RAG DATASET APPEARS HERE
    rag_dataset.jsonl
    rag_dataset.parquet
    chroma_db/
    manifest.json
```

## 3 Ways to Use (pick one)

### A) Folder Watch (easiest - no UI)
```bat
# double-click:
watch.bat
# or
python watch.py
```
Now **drop any file** into `01_drop_here/` (or subfolders) → it auto-builds `03_dataset/` in ~2s. Keeps watching.

### B) Desktop App (drag & drop window)
```bat
python drop_app.py
```
Window with 6 big buttons: Videos | Photos | Documents | Books | Notes | Code  
- Drag files onto a button  OR  click to browse  
- Paste URLs in the bottom box  
- Hit **Build Dataset** → progress bar → preview

Uses only built-in `tkinter` (no install). On Windows: try `pip install tkinterdnd2` for true drag-and-drop.

### C) Web Drop (browser)
```bat
python web_drop.py
# opens http://localhost:8000
```
Drag files into browser, see live preview + download JSONL.

---

## What happens when you drop?
1. File → correct loader (pdf→pypdf/pymupdf, docx→python-docx, pptx, xlsx, photo→Pillow+OCR, code→fenced, video→ffprobe+optional faster-whisper, link→BeautifulSoup)
2. Chunked (800 chars, 150 overlap, code-block aware)
3. Embedded (tfidf by default → 384-dim, or sentence-transformers/openai if configured)
4. Exported to `03_dataset/rag_dataset.jsonl` (HF-ready, Chroma-ready)

Incremental: files hashed (SHA256), unchanged files skipped on rebuild.

## Tips
- **Photos/Videos**: install `tesseract-ocr` + `ffmpeg` + `pip install pytesseract faster-whisper` for best results; otherwise metadata still indexed.
- **Books**: `.epub` works out-of-box.
- **Large drops**: drop 100s of files at once - watcher batches them.
- **Links**: add to `01_drop_here/links.txt` (one per line) or paste in app.
