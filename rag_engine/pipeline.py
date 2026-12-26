import pathlib, os, json, time, logging, hashlib, concurrent.futures
from typing import List, Dict, Tuple
from tqdm import tqdm
from .config import PipelineConfig
from .loaders.base import Document, LoaderRegistry
from .loaders.text_loader import TextLoader
from .loaders.pdf_loader import PdfLoader
from .loaders.docx_loader import DocxLoader
from .loaders.pptx_loader import PptxLoader
from .loaders.xlsx_loader import XlsxLoader
from .loaders.image_loader import ImageLoader
from .loaders.code_loader import CodeLoader
from .loaders.video_loader import VideoLoader
from .loaders.epub_loader import EpubLoader
from .loaders.url_loader import UrlLoader
from .loaders.transcript_loader import TranscriptLoader
from .loaders.youtube_loader import YouTubeLoader, is_youtube
from .chunking.chunker import Chunker
from .embeddings.embedder import Embedder
from .vectorstore.exporter import export_jsonl, export_hf_parquet, export_chroma
from .utils.helpers import file_hash, content_hash, is_hidden_path, load_ignore_patterns, should_ignore, setup_logging, now_iso

logger = logging.getLogger("rag_engine")

class RAGPipeline:
    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config
        setup_logging(config.log_level)
        self.registry = LoaderRegistry()
        for loader in [TextLoader(), PdfLoader(), DocxLoader(), PptxLoader(), XlsxLoader(), ImageLoader(langs=config.ocr_langs), CodeLoader(), VideoLoader(), EpubLoader(), TranscriptLoader()]:
            self.registry.register(loader)
        self.url_loader = UrlLoader()
        self.chunker = Chunker(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap, respect_code=config.respect_code_blocks, mode=config.chunk_mode, min_chunk_chars=config.min_chunk_chars)
        self.embedder = Embedder(model=config.embedding_model, model_name=config.embedding_model_name, openai_model=config.openai_model, batch_size=config.embedding_batch, cache=config.embedding_cache)

    # ---------- discovery ----------
    def discover_files(self) -> List[pathlib.Path]:
        files=[]
        roots=set()
        visited_inodes=set()
        for p in self.config.input_paths:
            p = pathlib.Path(p)
            if p.is_file():
                # symlink check
                if p.is_symlink() and not self.config.follow_symlinks:
                    logger.debug(f"[skip symlink file] {p}")
                    continue
                files.append(p)
            elif p.is_dir():
                roots.add(p.resolve())
                if self.config.recursive:
                    exts = self.registry.supported_extensions()
                    # use os.walk with symlink protection
                    for root, dirs, filenames in os.walk(p, followlinks=self.config.follow_symlinks):
                        # prune hidden/symlink dirs
                        dirs[:] = [d for d in dirs if not (d.startswith(".") and d not in (".",".."))]
                        # inode loop protection
                        try:
                            st = os.stat(root)
                            inode=(st.st_dev, st.st_ino)
                            if inode in visited_inodes:
                                dirs[:]=[]
                                continue
                            visited_inodes.add(inode)
                        except: pass
                        for fn in filenames:
                            fp = pathlib.Path(root)/fn
                            if fp.is_symlink() and not self.config.follow_symlinks:
                                continue
                            if fp.suffix.lower() in exts:
                                files.append(fp)
                else:
                    for x in p.iterdir():
                        if x.is_file():
                            if x.is_symlink() and not self.config.follow_symlinks:
                                continue
                            files.append(x)
            else:
                import glob
                files.extend([pathlib.Path(x) for x in glob.glob(str(p), recursive=True) if pathlib.Path(x).is_file()])
        # collect ignore patterns from roots
        patterns = list(self.config.ignore_patterns)
        for r in roots:
            patterns.extend(load_ignore_patterns(r))
        # also patterns from config
        filtered=[]
        seen_roots = list(roots) or [pathlib.Path.cwd()]
        for f in files:
            if self.config.exclude_hidden and is_hidden_path(f):
                continue
            # ignore patterns
            ignored=False
            for root in seen_roots:
                if should_ignore(f, patterns, root):
                    ignored=True; break
            if ignored:
                logger.debug(f"[ignore] {f}")
                continue
            try:
                if f.stat().st_size > self.config.max_file_mb*1024*1024:
                    logger.warning(f"[skip] {f} > {self.config.max_file_mb}MB")
                    continue
                if f.stat().st_size == 0:
                    continue
            except: pass
            if self.config.allowed_extensions and f.suffix.lower() not in self.config.allowed_extensions:
                continue
            filtered.append(f)
        # dedupe
        seen=set(); uniq=[]
        for f in filtered:
            r=str(f.resolve())
            if r not in seen:
                seen.add(r); uniq.append(f)
        logger.info(f"Discovered {len(uniq)} files (from {len(files)} raw, ignore={len(files)-len(filtered)})")
        return sorted(uniq)

    # ---------- incremental state ----------
    def _state_path(self) -> pathlib.Path:
        if self.config.state_path:
            return pathlib.Path(self.config.state_path)
        return pathlib.Path(self.config.output_dir) / ".rag_state.json"

    def _load_state(self) -> dict:
        sp=self._state_path()
        if sp.exists():
            try: return json.loads(sp.read_text(encoding="utf-8"))
            except: return {}
        return {}

    def _save_state(self, state: dict):
        sp=self._state_path()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _filter_incremental(self, files: List[pathlib.Path]) -> Tuple[List[pathlib.Path], dict]:
        if not self.config.incremental:
            return files, {}
        state=self._load_state()
        prev = state.get("files", {})
        to_process=[]
        new_state={}
        # C++ parallel batch hash if available
        try:
            from .utils.helpers import batch_file_hash_cpp
            batch_hashes = batch_file_hash_cpp(files)
            for f in files:
                fh = batch_hashes.get(f, file_hash(f))
                key=str(f.resolve())
                new_state[key]=fh
                if prev.get(key) != fh:
                    to_process.append(f)
                else:
                    logger.debug(f"[incremental skip] {f.name}")
        except:
            for f in files:
                fh=file_hash(f)
                key=str(f.resolve())
                new_state[key]=fh
                if prev.get(key) != fh:
                    to_process.append(f)
                else:
                    logger.debug(f"[incremental skip] {f.name}")
        if to_process:
            logger.info(f"Incremental: {len(to_process)}/{len(files)} changed")
        else:
            logger.info("Incremental: all files unchanged (still checking URLs)")
        return to_process, new_state

    # ---------- load ----------
    def load_documents(self, files: List[pathlib.Path]) -> List[Document]:
        docs=[]
        errors=[]
        # parallel IO for loaders (threaded, not CPU heavy except OCR/whisper)
        def load_one(f: pathlib.Path):
            loader = self.registry.for_path(f)
            if not loader:
                return [], f"no loader for {f.suffix}"
            try:
                dlist = loader.load(f)
                for d in dlist:
                    # truncate huge files
                    if len(d.content) > self.config.max_chars_per_file:
                        d.content = d.content[:self.config.max_chars_per_file] + "\n\n[truncated]"
                    d.metadata.update({
                        "file_hash": file_hash(f),
                        "file_size": f.stat().st_size,
                        "ext": f.suffix.lower(),
                        "ingested_at": now_iso(),
                    })
                return dlist, None
            except ImportError as ie:
                return [], str(ie)
            except Exception as e:
                import traceback
                return [], f"{e}\n{traceback.format_exc()[:500]}"

        if self.config.parallel_loaders > 1 and len(files) > 3:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.parallel_loaders) as ex:
                futures = {ex.submit(load_one, f): f for f in files}
                for fut in tqdm(concurrent.futures.as_completed(futures), total=len(files), desc="Loading"):
                    f = futures[fut]
                    try:
                        dlist, err = fut.result()
                    except Exception as e:
                        err=str(e); dlist=[]
                    if err:
                        errors.append((str(f), err))
                        logger.warning(f"[load] {f.name}: {err[:200]}")
                    else:
                        docs.extend(dlist)
        else:
            for f in tqdm(files, desc="Loading"):
                dlist, err = load_one(f)
                if err:
                    errors.append((str(f), err))
                    logger.warning(f"[load] {f.name}: {err[:200]}")
                else:
                    docs.extend(dlist)

        if self.config.url_list:
            logger.info(f"Fetching {len(self.config.url_list)} URLs")
            yt = YouTubeLoader()
            yt_urls = [u for u in self.config.url_list if yt.can_load_url(u)]
            other_urls = [u for u in self.config.url_list if not yt.can_load_url(u)]
            if yt_urls:
                logger.info(f"  {len(yt_urls)} YouTube URL(s) via yt-dlp")
                for u in yt_urls:
                    try:
                        docs.append(yt.load_url(u))
                    except Exception as e:
                        logger.warning(f"YouTube {u}: {e}")
                        docs.append(Document(content=f"[YouTube] {u}\n[failed: {e}]", source=u, doc_type="video", title=u,
                                             metadata={"url": u, "error": str(e)}))
            if other_urls:
                docs.extend(self.url_loader.load_urls(other_urls))

        if errors:
            logger.warning(f"{len(errors)} files had load warnings (see above)")
            # write error manifest for debugging
            try:
                err_path = pathlib.Path(self.config.output_dir) / "errors.json"
                err_path.parent.mkdir(parents=True, exist_ok=True)
                err_path.write_text(json.dumps([{"file": f, "error": e[:800]} for f,e in errors], indent=2), encoding="utf-8")
            except: pass
        return docs

    # ---------- dedup ----------
    def dedup_chunks(self, chunks, embeddings=None):
        if not self.config.deduplicate:
            return chunks, embeddings
        seen=set(); out=[]; out_emb=[]
        dups=0
        for i,c in enumerate(chunks):
            h=content_hash(c.text)
            if h in seen:
                dups+=1; continue
            seen.add(h)
            out.append(c)
            if embeddings: out_emb.append(embeddings[i])
        if dups:
            logger.info(f"Dedup: removed {dups} duplicate chunks")
        return (out, out_emb if embeddings else None) if embeddings is not None else (out, None)

    # ---------- run ----------
    def run(self):
        t0=time.time()
        out_dir = pathlib.Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        files = self.discover_files()
        if self.config.dry_run:
            logger.info(f"[dry-run] would process {len(files)} files + {len(self.config.url_list)} URLs -> {self.config.output_formats} in {out_dir}")
            for f in files[:20]:
                logger.info(f"  - {f} ({f.stat().st_size} bytes)")
            if len(files)>20:
                logger.info(f"  ... and {len(files)-20} more")
            return [], None, {"dry_run": True, "files": len(files), "urls": len(self.config.url_list)}
        if not files and not self.config.url_list:
            logger.warning("No files or URLs! Put files in ingest/ or skeleton/01_drop_here/")
            return None

        # incremental: filter files before load
        new_file_state={}
        if self.config.incremental and files:
            files_to_load, new_file_state = self._filter_incremental(files)
            # check if output formats changed or expected files missing -> force rebuild
            state=self._load_state()
            prev_formats=set(state.get("output_formats",[]))
            cur_formats=set(self.config.output_formats)
            formats_changed = prev_formats and cur_formats != prev_formats
            # also if output_file requested, check its existence
            expected_out = self.config.output_file if self.config.output_file else None
            if expected_out and not pathlib.Path(expected_out).exists():
                formats_changed=True
            if not formats_changed:
                # check default outputs exist
                for fmt in cur_formats:
                    name_map={"jsonl":"rag_dataset.jsonl","json":"rag_dataset.json","csv":"rag_dataset.csv","md":"rag_dataset.md","parquet":"rag_dataset.parquet","sqlite":"rag_dataset.db","faiss":"rag_dataset.faiss"}
                    if fmt == "engram":
                        from .engram.retriever import find_pack
                        if find_pack(out_dir) is None:
                            formats_changed=True; break
                        continue
                    if fmt in name_map and not (out_dir/name_map[fmt]).exists():
                        formats_changed=True; break
            if not files_to_load and not self.config.url_list and not formats_changed and (out_dir/"manifest.json").exists():
                logger.info("Nothing changed, skipping rebuild. Delete .rag_state.json to force.")
                try:
                    m=json.loads((out_dir/"manifest.json").read_text(encoding="utf-8"))
                    return [], None, m
                except: return None
            files = files_to_load if files_to_load else files
            if not files and not self.config.url_list and not formats_changed:
                logger.info("Incremental skip - no changed files")
                return None

        docs = self.load_documents(files)
        logger.info(f"Loaded {len(docs)} documents")
        if not docs:
            return None

        # chunking (map-reduce over docs when parallel_chunks > 1, for 100k+ file scale)
        all_chunks=[]
        if self.config.parallel_chunks > 1 and len(docs) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            def _chunk_one(doc):
                return self.chunker.chunk_document(doc)
            with ThreadPoolExecutor(max_workers=self.config.parallel_chunks) as ex:
                futs = [ex.submit(_chunk_one, d) for d in docs]
                for fut in tqdm(as_completed(futs), total=len(futs), desc="Chunking"):
                    all_chunks.extend(fut.result())
        else:
            for doc in tqdm(docs, desc="Chunking"):
                all_chunks.extend(self.chunker.chunk_document(doc))
        logger.info(f"Created {len(all_chunks)} chunks (mode={self.config.chunk_mode}, size={self.config.chunk_size}, overlap={self.config.chunk_overlap}, parallel_chunks={self.config.parallel_chunks})")

        # quality: flag tiny/empty (keep code/tables even if small)
        before=len(all_chunks)
        # engram packs want short traces too (a one-line learning IS a memory)
        min_len = 20 if "engram" in self.config.output_formats else self.config.min_chunk_chars
        def keep(c):
            t=c.text.strip()
            if len(t) >= min_len: return True
            if c.doc_type in ("code","xlsx","docx","pptx","book","photo"): return len(t) >= 20
            if "```" in t or "|" in t: return len(t) >= 20
            return False
        all_chunks=[c for c in all_chunks if keep(c)]
        if len(all_chunks) < before:
            logger.info(f"Filtered {before-len(all_chunks)} tiny chunks (<{self.config.min_chunk_chars} chars)")

        # embeddings
        embeddings=None
        if self.config.embedding_model != "none":
            texts=[c.text for c in all_chunks]
            logger.info(f"Embedding {len(texts)} chunks with {self.config.embedding_model} (batch={self.config.embedding_batch})")
            embeddings = self.embedder.embed(texts)
            # dedup after embed (need aligned)
            all_chunks, embeddings = self.dedup_chunks(all_chunks, embeddings)
        else:
            logger.info("Skipping embeddings (model=none)")
            all_chunks, _ = self.dedup_chunks(all_chunks, None)

        # exports — C++ accelerated path uses same exporter (hash already fast)
        from .vectorstore.exporter import export_json, export_csv, export_md
        # helper for output_file override
        def out_path_for(fmt, default_name):
            if self.config.output_file and self.config.output_file.suffix.lower() == f".{fmt}":
                return pathlib.Path(self.config.output_file)
            if self.config.output_file and len(self.config.output_formats)==1:
                return pathlib.Path(self.config.output_file)
            return out_dir / default_name

        if "jsonl" in self.config.output_formats:
            export_jsonl(all_chunks, embeddings, out_path_for("jsonl", "rag_dataset.jsonl"))
            logger.info(f"JSONL -> {out_path_for('jsonl','rag_dataset.jsonl')}")
        if "json" in self.config.output_formats:
            export_json(all_chunks, embeddings, out_path_for("json", "rag_dataset.json"))
        if "csv" in self.config.output_formats:
            export_csv(all_chunks, embeddings, out_path_for("csv", "rag_dataset.csv"),
                       full_embeddings=self.config.csv_full_embeddings)
        if "md" in self.config.output_formats or "markdown" in self.config.output_formats:
            export_md(all_chunks, embeddings, out_path_for("md", "rag_dataset.md"))
        if "hf" in self.config.output_formats or "parquet" in self.config.output_formats:
            export_hf_parquet(all_chunks, embeddings, out_dir / "rag_dataset.parquet")
            logger.info(f"Parquet -> {out_dir/'rag_dataset.parquet'}")
        if "chroma" in self.config.output_formats:
            export_chroma(all_chunks, embeddings, out_dir)
        if "bm25" in self.config.output_formats:
            export_jsonl(all_chunks, None, out_dir / "rag_bm25.jsonl")
        if "sqlite" in self.config.output_formats:
            from .vectorstore.exporter import export_sqlite
            export_sqlite(all_chunks, embeddings, out_dir / "rag_dataset.db")
        if "faiss" in self.config.output_formats:
            from .vectorstore.exporter import export_faiss
            export_faiss(all_chunks, embeddings, out_dir)
        engram_stats=None
        if "engram" in self.config.output_formats:
            from .engram.compiler import compile_engram
            engram_stats = compile_engram(all_chunks, embeddings, out_dir,
                                          consolidate=self.config.engram_consolidate,
                                          assoc_k=self.config.engram_assoc_k,
                                          pack_format=self.config.pack_format,
                                          pack_embed_mode=self.config.pack_embed_mode)

        # manifest + stats
        by_type={}
        for c in all_chunks:
            by_type[c.doc_type]=by_type.get(c.doc_type,0)+1
        # qa stats
        avg_len = sum(len(c.text) for c in all_chunks)/len(all_chunks) if all_chunks else 0
        token_est = sum(len(c.text)//4 for c in all_chunks)
        manifest={
            "files_discovered": len(files),
            "documents": len(docs),
            "chunks": len(all_chunks),
            "by_type": by_type,
            "avg_chunk_chars": round(avg_len,1),
            "est_tokens": token_est,
            "deduped": self.config.deduplicate,
            "incremental": self.config.incremental,
            "engrams": engram_stats.get("engrams") if engram_stats else None,
            "config": {"chunk_size": self.config.chunk_size, "chunk_overlap": self.config.chunk_overlap, "chunk_mode": self.config.chunk_mode, "embedding_model": self.config.embedding_model, "engram_decay_days": self.config.engram_decay_days},
            "elapsed_sec": round(time.time()-t0,2),
            "built_at": now_iso(),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # save incremental state
        if self.config.incremental:
            st=self._load_state()
            st["files"]=new_file_state or {str(p.resolve()): file_hash(p) for p in files}
            st["output_formats"]=list(self.config.output_formats)
            st["manifest"]=manifest
            st["last_build"]=now_iso()
            self._save_state(st)
        logger.info(f"Done {manifest} in {manifest['elapsed_sec']}s -> {out_dir.resolve()}")
        return all_chunks, embeddings, manifest
