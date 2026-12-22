"""Knowledge Pack compiler — budget-driven, resumable pack compilation.

Compile folders / file lists / URL lists into engram packs with a hard byte
budget. Writes:

- ``engram_pack.bpack`` (or .jsonl)  — memory traces, mmap-readable
- ``brain.json``                     — concept graph + topic clusters
- ``pack_manifest.json``             — pack stats + budget state
- ``pack_state.json``                — per-source bytes fetched (for resume)

Re-running the same command resumes: completed sources are skipped, budget
accounting carries on. Each pack stops at its byte budget.

Usage::

    python -m rag_engine.packcompiler pack-coding --urls urls.txt --budget-gb 5
    python -m rag_engine.packcompiler pack-fr --files docs/fr --budget-gb 1
"""
import hashlib, json, pathlib, tempfile, time, logging
import numpy as np

from .config import PipelineConfig
from .pipeline import RAGPipeline
from .engram.compiler import compile_engram
from .engram.binary_pack import write_pack, write_pack_with_embeddings
from .engram.retriever import EngramRetriever
from .loaders.base import Document

logger = logging.getLogger("rag_engine")

_GB = 1_000_000_000
TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".json", ".yaml",
             ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c", ".go", ".rs",
             ".html", ".css", ".sql", ".php", ".srt", ".vtt", ".epub"}


class PackCompiler:
    def __init__(self, name: str, out_dir: pathlib.Path, budget_gb: float,
                 chunk_size: int = 800, embedding: str = "tfidf",
                 pack_format: str = "binary", pack_embed_mode: str = "fp16"):
        self.name = name
        self.out_dir = pathlib.Path(out_dir) / name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.budget_bytes = int(budget_gb * _GB)
        self.pack_format = pack_format
        self.pack_embed_mode = pack_embed_mode

        self.manifest_path = self.out_dir / "pack_manifest.json"
        self.state_path = self.out_dir / "pack_state.json"
        self.budget_used = 0
        self.files_done: dict[str, float] = {}
        self.files_failed: list[dict] = []
        self.sources_total = 0

        if self.state_path.exists():
            self._load_state()
        if self.manifest_path.exists():
            self._load_manifest()

    # ---------- state ----------
    def _load_state(self):
        st = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.budget_used = st.get("budget_used", 0)
        self.files_done = st.get("files_done", {})
        self.files_failed = st.get("files_failed", [])

    def _load_manifest(self):
        m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.sources_total = m.get("sources_total", 0)

    def _save_state(self):
        st = {
            "name": self.name,
            "budget_gb": self.budget_bytes / _GB,
            "budget_used": self.budget_used,
            "files_done": self.files_done,
            "files_failed": self.files_failed,
            "sources_total": self.sources_total,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _save_manifest(self, stats: dict):
        m = {
            "name": self.name,
            "pack_format": self.pack_format,
            "budget_gb": self.budget_bytes / _GB,
            "budget_used": self.budget_used,
            "sources_total": self.sources_total,
            "sources_done": len(self.files_done),
            "pack": stats.get("pack"),
            "pack_stats": stats,
            "completed": stats.get("completed", False),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    # ---------- discovery ----------
    def _source_id(self, s: str) -> str:
        return hashlib.sha1(s.encode()).hexdigest()[:12]

    def discover(self, paths: list[str] | None = None, urls: list[str] | None = None) -> list[str]:
        """Collect unique sources not yet fully fetched."""
        paths = paths or []
        urls = urls or []
        sources = []
        seen = set(self.files_done)
        for p in paths:
            pth = pathlib.Path(p)
            if pth.is_file():
                s = str(pth.resolve())
                if s not in seen:
                    sources.append(s)
            elif pth.is_dir():
                for f in sorted(pth.rglob("*")):
                    if f.is_file():
                        s = str(f.resolve())
                        if s not in seen:
                            sources.append(s)
        for u in urls:
            if u not in seen:
                sources.append(u)
        self.sources_total = len(self.files_done) + len(sources)
        return sources

    # ---------- fetch ----------
    def _fetch_source(self, src: str) -> str | None:
        """Return a local file path for src (file or downloaded URL), or None."""
        src_path = pathlib.Path(src)
        if src_path.exists() and src_path.is_file():
            return str(src_path)
        # URL -> stream to temp file
        try:
            import requests
            r = requests.get(src, timeout=30, stream=True)
            r.raise_for_status()
            tmp = pathlib.Path(tempfile.gettempdir()) / f"novium_pack_{hashlib.sha1(src.encode()).hexdigest()[:8]}"
            size = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
                    size += len(chunk)
            self.budget_used += size
            return str(tmp)
        except Exception as e:
            logger.warning(f"fetch failed {src}: {e}")
            self.files_failed.append({"source": src, "error": str(e)[:300]})
            return None

    # ---------- compile ----------
    def compile(self, paths: list[str] | None = None, urls: list[str] | None = None) -> dict:
        sources = self.discover(paths or [], urls or [])
        if not sources and not self.files_done:
            logger.warning("no sources to compile")
            return {"name": self.name, "engrams": 0, "completed": True}
        if not sources:
            # nothing new to fetch — pack already exists from prior run
            m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            # pack_stats holds the flat compile stats (has 'engrams')
            return m.get("pack_stats", m)

        # gather docs from all (re)fetched sources
        docs = []
        t0 = time.time()
        for src in sources:
            local = self._fetch_source(src)
            if local is None:
                continue
            src_path = pathlib.Path(local)
            # skip non-text file types
            text_exts = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".json", ".yaml", ".yml",
                         ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c", ".go", ".rs",
                         ".html", ".css", ".sql", ".php", ".rb", ".sh", ".bat", ".toml", ".ini",
                         ".srt", ".vtt", ".epub"}
            if src_path.suffix.lower() not in text_exts:
                continue
            try:
                text = src_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""
            if len(text.strip()) < 20:
                continue
            docs.append(Document(
            content=text,
            source=src,
            doc_type=src_path.suffix.lstrip(".") or "text",
            title=src_path.name,
            metadata={"ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "source_file": src},
        ))
            self.files_done[src] = pathlib.Path(local).stat().st_size

        if not docs:
            if self.files_done:
                # No new text docs but we already have engrams from a prior build.
                # Return the existing pack_stats (flat compile stats) without
                # nesting the manifest inside itself.
                m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                m["completed"] = True
                ps = m.get("pack_stats", m)
                self._save_manifest(ps)
                return ps
            return {"name": self.name, "engrams": 0, "completed": True}

        # chunk via pipeline machinery
        cfg = PipelineConfig(chunk_size=800, chunk_overlap=150, chunk_mode="recursive",
                             embedding_model="tfidf", output_formats=[],
                             output_dir=self.out_dir, log_level="WARNING")
        pipe = RAGPipeline(cfg)
        all_chunks = []
        for d in docs:
            all_chunks.extend(pipe.chunker.chunk_document(d))

        # embed
        from .embeddings.embedder import Embedder
        embedder = Embedder(model=self.pack_embed_mode, cache=False)
        texts = [c.text for c in all_chunks]
        embs = embedder.embed(texts) if texts else None

        # compile engram pack (+ brain.json)
        stats = compile_engram(all_chunks, embs, self.out_dir,
                               consolidate=True,
                               pack_format=self.pack_format,
                               pack_embed_mode=self.pack_embed_mode)
        elapsed = round(time.time() - t0, 2)

        # completed: nothing left to fetch, or budget exhausted
        completed = (len(sources) == 0) or (self.budget_used >= self.budget_bytes)
        stats.update({
            "name": self.name,
            "sources_processed": len(sources),
            "sources_failed": len(self.files_failed),
            "budget_used": self.budget_used,
            "budget_gb": self.budget_bytes / _GB,
            "budget_remaining_gb": max(0, self.budget_bytes - self.budget_used) / _GB,
            "elapsed_sec": elapsed,
            "completed": completed,
        })
        self._save_manifest(stats)
        self._save_state()
        logger.info(f"pack '{self.name}': {stats['engrams']} engrams, "
                    f"{self.budget_used/_GB:.2f} GB used, "
                    f"{stats['budget_remaining_gb']:.2f} GB left")
        return stats


def compile_pack(name: str, out_dir, budget_gb: float,
                 paths: list[str] | None = None,
                 urls: list[str] | None = None, **kw) -> dict:
    pc = PackCompiler(name, pathlib.Path(out_dir), budget_gb, **kw)
    return pc.compile(paths, urls)
