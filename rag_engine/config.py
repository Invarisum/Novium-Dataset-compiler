from dataclasses import dataclass, field
from pathlib import Path
import logging

@dataclass
class PipelineConfig:
    # chunking
    chunk_size: int = 800          # chars (~200 tokens)
    chunk_overlap: int = 150
    chunk_mode: str = "recursive"  # recursive | token | semantic
    respect_code_blocks: bool = True
    respect_tables: bool = True
    min_chunk_chars: int = 80      # smaller chunks merged

    # embeddings
    embedding_model: str = "tfidf"  # tfidf | bge | minilm | sentence-transformers | openai | none
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_model: str = "text-embedding-3-small"
    embedding_batch: int = 64
    embedding_cache: bool = True

    # engram (memory pack + brain)
    engram_consolidate: bool = True  # merge near-duplicate traces into stronger engrams
    engram_assoc_k: int = 8          # max associations per engram
    engram_decay_days: float = 30.0  # recency half-life used by the retriever
    pack_format: str = "jsonl"       # jsonl | binary (.bpack, ~2x smaller, 1M engrams/GB class)
    pack_embed_mode: str = "fp16"    # fp16 | int8 | none (binary only; none -> kNN store owns vectors)

    # io
    input_paths: list[Path] = field(default_factory=list)
    url_list: list[str] = field(default_factory=list)
    output_dir: Path = Path("output")
    output_formats: list[str] = field(default_factory=lambda: ["jsonl", "hf"]) # jsonl, json, csv, md, parquet, hf, chroma, bm25, sqlite
    output_file: Path | None = None # if set, use this exact file for chosen output (e.g., dataset.csv)
    # processing
    enable_ocr: bool = True
    ocr_langs: str = "eng"
    enable_video_transcription: bool = False
    whisper_model: str = "tiny"  # tiny | base | small
    max_file_mb: int = 200
    recursive: bool = True
    include_code_embeddings: bool = True
    exclude_hidden: bool = True
    ignore_patterns: list[str] = field(default_factory=list)
    allowed_extensions: set[str] | None = None

    # quality / incremental
    deduplicate: bool = True       # drop duplicate chunks by hash
    incremental: bool = True       # skip unchanged files (needs state file)
    state_path: Path | None = None # .rag_state.json
    parallel_loaders: int = 4      # threads for IO-bound loaders
    parallel_chunks: int = 1       # 1 = sequential chunking; >1 = thread-pool map-reduce over docs (scale)
    max_chars_per_file: int = 2_000_000  # truncate huge files
    log_level: str = "INFO"
    dry_run: bool = False          # if True, discover + validate only, no write
    follow_symlinks: bool = False  # symlink loop protection
    csv_full_embeddings: bool | None = None  # None=auto(<2000 full), True=always full, False=preview+sidecar

    def validate(self):
        assert self.chunk_size > 100, "chunk_size too small"
        assert self.chunk_overlap < self.chunk_size, "overlap must be < chunk_size"
        assert self.chunk_mode in ("recursive","token","semantic"), "bad chunk_mode"
        assert self.embedding_model in ("tfidf","bge","minilm","sentence-transformers","openai","none"), "bad embedding_model"
        assert self.max_file_mb > 0
        assert self.pack_format in ("jsonl", "binary"), "bad pack_format"
        assert self.pack_embed_mode in ("fp16", "int8", "none"), "bad pack_embed_mode"
        valid_formats={"jsonl","json","csv","md","markdown","parquet","hf","chroma","bm25","sqlite","engram","faiss"}
        for f in self.output_formats:
            assert f in valid_formats, f"bad output format {f}, valid: {valid_formats}"
        if self.output_file:
            assert Path(self.output_file).suffix.lower() in (".csv",".json",".jsonl",".md",".parquet",".db"), "output_file must be .csv/.json/.jsonl/.md/.parquet/.db"
        return self
