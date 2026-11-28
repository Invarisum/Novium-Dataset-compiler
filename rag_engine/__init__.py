"""
Universal RAG Dataset Engine
Ingests: notes, videos, links, books, pdfs, pptx, docx, xlsx, photos, code
Outputs: chunked JSONL / Parquet / Chroma-ready dataset for RAG
"""
from .pipeline import RAGPipeline, PipelineConfig
from .chunking.chunker import Chunker
__version__ = "1.0.0"
__all__ = ["RAGPipeline", "PipelineConfig", "Chunker"]
