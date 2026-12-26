"""Semantic chunking: works with and without sentence-transformers (degrades to paragraphs)."""
from rag_engine.chunking.chunker import Chunker
from rag_engine.loaders.base import Document

LONG_TEXT = ("The quick brown fox jumps over the lazy dog. " * 60) + "\n\n" + \
            ("A completely different topic about database indexing and query optimization strategies. " * 60)


def test_semantic_mode_returns_chunks():
    c = Chunker(200, 30, mode="semantic")
    doc = Document(content=LONG_TEXT, source="x.md", doc_type="text", title="x")
    chunks = c.chunk_document(doc)
    assert len(chunks) >= 1, chunks
    # all chunks non-empty and roughly bounded
    for ch in chunks:
        assert ch.text.strip()
        assert len(ch.text) <= 2500  # paragraph packing can exceed chunk_size a bit
    print("PASS semantic chunks", len(chunks))


def test_recursive_mode_still_works():
    c = Chunker(200, 30, mode="recursive")
    doc = Document(content=LONG_TEXT, source="x.md", doc_type="text", title="x")
    chunks = c.chunk_document(doc)
    assert len(chunks) >= 1
    print("PASS recursive chunks", len(chunks))
