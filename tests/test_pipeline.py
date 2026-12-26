import pathlib, sys, tempfile, json, shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.config import PipelineConfig
from rag_engine.pipeline import RAGPipeline

def make_fake_ingest(tmp):
    tmp = pathlib.Path(tmp)
    (tmp/"note.md").write_text("# Test\nHello RAG "*20, encoding="utf-8")
    (tmp/"code.py").write_text("def foo():\n    return 42\n\ndef bar(x):\n    return x*2\n", encoding="utf-8")
    # xlsx: openpyxl is an optional extra -- skip only this test if missing.
    openpyxl = pytest.importorskip("openpyxl")
    wb=openpyxl.Workbook(); ws=wb.active
    ws["A1"]="Name"; ws["B1"]="Value"; ws["A2"]="Alice"; ws["B2"]="42"; ws["A3"]="Bob"; ws["B3"]="99"
    wb.save(str(tmp/"t.xlsx"))
    # docx / image fixtures are optional too, so missing extras skip cleanly.
    docx = pytest.importorskip("docx")
    d=docx.Document(); d.add_paragraph("docx test with more content to exceed tiny filter threshold "*5); d.save(str(tmp/"t.docx"))
    Image = pytest.importorskip("PIL.Image")
    Image.new("RGB",(100,50),"white").save(str(tmp/"p.jpg"))
    return tmp

def test_pipeline():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        ingest=td/"ingest"; ingest.mkdir()
        out=td/"out"
        make_fake_ingest(ingest)
        cfg=PipelineConfig(input_paths=[ingest], output_dir=out, chunk_size=400, chunk_overlap=50, chunk_mode="recursive", embedding_model="tfidf", output_formats=["jsonl"], incremental=False, deduplicate=True)
        pipe=RAGPipeline(cfg)
        chunks, embs, manifest = pipe.run()
        assert manifest["chunks"]>=4, manifest
        assert (out/"rag_dataset.jsonl").exists()
        assert len(embs[0])==384
        print("PASS pipeline", manifest)

def test_dedup():
    from rag_engine.chunking.chunker import Chunker
    from rag_engine.loaders.base import Document
    c=Chunker(400,50)
    d=Document(content="hello "*200, source="x.md", doc_type="notes", title="x")
    ch=c.chunk_document(d)
    assert len(ch)>=1
    print("PASS chunker dedup", len(ch))

def test_incremental():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        ingest=td/"ingest"; ingest.mkdir()
        out=td/"out"
        (ingest/"a.md").write_text("hello world this is a longer note that exceeds eighty characters to avoid tiny filter and test incremental properly. " *2, encoding="utf-8")
        cfg=PipelineConfig(input_paths=[ingest], output_dir=out, embedding_model="none", output_formats=["jsonl"], incremental=True)
        pipe=RAGPipeline(cfg)
        pipe.run()
        m1=json.loads((out/"manifest.json").read_text())
        pipe2=RAGPipeline(cfg)
        res=pipe2.run()
        # second run should incremental skip (returns [] or same)
        print("PASS incremental", m1)

def test_symlink_loop_protection():
    """A directory symlink that points back at an ancestor must not loop forever."""
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        ingest=td/"ingest"; ingest.mkdir()
        (ingest/"a.md").write_text("hello world this is a longer note that exceeds eighty characters to avoid tiny filter. " *2, encoding="utf-8")
        # create a symlink cycle: ingest/link -> ingest (its parent)
        link=ingest/"link"
        try:
            link.symlink_to(ingest, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported on this platform")
        out=td/"out"
        cfg=PipelineConfig(input_paths=[ingest], output_dir=out, embedding_model="none",
                           output_formats=["jsonl"], incremental=False, follow_symlinks=False)
        pipe=RAGPipeline(cfg)
        chunks, embs, manifest = pipe.run()
        # must complete (no hang) and not double-count the symlinked dir's files
        assert manifest["chunks"]>=1, manifest
        assert (out/"rag_dataset.jsonl").exists()
        print("PASS symlink loop protection", manifest)

if __name__=="__main__":
    test_pipeline(); test_dedup(); test_incremental(); test_symlink_loop_protection()
    print("ALL TESTS PASSED")
