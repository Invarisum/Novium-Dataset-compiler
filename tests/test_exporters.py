import pathlib, sys, json, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_engine.chunking.chunker import Chunker, Chunk
from rag_engine.vectorstore.exporter import export_csv, export_json, export_md, export_jsonl

def make_chunks():
    c1 = Chunk(id="abc123", text="hello world covid 19", source="a.md", doc_type="notes", title="a.md", chunk_index=0, metadata={"char_len": 20, "est_tokens":5})
    c2 = Chunk(id="def456", text="```python\nprint('hi')\n```", source="code.py", doc_type="code", title="code.py", chunk_index=0, metadata={"char_len": 25, "est_tokens":6})
    return [c1,c2]

def test_csv():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        chunks=make_chunks()
        emb=[[0.1]*384, [0.2]*384]
        out=td/"out.csv"
        export_csv(chunks, emb, out)
        assert out.exists()
        txt=out.read_text(encoding="utf-8")
        assert "hello world" in txt
        assert "embedding" in txt
        print("PASS csv")

def test_json():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        chunks=make_chunks()
        out=td/"out.json"
        export_json(chunks, None, out)
        data=json.loads(out.read_text(encoding="utf-8"))
        assert len(data)==2
        assert data[0]["id"]=="abc123"
        print("PASS json")

def test_md():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        chunks=make_chunks()
        out=td/"out.md"
        export_md(chunks, None, out)
        txt=out.read_text(encoding="utf-8")
        assert "# RAG Dataset" in txt
        assert "TOC" in txt
        assert "chunk-abc123" in txt
        print("PASS md")

def test_jsonl():
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        chunks=make_chunks()
        out=td/"out.jsonl"
        export_jsonl(chunks, None, out)
        lines=out.read_text(encoding="utf-8").splitlines()
        assert len(lines)==2
        j=json.loads(lines[0])
        assert "qa" in j
        print("PASS jsonl")

if __name__=="__main__":
    test_csv(); test_json(); test_md(); test_jsonl()
    print("ALL EXPORTER TESTS PASSED")
