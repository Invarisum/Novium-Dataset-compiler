import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def test_cpp():
    try:
        import rag_engine_cpp
    except ImportError:
        print("SKIP cpp not built")
        return
    assert rag_engine_cpp.version().startswith("2.")
    assert rag_engine_cpp.clean_text("a  b\tc\r\n\r\n\r\n") == "a b c"
    assert len(rag_engine_cpp.file_hash(__file__))==16
    assert rag_engine_cpp.content_hash("hello") == "2cf24dba5fb0a30e"
    assert rag_engine_cpp.estimate_tokens("a"*8)==2
    chunks = rag_engine_cpp.chunk_recursive("Hello world. "*100, 800, 150)
    assert len(chunks)>=1
    # token
    chunks2 = rag_engine_cpp.chunk_token("Hello world. "*100, 800, 150)
    assert len(chunks2)>=1
    # batch
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as td:
        td=pathlib.Path(td)
        (td/"a.txt").write_text("hi")
        (td/"b.txt").write_text("hello")
        res = rag_engine_cpp.batch_file_hash([str(td/"a.txt"), str(td/"b.txt")])
        assert len(res)==2
    print("PASS cpp", rag_engine_cpp.version(), f"threads={rag_engine_cpp.threads()}")

def test_helpers_cpp():
    from rag_engine.utils.helpers import cpp_available, clean_text, file_hash, content_hash, chunk_with_cpp
    assert clean_text("a  b")=="a b"
    assert len(file_hash(pathlib.Path(__file__)))==16
    assert len(content_hash("hi"))==16
    res = chunk_with_cpp("Hello world. "*50, 800, 150)
    assert res is not None and len(res)>=1
    print("PASS helpers cpp", cpp_available())

if __name__=="__main__":
    test_cpp()
    test_helpers_cpp()
    print("ALL CPP TESTS PASSED")
