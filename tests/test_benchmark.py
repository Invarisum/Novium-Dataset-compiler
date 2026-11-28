import pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def bench():
    from rag_engine.utils.helpers import clean_text, chunk_with_cpp
    from rag_engine.chunking.chunker import Chunker
    from rag_engine.loaders.base import Document
    txt = ("Hello RAG this is a test. "*500) + "\n```python\n" + ("x=1\n"*500) + "```\n"
    # python clean
    t0=time.time()
    for _ in range(100):
        clean_text(txt)
    print(f"clean_text 100x: {time.time()-t0:.3f}s (C++ if available)")
    # chunk
    c = Chunker(800,150)
    doc = Document(content=txt, source="bench.md", doc_type="notes", title="bench")
    t0=time.time()
    for _ in range(20):
        c.chunk_document(doc)
    print(f"chunk 20x: {time.time()-t0:.3f}s")
    # cpp direct
    try:
        import rag_engine_cpp
        t0=time.time()
        for _ in range(100):
            rag_engine_cpp.chunk_recursive(txt, 800, 150)
        print(f"cpp chunk 100x: {time.time()-t0:.3f}s")
    except: pass

if __name__=="__main__":
    bench()
