from pathlib import Path
from rag_engine.config import PipelineConfig
from rag_engine.pipeline import RAGPipeline

# demo: create dummy files then build dataset
ingest = Path("ingest")
ingest.mkdir(exist_ok=True)
(ingest/"hello.md").write_text("# Hello\nRAG is retrieval augmented generation. This is a test note.", encoding="utf-8")
(ingest/"sample.py").write_text("def add(a,b):\n    return a+b\n# adds two numbers", encoding="utf-8")

cfg = PipelineConfig(
    input_paths=[ingest],
    url_list=[],
    output_dir=Path("output"),
    chunk_size=400,
    chunk_overlap=50,
    embedding_model="tfidf",
    output_formats=["jsonl"]
)
RAGPipeline(cfg).run()
print("Done. Check output/rag_dataset.jsonl")
