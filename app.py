"""Gradio app (optional) - pip install gradio"""
import pathlib
try:
    import gradio as gr
    from rag_engine.config import PipelineConfig
    from rag_engine.pipeline import RAGPipeline
    import json, tempfile, shutil

    def run_pipeline(files, urls_text, chunk_size, overlap, embedding, output_format):
        tmp_in = pathlib.Path(tempfile.mkdtemp())
        # files is list of temp file paths from gradio
        for f in files or []:
            # f is dict or str depending on gradio version
            src = pathlib.Path(f.name if hasattr(f, "name") else f)
            if src.exists():
                shutil.copy(str(src), str(tmp_in / src.name))
        urls = [u.strip() for u in (urls_text or "").splitlines() if u.strip()]
        out = pathlib.Path("output")
        cfg = PipelineConfig(
            chunk_size=int(chunk_size), chunk_overlap=int(overlap),
            embedding_model=embedding,
            input_paths=[tmp_in],
            url_list=urls,
            output_dir=out,
            output_formats=[output_format]
        )
        pipe = RAGPipeline(cfg)
        _, _, manifest = pipe.run() or ([], None, {})
        # show preview
        preview=""
        jp = out / "rag_dataset.jsonl"
        if jp.exists():
            lines = jp.read_text(encoding="utf-8").splitlines()[:3]
            preview = "\n\n---\n\n".join(lines)
        return json.dumps(manifest, indent=2), preview, str(jp.resolve()) if jp.exists() else "No output"

    with gr.Blocks(title="Universal RAG Engine") as demo:
        gr.Markdown("# 📚 Universal RAG Dataset Engine\nUpload notes, PDFs, DOCX, PPTX, XLSX, photos, code, videos + paste links → get RAG-ready JSONL/Parquet/Chroma dataset.")
        with gr.Row():
            files = gr.File(label="Upload files (multi)", file_count="multiple")
            urls_text = gr.Textbox(label="URLs (one per line)", lines=4, placeholder="https://example.com\nhttps://arxiv.org/...")
        with gr.Row():
            chunk_size = gr.Slider(300, 2000, value=800, label="Chunk size")
            overlap = gr.Slider(0, 400, value=150, label="Overlap")
            embedding = gr.Dropdown(["tfidf","sentence-transformers","openai","none"], value="tfidf", label="Embeddings")
            output_format = gr.Dropdown(["jsonl","parquet","hf","chroma"], value="jsonl", label="Output")
        btn = gr.Button("🚀 Build RAG Dataset", variant="primary")
        manifest = gr.JSON(label="Manifest")
        preview = gr.Textbox(label="Preview (first 3 chunks)", lines=20)
        out_path = gr.Textbox(label="Output path")
        btn.click(run_pipeline, inputs=[files, urls_text, chunk_size, overlap, embedding, output_format], outputs=[manifest, preview, out_path])
    demo.launch()
except ImportError:
    print("Install gradio: pip install gradio")
except Exception as e:
    print(e)
