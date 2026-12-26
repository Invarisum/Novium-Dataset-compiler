#!/usr/bin/env python3
"""RAG Engine CLI - C++ accelerated + choose output .csv/.json/.md

Exit codes (see rag_engine/errors.py):
    0 success | 2 usage/input | 3 config | 4 nothing to process
    5 processing | 6 output/export | 7 dependency | 8 interrupted
Failures print `error[DC-E00n] ...` to stderr.
"""
import argparse, glob, pathlib, sys, json, logging
from rag_engine.config import PipelineConfig
from rag_engine.errors import DatasetError, ErrorCode, code_for_exception
from rag_engine.pipeline import RAGPipeline
from rag_engine.utils.helpers import setup_logging, cpp_available

def load_config_file(p: pathlib.Path) -> dict:
    if not p.exists():
        raise DatasetError(ErrorCode.CONFIG, f"config file not found: {p}")
    try:
        if p.suffix.lower()==".json":
            return json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() in (".yaml",".yml"):
            import yaml
            return yaml.safe_load(p.read_text(encoding="utf-8"))
        raise DatasetError(ErrorCode.CONFIG, f"unsupported config format (use .json/.yaml): {p}")
    except DatasetError:
        raise
    except ImportError as e:
        raise DatasetError(ErrorCode.DEPENDENCY, f"PyYAML needed for yaml config: {e}") from e
    except Exception as e:
        raise DatasetError(ErrorCode.CONFIG, f"could not parse config {p}: {e}") from e

def run_cli():
    ap = argparse.ArgumentParser(description="Universal RAG Dataset Engine — C++ accelerated, output dataset (csv/json/md/...) or agent engram (memory pack + brain)", formatter_class=argparse.ArgumentDefaultsHelpFormatter, epilog="Examples:  python cli.py -i ingest -o output --formats csv  |  python cli.py -i skeleton/01_drop_here --formats engram  |  python cli.py -i ingest --formats jsonl faiss --embedding bge")
    ap.add_argument("--input", "-i", nargs="+", default=["ingest"], help="Input files/dirs/globs")
    ap.add_argument("--urls", nargs="*", default=[], help="URLs")
    ap.add_argument("--url-file", type=str, help="Text file with one URL per line")
    ap.add_argument("--output", "-o", default="output", help="Output dir OR file (if ends with .csv/.json/.md -> that file is used)")
    ap.add_argument("--format", dest="formats", nargs="+", default=None, choices=["jsonl","json","csv","md","parquet","hf","chroma","bm25","sqlite","markdown","engram","faiss"], help="Output formats — datasets (csv/json/md/jsonl/...) or engram (memory pack + brain.json)")
    ap.add_argument("--formats", nargs="+", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--chunk-overlap", type=int, default=150)
    ap.add_argument("--chunk-mode", choices=["recursive","token","semantic"], default="recursive")
    ap.add_argument("--embedding", choices=["tfidf","bge","minilm","sentence-transformers","openai","none"], default="tfidf")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--no-consolidate", action="store_true", help="Engram: skip consolidation (keep one engram per chunk)")
    ap.add_argument("--pack-format", choices=["jsonl", "binary"], default="jsonl", help="Engran pack storage: binary .bpack is ~2x smaller (1M engrams/GB class)")
    ap.add_argument("--pack-embed-mode", choices=["fp16", "int8", "none"], default="fp16", help="Binary pack embedding storage (none = kNN store owns vectors)")
    ap.add_argument("--csv-full-embeddings", choices=["auto","true","false"], default="auto",
                    help="CSV embeddings: auto (full when <2000 rows else preview+sidecar), true (always full), false (preview+sidecar)")
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--config", type=str, help="JSON/YAML config file")
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--log", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    ap.add_argument("--cpp", action="store_true", help="Force C++ path (auto if available)")
    args = ap.parse_args()

    # DC-E002: every input path/glob must match something (unless URLs given)
    if not args.urls and not args.url_file:
        missing = [p for p in args.input if not pathlib.Path(p).exists() and not glob.glob(p, recursive=True)]
        if len(missing) == len(args.input):
            raise DatasetError(ErrorCode.USAGE,
                "no input paths exist: " + ", ".join(missing) + " (use -i <folder-or-file>, or pass URLs with --urls)")
    if args.url_file and not pathlib.Path(args.url_file).exists():
        raise DatasetError(ErrorCode.USAGE, f"URL file not found: {args.url_file}")
    # merge --format / --formats
    fmts = args.formats or ["jsonl"]
    # normalize markdown alias
    fmts = ["md" if f=="markdown" else f for f in fmts]
    # if output is a file, infer format
    out_path = pathlib.Path(args.output)
    if out_path.suffix.lower() in (".csv",".json",".md",".jsonl",".parquet",".db"):
        # user gave file, ensure format matches
        ext = out_path.suffix.lower().lstrip(".")
        if ext=="jsonl": ext="jsonl"
        if ext not in fmts:
            fmts=[ext]
        output_dir = out_path.parent
        output_file = out_path
    else:
        output_dir = out_path
        output_file = None

    setup_logging(args.log)
    if cpp_available():
        print(f"[C++] acceleration ON ({__import__('rag_engine_cpp').version()})")
    else:
        print("[C++] fallback Python (build cpp/rag_engine_cpp.cpp for 3-5x chunk speedup)")

    cfg_dict={}
    if args.config:
        cfg_dict=load_config_file(pathlib.Path(args.config))

    urls = list(args.urls)
    if args.url_file and pathlib.Path(args.url_file).exists():
        urls.extend([l.strip() for l in pathlib.Path(args.url_file).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])

    cfg = PipelineConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        chunk_mode=args.chunk_mode,
        embedding_model=args.embedding,
        input_paths=[pathlib.Path(p) for p in args.input],
        url_list=urls,
        output_dir=output_dir,
        output_formats=fmts,
        output_file=output_file,
        enable_ocr=not args.no_ocr,
        enable_video_transcription=args.transcribe,
        engram_consolidate=not args.no_consolidate,
        pack_format=args.pack_format,
        pack_embed_mode=args.pack_embed_mode,
        incremental=args.incremental or cfg_dict.get("incremental", True),
        deduplicate=not args.no_dedup,
        log_level=args.log,
        csv_full_embeddings=(None if args.csv_full_embeddings=="auto"
                             else (args.csv_full_embeddings=="true")),
    )
    for k,v in cfg_dict.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    pipe = RAGPipeline(cfg)
    res = pipe.run()
    if not res:
        # pipeline returns None for: no files/URLs found, zero documents
        # loaded, or incremental skip with nothing to do (all logged above)
        raise DatasetError(ErrorCode.EMPTY,
            "nothing was processed — check the input paths/URLs above (see DC-E004)")
    _,_,manifest = res
    if output_file:
        print(f"-> {output_file.resolve()}")
    else:
        print(f"-> {output_dir.resolve()}")
    return int(ErrorCode.OK)

def main() -> int:
    try:
        return run_cli()
    except DatasetError as e:
        print(e.format(), file=sys.stderr)
        return int(e.code)
    except KeyboardInterrupt:
        print(DatasetError(ErrorCode.INTERRUPTED, "interrupted by user").format(), file=sys.stderr)
        return int(ErrorCode.INTERRUPTED)
    except Exception as e:
        code = code_for_exception(e)
        print(DatasetError(code, str(e) or repr(e)).format(), file=sys.stderr)
        return int(code)

if __name__ == "__main__":
    sys.exit(main())
