import json, pathlib, sqlite3, logging, csv
from typing import List
from ..chunking.chunker import Chunk

logger = logging.getLogger("rag_engine")

def export_jsonl(chunks: List[Chunk], embeddings: List[List[float]] | None, out_path: pathlib.Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for i, c in enumerate(chunks):
            rec={
                "id": c.id,
                "text": c.text,
                "source": c.source,
                "doc_type": c.doc_type,
                "title": c.title,
                "chunk_index": c.chunk_index,
                "metadata": c.metadata,
            }
            if embeddings is not None:
                rec["embedding"] = embeddings[i]
            rec["qa"] = {
                "char_len": len(c.text),
                "word_count": len(c.text.split()),
                "has_code": "```" in c.text,
                "is_table": "|" in c.text and "\n" in c.text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

def export_json(chunks: List[Chunk], embeddings: List[List[float]] | None, out_path: pathlib.Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # JSON schema validation
    data=[]
    for i,c in enumerate(chunks):
        rec={"id": c.id, "text": c.text, "source": c.source, "doc_type": c.doc_type, "title": c.title, "chunk_index": c.chunk_index, "metadata": c.metadata}
        if embeddings is not None:
            rec["embedding"] = embeddings[i]
        # validate
        assert isinstance(rec["id"], str) and rec["id"]
        assert isinstance(rec["text"], str)
        data.append(rec)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(out_path)
    logger.info(f"JSON -> {out_path} ({len(data)} records)")

def export_csv(chunks: List[Chunk], embeddings: List[List[float]] | None, out_path: pathlib.Path,
               full_embeddings: bool | None = None):
    """Export chunks to CSV.

    ``full_embeddings``:
      - None (default): full embeddings when chunks < 2000, else preview + .npy sidecar
      - True: always write full embeddings (no sidecar)
      - False: never write full embeddings (preview + .npy sidecar)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        header=["id","text","source","doc_type","title","chunk_index","metadata","char_len","est_tokens"]
        # include full embedding option: if chunks <500, include full; else truncated preview + separate file
        if full_embeddings is None:
            include_full = len(chunks) < 2000
        else:
            include_full = bool(full_embeddings)
        if embeddings is not None:
            header.append("embedding")
            if not include_full:
                header.append("embedding_preview")
        w.writerow(header)
        for i,c in enumerate(chunks):
            row=[c.id, c.text, c.source, c.doc_type, c.title, c.chunk_index, json.dumps(c.metadata, ensure_ascii=False), c.metadata.get("char_len",""), c.metadata.get("est_tokens","")]
            if embeddings is not None:
                if include_full:
                    # full as JSON string (quoted)
                    row.append(json.dumps(embeddings[i]))
                else:
                    # full in separate npy? for now truncated preview + save npy alongside
                    row.append(json.dumps(embeddings[i][:8])[:-1] + ", ...]")
                    row.append(";".join(f"{x:.4f}" for x in embeddings[i][:8]) + ";...")
            w.writerow(row)
    tmp.replace(out_path)
    # if large, save full embeddings as .npy sidecar
    if embeddings is not None and not include_full:
        try:
            import numpy as np
            npy_path = out_path.with_suffix(".npy")
            np.save(str(npy_path), np.array(embeddings, dtype=np.float32))
            logger.info(f"CSV embeddings sidecar -> {npy_path}")
        except: pass
    logger.info(f"CSV -> {out_path} ({len(chunks)} rows)")

def export_md(chunks: List[Chunk], embeddings: List[List[float]] | None, out_path: pathlib.Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    from collections import Counter, defaultdict
    cnt = Counter(c.doc_type for c in chunks)
    per_title = defaultdict(list)
    for c in chunks: per_title[c.title].append(c)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"# RAG Dataset — {len(chunks)} chunks\n\n")
        f.write(f"_Generated: {__import__('datetime').datetime.utcnow().isoformat()}Z_ | Embeddings: {'yes' if embeddings else 'no'} | C++: {'yes' if __import__('rag_engine.utils.helpers', fromlist=['cpp_available']).cpp_available() else 'no'}_\n\n")
        f.write("## Summary\n\n")
        f.write("| doc_type | chunks | avg chars |\n|---|---|---|\n")
        for k,v in cnt.items():
            avg = sum(len(c.text) for c in chunks if c.doc_type==k)/v if v else 0
            f.write(f"| {k} | {v} | {avg:.0f} |\n")
        f.write(f"\n**Total** | {len(chunks)} | {sum(len(c.text) for c in chunks)/max(len(chunks),1):.0f} |\n\n")
        # per-title stats
        f.write("### Per-file\n\n| file | chunks | chars |\n|---|---|---|\n")
        for title, clist in per_title.items():
            f.write(f"| {title} | {len(clist)} | {sum(len(c.text) for c in clist)} |\n")
        f.write("\n## TOC\n\n")
        for idx,c in enumerate(chunks):
            anchor = f"chunk-{c.id}"
            f.write(f"- [{c.title} #{c.chunk_index} `{c.id}`](#{anchor}) — {c.doc_type} {c.metadata.get('char_len','')} chars\n")
        f.write("\n---\n\n")
        for c in chunks:
            f.write(f'<a id="chunk-{c.id}"></a>\n')
            f.write(f"## {c.title} — chunk {c.chunk_index} `{c.id}`\n\n")
            f.write(f"*Source:* `{c.source}` | *Type:* {c.doc_type} | *Tokens:* ~{c.metadata.get('est_tokens','?')} | *Page:* {c.metadata.get('page','-')}\n\n")
            # code block handling: keep as is
            txt = c.text
            if len(txt) > 4000:
                txt = txt[:4000] + "\n\n...[truncated, see JSON/CSV for full]..."
            f.write(f"{txt}\n\n---\n\n")
    tmp.replace(out_path)
    logger.info(f"MD -> {out_path} ({len(chunks)} chunks)")

def export_hf_parquet(chunks: List[Chunk], embeddings, out_path: pathlib.Path):
    try:
        import pyarrow as pa, pyarrow.parquet as pq
    except ImportError:
        logger.warning("pyarrow not installed, skipping parquet")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data={
        "id": [c.id for c in chunks],
        "text": [c.text for c in chunks],
        "source": [c.source for c in chunks],
        "doc_type": [c.doc_type for c in chunks],
        "title": [c.title for c in chunks],
        "chunk_index": [c.chunk_index for c in chunks],
        "metadata": [json.dumps(c.metadata, ensure_ascii=False) for c in chunks],
    }
    if embeddings is not None:
        data["embedding"] = embeddings
    table = pa.table(data)
    pq.write_table(table, str(out_path))

def export_chroma(chunks, embeddings, out_dir: pathlib.Path):
    try:
        import chromadb
    except ImportError:
        logger.warning("chromadb not installed, skipping chroma")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(out_dir / "chroma_db"))
    try:
        col = client.get_or_create_collection("rag_dataset")
    except Exception as e:
        logger.warning(f"chroma get_or_create: {e}")
        return
    for i in range(0, len(chunks), 200):
        batch = chunks[i:i+200]
        emb = embeddings[i:i+200] if embeddings else None
        ids=[c.id for c in batch]
        docs=[c.text for c in batch]
        metas=[{"source":c.source,"doc_type":c.doc_type,"title":c.title, "chunk_index": c.chunk_index} for c in batch]
        for m in metas:
            for k,v in list(m.items()):
                if not isinstance(v, (str,int,float,bool)) or v is None:
                    m[k]=str(v)[:500]
        try:
            if emb:
                col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=emb)
            else:
                col.upsert(ids=ids, documents=docs, metadatas=metas)
        except Exception as e:
            logger.warning(f"chroma upsert batch {i}: {e}")
    try:
        cnt=col.count()
        logger.info(f"Chroma DB at {out_dir/'chroma_db'} count={cnt}")
    except: pass

def export_sqlite(chunks, embeddings, out_path: pathlib.Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    conn=sqlite3.connect(str(out_path))
    cur=conn.cursor()
    cur.execute("DROP TABLE IF EXISTS chunks")
    cur.execute("""CREATE TABLE chunks (
        id TEXT PRIMARY KEY, text TEXT, source TEXT, doc_type TEXT, title TEXT, chunk_index INTEGER, metadata TEXT, embedding BLOB
    )""")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_type ON chunks(doc_type)")
    import pickle
    for i,c in enumerate(chunks):
        emb = None
        if embeddings:
            try: emb = sqlite3.Binary(pickle.dumps(embeddings[i]))
            except: emb=None
        cur.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                    (c.id, c.text, c.source, c.doc_type, c.title, c.chunk_index, json.dumps(c.metadata, ensure_ascii=False), emb))
    conn.commit()
    try:
        cur.execute("DROP TABLE IF EXISTS chunks_fts")
        cur.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(id, text, content='chunks', content_rowid='rowid', tokenize='porter unicode61')")
        cur.execute("INSERT INTO chunks_fts(rowid, id, text) SELECT rowid, id, text FROM chunks")
        conn.commit()
    except Exception as e:
        logger.debug(f"sqlite fts: {e}")
    conn.close()
    logger.info(f"SQLite -> {out_path} ({len(chunks)} rows)")

def export_bm25_jsonl(chunks, out_path: pathlib.Path):
    export_jsonl(chunks, None, out_path)

def export_faiss(chunks, embeddings, out_dir: pathlib.Path, index_name: str = "rag_dataset", exact_threshold: int = 20000):
    """FAISS ANN index (inner product on L2-normalized vectors = cosine).

    Writes `<name>.faiss` + `<name>.faiss.meta.jsonl` (row -> chunk metadata).
    Exact IndexFlatIP below `exact_threshold` rows, IVF above.
    """
    if not embeddings:
        logger.warning("faiss export: no embeddings, skipping")
        return
    try:
        import faiss, numpy as np
    except ImportError:
        logger.warning("faiss not installed (pip install faiss-cpu), skipping faiss export")
        return
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vecs = np.asarray(embeddings, dtype="float32")
    if vecs.ndim != 2 or vecs.shape[0] != len(chunks):
        logger.warning(f"faiss export: embeddings shape {vecs.shape} != chunks {len(chunks)}, skipping")
        return
    faiss.normalize_L2(vecs)
    n, d = vecs.shape
    if n >= exact_threshold:
        nlist = max(64, min(4096, int(4 * (n ** 0.5))))
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vecs)
        index.add(vecs)
        index.nprobe = min(16, nlist)
        kind = f"ivf(nlist={nlist},nprobe={index.nprobe})"
    else:
        index = faiss.IndexFlatIP(d)
        index.add(vecs)
        kind = "flat(exact)"
    faiss.write_index(index, str(out_dir / f"{index_name}.faiss"))
    meta_path = out_dir / f"{index_name}.faiss.meta.jsonl"
    tmp = meta_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"i": i, "id": c.id, "title": c.title, "source": c.source,
                                "doc_type": c.doc_type, "chunk_index": c.chunk_index}, ensure_ascii=False) + "\n")
    tmp.replace(meta_path)
    logger.info(f"FAISS -> {out_dir / f'{index_name}.faiss'} ({n}x{d} {kind})")
