"""The Novium substrate — `.nengram` shard (Plan P-GGUF).

A GGUF container that rides on SSD and plugs into a running GGUF model:

- metadata: schema, base-model fingerprint (model family / dims / tokenizer hash / capture layers)
- engram index: one compact JSON record per engram (id, scores, RL state, sources; text opt-in)
- control vectors: per-concept per-layer `direction.N` tensors (F32) — exportable to
  llama.cpp's native `--control-vector` format with one call
- kNN shard refs: pointers to the (hidden-state -> token distribution) datastore files

Storage contract: immutable shard on SSD, mmap-friendly (all arrays/tensors),
RAM/VRAM tiering left to the consumer (page cache + LRU).
"""
import json, zlib, pathlib, logging, time
import numpy as np

logger = logging.getLogger("rag_engine")

SHARD_SCHEMA = "novium.nengram.v0"
SHARD_ARCH = "novium.nengram"


def fingerprint_dict(model_family: str = "unknown", n_embd: int = 0, n_layer: int = 0,
                     capture_layers: list | None = None, tokenizer_hash: str = "") -> dict:
    """Compatibility fingerprint — artifacts are valid for any GGUF of this family/shape."""
    return {
        "model_family": model_family, "n_embd": int(n_embd), "n_layer": int(n_layer),
        "capture_layers": list(capture_layers or []), "tokenizer_hash": tokenizer_hash,
    }


def _compact_engram(e: dict, include_text: bool) -> dict:
    rec = {
        "id": e["id"], "type": e.get("type"), "importance": e.get("importance"),
        "strength": e.get("strength"), "r_ema": e.get("r_ema", 0.0),
        "access_count": int(e.get("access_count", 0)),
        "tags": e.get("tags", []),
        "sources": e.get("sources", [])[:6],
        "associations": e.get("associations", [])[:8],
    }
    if include_text:
        rec["text"] = e.get("text", "")
        rec["keywords"] = e.get("keywords", [])
        rec["entities"] = e.get("entities", [])
    return rec


def build_shard(pack_path, out_path, brain_path=None, cortex_vectors: dict[str, np.ndarray] | None = None,
                fingerprint: dict | None = None, knn_refs: list | None = None,
                include_text: bool = False, gzip_records: bool = True) -> dict:
    """pack (+optional brain/cortex/knn) -> .nengram GGUF shard. Returns stats."""
    from gguf import GGUFWriter
    from .retriever import EngramRetriever
    pack_path = pathlib.Path(pack_path)
    r = EngramRetriever(pack_path)
    engrams = r.engrams
    if not engrams:
        raise ValueError(f"no engrams in {pack_path}")
    fingerprint = fingerprint or fingerprint_dict()
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = [_compact_engram(e, include_text) for e in engrams]
    rl_totals = {
        "total_accesses": sum(int(e.get("access_count", 0)) for e in engrams),
        "mean_r_ema": round(float(np.mean([float(e.get("r_ema", 0.0)) for e in engrams])), 6),
        "mean_strength": round(float(np.mean([float(e.get("strength", 0.5)) for e in engrams])), 6),
    }
    brain_stats = {}
    if brain_path and pathlib.Path(brain_path).exists():
        b = json.loads(pathlib.Path(brain_path).read_text(encoding="utf-8"))
        brain_stats = {"concepts": len(b.get("concepts", [])), "topics": len(b.get("topics", [])),
                       "associations": b.get("stats", {}).get("associations", 0)}

    w = GGUFWriter(str(out_path), arch=SHARD_ARCH)
    w.add_string("general.name", out_path.stem)
    w.add_string("novium.schema", SHARD_SCHEMA)
    w.add_string("novium.built_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    w.add_string("novium.fingerprint", json.dumps(fingerprint))
    w.add_uint32("novium.n_engrams", len(records))
    w.add_string("novium.rl_state", json.dumps(rl_totals))
    w.add_string("novium.brain_stats", json.dumps(brain_stats))
    w.add_string("novium.knn_refs", json.dumps(knn_refs or []))
    blob = "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)
    if gzip_records:
        blob = "gz:" + zlib.compress(blob.encode("utf-8"), level=6).hex()
    w.add_string("novium.engrams", blob)
    w.add_bool("novium.engrams_gzip", gzip_records)
    w.add_bool("novium.engrams_text", include_text)

    n_cvec_layers = 0
    if cortex_vectors:
        first = next(iter(cortex_vectors.values()))
        n_cvec_layers, n_embd = first.shape
        w.add_string("novium.cvec_concepts", json.dumps(sorted(cortex_vectors.keys())))
        for concept, d in cortex_vectors.items():
            for L in range(d.shape[0]):
                w.add_tensor(f"direction.{concept}.{L}", np.ascontiguousarray(d[L], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    stats = {"shard": str(out_path), "n_engrams": len(records), "bytes": out_path.stat().st_size,
             "fingerprint": fingerprint, "rl_state": rl_totals, "cvec_layers": n_cvec_layers,
             "include_text": include_text}
    logger.info(f".nengram shard -> {out_path} ({len(records)} engrams, {out_path.stat().st_size} bytes)")
    return stats


def read_shard(path) -> dict:
    """Validate + parse a .nengram shard → {meta, engrams, fingerprint, knn_refs, cvec: {concept: [L, n_embd]}}."""
    from gguf import GGUFReader
    path = pathlib.Path(path)
    reader = GGUFReader(str(path))

    def _kv(name):
        f = reader.fields.get(name)
        if f is None:
            return None
        parts = []
        for t in f.parts:
            try:
                parts.append(bytes(t).decode("utf-8", "ignore") if t.dtype == np.uint8 else t.tolist())
            except Exception:
                parts.append(t.tolist())
        # ReaderField.parts: [len, data...] — take the data parts joined
        return parts

    def _scalar_str(name):
        v = _kv(name)
        if v is None:
            return None
        # [strlen, bytes...] for strings; take last element's bytes decoded
        for p in reversed(v):
            if isinstance(p, str):
                return p
        return None

    def _tensor(name):
        for t in reader.tensors:
            if t.name == name:
                return np.array(t.data, dtype=np.float32)
        return None

    meta = {
        "schema": _scalar_str("novium.schema"),
        "built_at": _scalar_str("novium.built_at"),
        "name": _scalar_str("general.name"),
        "n_engrams": None,
        "rl_state": json.loads(_scalar_str("novium.rl_state") or "{}"),
        "brain_stats": json.loads(_scalar_str("novium.brain_stats") or "{}"),
        "knn_refs": json.loads(_scalar_str("novium.knn_refs") or "[]"),
        "fingerprint": json.loads(_scalar_str("novium.fingerprint") or "{}"),
    }
    if meta["schema"] != SHARD_SCHEMA:
        raise ValueError(f"bad shard schema: {meta['schema']!r} (expected {SHARD_SCHEMA!r})")
    blob = _scalar_str("novium.engrams") or ""
    gzip = bool(_scalar_str("novium.engrams_gzip") or False)
    if gzip:
        blob = zlib.decompress(bytes.fromhex(blob[3:])).decode("utf-8")
    engrams = [json.loads(l) for l in blob.splitlines() if l.strip()]
    meta["n_engrams"] = len(engrams)

    cvec: dict[str, list] = {}
    for t in reader.tensors:
        if ".direction." in t.name or t.name.startswith("direction."):
            # names: direction.{concept}.{L}
            parts = t.name.split(".")
            if len(parts) >= 3:
                concept, L = ".".join(parts[1:-1]), int(parts[-1])
                cvec.setdefault(concept, {})[L] = np.array(t.data, dtype=np.float32)
    cvec = {c: np.stack([d[i] for i in sorted(d)]) for c, d in cvec.items()}

    result = {"meta": meta, "engrams": engrams, "fingerprint": meta["fingerprint"],
              "knn_refs": meta["knn_refs"], "cvec": cvec}
    del reader
    return result


def export_cvec_from_shard(shard_path, out_dir) -> list[str]:
    """Extract embedded control vectors into llama.cpp-native control-vector GGUFs."""
    from gguf import GGUFWriter
    shard = read_shard(shard_path)
    hint = shard["fingerprint"].get("model_family", "unknown")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for concept, d in shard["cvec"].items():
        p = out_dir / f"cortex_{concept}.gguf"
        w = GGUFWriter(str(p), arch="controlvector")
        w.add_string("general.name", f"novium_cortex:{concept}")
        w.add_string("controlvector.model_hint", hint)
        for L in range(d.shape[0]):
            w.add_tensor(f"direction.{L}", np.ascontiguousarray(d[L], dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        written.append(str(p))
    logger.info(f"Extracted {len(written)} control-vector GGUFs from {shard_path}")
    return written
