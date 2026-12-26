"""Novium binary engram pack — `.bpack` custom format (large-scale storage).

Goal: ~1M engrams per GB. Fixed-stride records + mmap-able sections, written
streaming (converts a multi-GB jsonl without holding it in RAM).

Layout (little-endian)::

    header    (96 B: 72 B fields + pad)
    records   [n_engrams x 56 B fixed stride]  — offsets into text/meta blobs
    text      [utf-8 blob]                     — raw engram texts
    meta      [json-lines blob, optional gzip] — keywords/entities/sources/associations/…
    embeddings [n_engrams x emb_bytes]         — fp16 raw, int8+scale, or absent

Record fields: id (u64 content-hash; non-standard ids fall back to meta JSON),
type (u8), importance/strength/r_ema (fp16), access_count (u32), created/
last_accessed (u32 epoch), text offset+len, meta offset+len.

Embed modes: "fp16" (2 B/dim), "int8" (1 B/dim + fp16 per-row scale), "none"
(vectors live in the kNN store — the ~1M/GB configuration).
"""
import json, zlib, pathlib, logging, struct, time
import numpy as np

logger = logging.getLogger("rag_engine")

MAGIC = b"NBPK"
VERSION = 1
HEADER_SIZE = 96
# magic, version, flags, n, emb_dim, rsv | 8x offset/len (Q) | built_at, rsv
_HEADER_FMT = "<4sHHIHHQQQQQQQQII"  # 88 bytes
assert struct.calcsize(_HEADER_FMT) == 88, struct.calcsize(_HEADER_FMT)

RECORD_DTYPE = np.dtype([
    ("id", "<u8"), ("type", "u1"), ("importance", "<f2"), ("strength", "<f2"),
    ("r_ema", "<f2"), ("access_count", "<u4"), ("created", "<u4"), ("last_accessed", "<u4"),
    ("text_off", "<u8"), ("text_len", "<u4"),
    ("meta_off", "<u8"), ("meta_len", "<u4"),
    ("emb_index", "<u4"), ("pad", "u1"),
])
assert RECORD_DTYPE.itemsize == 56, RECORD_DTYPE.itemsize

FLAG_HAS_EMB = 1
FLAG_EMB_FP16 = 2
FLAG_EMB_INT8 = 4
FLAG_META_GZIP = 8

TYPE_CODES = {"semantic": 0, "episodic": 1, "procedural": 2}
TYPE_NAMES = {v: k for k, v in TYPE_CODES.items()}

_META_KEYS = ("keywords", "entities", "sources", "associations", "tags", "gist",
              "consolidated", "llm_keywords", "llm_entities",
              "superseded_by", "supersedes")


def _epoch(s) -> int:
    if not s:
        return 0
    try:
        from datetime import datetime
        return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())
    except Exception:
        return 0


def _iso(epoch: int) -> str | None:
    if not epoch:
        return None
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _id_to_u64(eid) -> int | None:
    if isinstance(eid, str) and eid.startswith("eng-") and len(eid) == 20:
        try:
            return int(eid[4:], 16)
        except ValueError:
            return None
    return None


def _encode_one(e: dict, text_off: int, meta_off: int, emb_index: int) -> tuple[bytes, bytes, bytes]:
    """engram dict -> (record_bytes, text_bytes, meta_bytes) with offsets set."""
    text = (e.get("text") or "").encode("utf-8")
    u64 = _id_to_u64(e.get("id", ""))
    extra = {k: e[k] for k in _META_KEYS if k in e}
    if u64 is None:
        extra["id"] = e.get("id")
    meta = json.dumps(extra, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    row = np.zeros(1, dtype=RECORD_DTYPE)
    row["id"] = u64 or 0
    row["type"] = TYPE_CODES.get(e.get("type"), 0)
    row["importance"] = float(e.get("importance", 0.5))
    row["strength"] = float(e.get("strength", 0.5))
    row["r_ema"] = float(e.get("r_ema", 0.0))
    row["access_count"] = int(e.get("access_count", 0))
    row["created"] = _epoch(e.get("created_at"))
    row["last_accessed"] = _epoch(e.get("last_accessed"))
    row["text_off"] = text_off
    row["text_len"] = len(text)
    row["meta_off"] = meta_off
    row["meta_len"] = len(meta)
    row["emb_index"] = emb_index
    return row.tobytes(), text, meta


def _encode_embedding(v, mode: str, dim: int) -> bytes:
    if mode == "fp16":
        return np.asarray(v, dtype="<f2").tobytes()
    if mode == "int8":
        scale = float(np.max(np.abs(np.asarray(v, dtype="float32")))) or 1.0
        q = np.clip(np.round(np.asarray(v, dtype="float32") / scale * 127.0), -127, 127).astype("int8")
        return struct.pack("<e", scale) + q.tobytes()
    raise ValueError(f"unknown embed mode {mode!r}")


def _finish_write(out_path: pathlib.Path, records: bytearray | np.ndarray, text_blob: bytes,
                  meta_blob: bytes, emb_blob: bytes, flags: int, n: int, emb_dim: int,
                  meta_gzip: bool, t0: float) -> dict:
    if meta_gzip and meta_blob:
        flags |= FLAG_META_GZIP
        meta_blob = zlib.compress(meta_blob, level=6)
    records_bytes = bytes(records) if isinstance(records, bytearray) else records.tobytes()
    with open(out_path, "wb") as f:
        f.write(b"\x00" * HEADER_SIZE)
        records_off = HEADER_SIZE
        f.write(records_bytes)
        text_off = records_off + len(records_bytes)
        f.write(text_blob)
        meta_off = text_off + len(text_blob)
        f.write(meta_blob)
        emb_off = meta_off + len(meta_blob)
        f.write(emb_blob)
        header = struct.pack(_HEADER_FMT, MAGIC, VERSION, flags, n, emb_dim, 0,
                             records_off, len(records_bytes), text_off, len(text_blob),
                             meta_off, len(meta_blob), emb_off if emb_blob else 0, len(emb_blob),
                             int(time.time()), 0)
        assert len(header) == 88
        f.seek(0)
        f.write(header + b"\x00" * (HEADER_SIZE - 88))
    total = out_path.stat().st_size
    return {"path": str(out_path), "n_engrams": n, "emb_dim": emb_dim,
            "text_bytes": len(text_blob), "meta_bytes": len(meta_blob),
            "record_bytes": len(records_bytes), "emb_bytes": len(emb_blob),
            "total_bytes": total, "bytes_per_engram": round(total / max(n, 1), 1),
            "write_sec": round(time.perf_counter() - t0, 3)}


def write_pack(engrams, out_path, meta_gzip: bool = False) -> dict:
    """Stream engrams (iterable of dicts, WITHOUT embeddings) -> .bpack.

    Streaming: the input may be a generator over millions of records; only the
    fixed 56 B/engram record array is buffered in RAM. Vector-carrying packs
    use `write_pack_with_embeddings`.
    """
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records_buf = bytearray()
    text_buf = bytearray()
    meta_buf = bytearray()
    text_off = meta_off = 0
    n = 0
    t0 = time.perf_counter()
    for e in engrams:
        rec, text, meta = _encode_one(e, text_off, meta_off, 0)
        records_buf += rec
        text_buf += text
        meta_buf += meta
        text_off += len(text)
        meta_off += len(meta)
        n += 1
    if n == 0:
        raise ValueError("no engrams to write")
    stats = _finish_write(out_path, records_buf, bytes(text_buf), bytes(meta_buf), b"",
                          0, n, 0, meta_gzip, t0)
    stats.update({"embed_mode": "none", "n_engrams": n})
    logger.info(f".bpack -> {out_path} ({n} engrams, {stats['total_bytes']} B = "
                f"{stats['bytes_per_engram']} B/engram, no embeddings)")
    return stats


def write_pack_with_embeddings(engrams: list[dict], out_path, embed_mode: str = "fp16",
                               meta_gzip: bool = False) -> dict:
    """Materialized variant: engram dicts with 'embedding' vectors -> .bpack."""
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(engrams)
    if n == 0:
        raise ValueError("no engrams to write")
    first = engrams[0].get("embedding")
    has_emb = first is not None and embed_mode != "none"
    emb_dim = len(first) if has_emb else 0
    records = np.zeros(n, dtype=RECORD_DTYPE)
    text_parts, meta_parts, emb_parts = [], [], []
    text_off = meta_off = 0
    t0 = time.perf_counter()
    for i, e in enumerate(engrams):
        rec, text, meta = _encode_one(e, text_off, meta_off, i if has_emb else 0)
        records[i] = np.frombuffer(rec, dtype=RECORD_DTYPE)[0]
        text_parts.append(text)
        meta_parts.append(meta)
        text_off += len(text)
        meta_off += len(meta)
        if has_emb:
            emb_parts.append(_encode_embedding(e["embedding"], embed_mode, emb_dim))
    flags = 0
    emb_blob = b""
    if has_emb:
        flags |= FLAG_HAS_EMB | (FLAG_EMB_FP16 if embed_mode == "fp16" else FLAG_EMB_INT8)
        emb_blob = b"".join(emb_parts)
    stats = _finish_write(out_path, records, b"".join(text_parts), b"".join(meta_parts),
                          emb_blob, flags, n, emb_dim, meta_gzip, t0)
    stats.update({"embed_mode": embed_mode if has_emb else "none", "n_engrams": n})
    logger.info(f".bpack -> {out_path} ({n} engrams, {stats['total_bytes']} B = "
                f"{stats['bytes_per_engram']} B/engram, emb={stats['embed_mode']})")
    return stats


class BinaryPack:
    """mmap reader — lazy text/meta decoding, zero-copy embedding views."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        with open(self.path, "rb") as f:
            head = f.read(HEADER_SIZE)
        (magic, version, flags, n, emb_dim, _rsv,
         records_off, _records_len, text_off, text_len, meta_off, meta_len,
         emb_off, emb_len, _ts, _r2) = struct.unpack(_HEADER_FMT, head[:88])
        if magic != MAGIC:
            raise ValueError(f"not a .bpack file (magic={magic!r})")
        if version != VERSION:
            raise ValueError(f"unsupported .bpack version {version}")
        self.n = int(n)
        self.emb_dim = int(emb_dim)
        self.flags = flags
        self.has_emb = bool(flags & FLAG_HAS_EMB)
        self.emb_fp16 = bool(flags & FLAG_EMB_FP16)
        self.emb_int8 = bool(flags & FLAG_EMB_INT8)
        self.meta_gzip = bool(flags & FLAG_META_GZIP)
        self._records = np.memmap(self.path, dtype=RECORD_DTYPE, mode="r",
                                  offset=records_off, shape=(self.n,))
        self._text_mmap = np.memmap(self.path, dtype="u1", mode="r", offset=text_off, shape=(int(text_len),))
        meta_raw = np.memmap(self.path, dtype="u1", mode="r", offset=meta_off, shape=(int(meta_len),))
        meta_bytes = meta_raw.tobytes()
        self._meta_blob = zlib.decompress(meta_bytes) if self.meta_gzip else meta_bytes
        del meta_raw
        self._emb_mmap = None
        if self.has_emb:
            bytes_per = emb_dim * 2 if self.emb_fp16 else (2 + emb_dim if self.emb_int8 else emb_dim * 4)
            self._emb_mmap = np.memmap(self.path, dtype="u1", mode="r",
                                       offset=emb_off, shape=(self.n, bytes_per))

    def __len__(self):
        return self.n

    def text(self, i: int) -> str:
        r = self._records[i]
        return bytes(self._text_mmap[r["text_off"]:r["text_off"] + r["text_len"]]).decode("utf-8", "ignore")

    def embedding(self, i: int):
        if not self.has_emb:
            return None
        raw = self._emb_mmap[i]
        if self.emb_fp16:
            return np.frombuffer(raw.tobytes(), dtype="<f2").astype("float32")
        if self.emb_int8:
            scale = float(np.frombuffer(raw[:2].tobytes(), dtype="<f2")[0])
            return (np.frombuffer(raw[2:].tobytes(), dtype="int8").astype("float32") / 127.0) * scale
        return np.frombuffer(raw.tobytes(), dtype="<f4")

    def meta(self, i: int) -> dict:
        r = self._records[i]
        raw = self._meta_blob[r["meta_off"]:r["meta_off"] + r["meta_len"]]
        return json.loads(raw.decode("utf-8", "ignore") or "{}")

    def get(self, i: int) -> dict:
        """Reconstruct the full engram dict."""
        r = self._records[i]
        m = self.meta(i)
        e = {
            "id": m.pop("id", f"eng-{int(r['id']):016x}"),
            "type": TYPE_NAMES.get(int(r["type"]), "semantic"),
            "text": self.text(i),
            "importance": round(float(r["importance"]), 4),
            "strength": round(float(r["strength"]), 4),
            "r_ema": round(float(r["r_ema"]), 4),
            "access_count": int(r["access_count"]),
            "created_at": _iso(int(r["created"])),
            "last_accessed": _iso(int(r["last_accessed"])),
        }
        e.update(m)
        emb = self.embedding(i)
        if emb is not None:
            e["embedding"] = [round(float(x), 5) for x in emb]
        return e

    def iter_engrams(self):
        for i in range(self.n):
            yield self.get(i)

    def close(self):
        import gc
        self._emb_mmap = None
        del self._records, self._text_mmap
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def convert_jsonl_to_binary(src, dst, embed_mode: str = "fp16", meta_gzip: bool = False) -> dict:
    """Stream-convert a (potentially multi-GB) engram_pack.jsonl to .bpack.

    Rows with embeddings require materialization (documented cost); without
    embeddings the conversion is pure streaming.
    """
    src = pathlib.Path(src)

    def rows():
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    probe = next(rows(), None)
    if probe is None:
        raise ValueError(f"{src} is empty")
    if probe.get("embedding") is not None and embed_mode != "none":
        return write_pack_with_embeddings(list(rows()), dst, embed_mode=embed_mode, meta_gzip=meta_gzip)
    return write_pack(rows(), dst, meta_gzip=meta_gzip)


def convert_binary_to_jsonl(src, dst) -> dict:
    bp = BinaryPack(src)
    dst = pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for e in bp.iter_engrams():
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(dst)
    return {"rows": n, "out": str(dst)}
