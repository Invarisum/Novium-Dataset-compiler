"""Binary engram pack (.bpack) tests — round-trip fidelity, size win, mmap, scale."""
import json, sys, pathlib, tempfile, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.retriever import EngramRetriever
from rag_engine.engram.binary_pack import (write_pack, write_pack_with_embeddings, BinaryPack,
                                           convert_jsonl_to_binary, convert_binary_to_jsonl,
                                           MAGIC, HEADER_SIZE)

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Quantum computing uses qubits in superposition for exponential speedups over classical machines.", idx=0),
    mk("c2", "Quantum entanglement links qubits across distance instantly and securely.", idx=1),
    mk("c3", "Neural networks train with gradient descent minimizing the loss over many epochs.", idx=2),
    mk("c4", "Gradient descent optimizes network weights via backpropagation step by step.", idx=3),
    mk("c5", "The Novium Runtime ships with a Universal Package Manager and SDK tools for developers.", idx=4),
]

def build_jsonl(td: pathlib.Path, with_emb: bool = True):
    from rag_engine.embeddings.embedder import Embedder
    embs = Embedder(model="tfidf", cache=False).embed([c.text for c in DOCS]) if with_emb else None
    compile_engram(DOCS, embs, td, consolidate=False)
    return td / "engram_pack.jsonl"

def rows_of(p):
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def test_roundtrip_fp16_full_fidelity():
    with tempfile.TemporaryDirectory() as td:
        src = build_jsonl(pathlib.Path(td), with_emb=True)
        orig = rows_of(src)
        st = convert_jsonl_to_binary(src, pathlib.Path(td) / "pack.bpack", embed_mode="fp16")
        with BinaryPack(st["path"]) as bp:
            assert len(bp) == len(orig)
            assert st["bytes_per_engram"] < 2600, f"fp16 pack should be <2.6KB/engram, got {st['bytes_per_engram']}"
            for i, o in enumerate(orig):
                r = bp.get(i)
                assert r["id"] == o["id"], f"id mismatch: {r['id']} vs {o['id']}"
                assert r["type"] == o["type"]
                assert abs(r["importance"] - o["importance"]) < 0.01
                assert abs(r["strength"] - o["strength"]) < 0.01
                assert r["text"] == o["text"], "text must be byte-exact"
                assert r["keywords"] == o.get("keywords", [])
                assert r["entities"] == o.get("entities", [])
                assert r["sources"] == o.get("sources", [])
                assert r["access_count"] == o.get("access_count", 0)
                # fp16 embedding within tolerance
                if o.get("embedding"):
                    r_emb = np.asarray(r["embedding"])
                    o_emb = np.asarray(o["embedding"])
                    assert np.allclose(r_emb, o_emb, atol=0.01), f"embedding drift at {i}"
        print(f"roundtrip fp16 ok: {st['bytes_per_engram']} B/engram (jsonl was "
              f"{src.stat().st_size // len(orig)} B/engram)")

def test_int8_and_none_modes():
    with tempfile.TemporaryDirectory() as td:
        src = build_jsonl(pathlib.Path(td), with_emb=True)
        orig = rows_of(src)
        st8 = convert_jsonl_to_binary(src, pathlib.Path(td) / "i8.bpack", embed_mode="int8")
        stn = convert_jsonl_to_binary(src, pathlib.Path(td) / "none.bpack", embed_mode="none")
        assert st8["bytes_per_engram"] < st8 and False if False else st8["bytes_per_engram"] < 1900
        assert stn["embed_mode"] == "none" and stn["emb_bytes"] == 0
        with BinaryPack(st8["path"]) as bp:
            r_emb = np.asarray(bp.get(0)["embedding"])
            o_emb = np.asarray(orig[0]["embedding"])
            # int8 quantization: cosine similarity must stay high
            cos = float(r_emb @ o_emb / (np.linalg.norm(r_emb) * np.linalg.norm(o_emb) + 1e-9))
            assert cos > 0.99, f"int8 quantization too lossy: cos={cos}"
        print(f"modes ok: int8={st8['bytes_per_engram']} B/eng (cos={cos:.4f}), none={stn['bytes_per_engram']} B/eng")

def test_nonstandard_id_fallback():
    with tempfile.TemporaryDirectory() as td:
        engrams = [{"id": "weird-custom-id-42", "type": "semantic", "text": "some memory text about things.",
                    "importance": 0.7, "keywords": ["x"], "sources": [], "created_at": "2026-12-22T00:00:00Z"}]
        st = write_pack(engrams, pathlib.Path(td) / "w.bpack")
        with BinaryPack(st["path"]) as bp:
            r = bp.get(0)
            assert r["id"] == "weird-custom-id-42", "non-standard id must round-trip via meta JSON"
        print("id fallback ok")

def test_retriever_loads_binary_pack():
    with tempfile.TemporaryDirectory() as td:
        src = build_jsonl(pathlib.Path(td), with_emb=True)
        st = convert_jsonl_to_binary(src, pathlib.Path(td) / "pack.bpack", embed_mode="fp16")
        jsonl_ret = EngramRetriever(src)
        bin_ret = EngramRetriever(st["path"])
        h_jsonl = jsonl_ret.recall("quantum qubits superposition", k=1)
        h_bin = bin_ret.recall("quantum qubits superposition", k=1)
        assert h_bin and h_jsonl
        assert h_bin[0]["engram"]["id"] == h_jsonl[0]["engram"]["id"], "same top memory from both formats"
        assert h_bin[0]["engram"]["text"] == h_jsonl[0]["engram"]["text"]
        print(f"retriever ok: binary pack recall matches jsonl (top={h_bin[0]['engram']['id']})")

def test_size_win_over_jsonl():
    with tempfile.TemporaryDirectory() as td:
        src = build_jsonl(pathlib.Path(td), with_emb=True)
        orig = rows_of(src)
        jsonl_bpe = src.stat().st_size / len(orig)
        st = convert_jsonl_to_binary(src, pathlib.Path(td) / "pack.bpack", embed_mode="fp16")
        ratio = jsonl_bpe / st["bytes_per_engram"]
        assert ratio >= 1.5, f"binary should be >=1.5x smaller than jsonl, got {ratio:.2f}x"
        # without embeddings (kNN store owns vectors) even smaller
        stn = convert_jsonl_to_binary(src, pathlib.Path(td) / "pack_none.bpack", embed_mode="none")
        assert stn["bytes_per_engram"] < 1200, f"no-emb pack should be <1.2KB, got {stn['bytes_per_engram']}"
        print(f"size ok: jsonl={jsonl_bpe:.0f}B -> binary={st['bytes_per_engram']}B ({ratio:.2f}x), "
              f"no-emb={stn['bytes_per_engram']}B")

def test_streaming_scale_1gb_projection():
    """50k synthetic engrams -> measure B/engram -> project 1 GB capacity."""
    words = ["quantum", "gradient", "network", "runtime", "memory", "engram", "vector",
             "qubits", "training", "package", "manager", "sdk", "loss", "epochs", "decay"]
    with tempfile.TemporaryDirectory() as td:
        def gen(n):
            for i in range(n):
                text = f"Memory trace {i}: " + " ".join(words[(i + j) % len(words)] for j in range(120))
                yield {"id": f"eng-{i:016x}", "type": "semantic", "text": text,
                       "keywords": words[i % 5:(i % 5) + 4], "entities": [],
                       "sources": [{"source": f"f{i % 100}.md", "title": f"f{i % 100}", "chunk_id": f"c{i}", "doc_type": "text", "chunk_index": i}],
                       "associations": [], "importance": 0.5, "strength": 0.5,
                       "created_at": "2026-12-22T00:00:00Z"}
        n = 50_000
        t0 = time.perf_counter()
        st = write_pack(gen(n), pathlib.Path(td) / "big.bpack")
        dt = time.perf_counter() - t0
        assert st["n_engrams"] == n
        capacity = int(1024**3 / st["bytes_per_engram"])
        assert st["bytes_per_engram"] < 1300, f"streaming pack should be <1.3KB/engram, got {st['bytes_per_engram']}"
        assert capacity >= 800_000, f"1GB should hold >=800k engrams, got {capacity}"
        # spot-check random access deep in the file
        with BinaryPack(st["path"]) as bp:
            mid = bp.get(n // 2)
            assert mid["text"].startswith(f"Memory trace {n // 2}:")
            assert mid["keywords"][0].startswith(tuple(words))
        print(f"scale ok: {n} engrams in {st['total_bytes']/1e6:.1f} MB ({st['bytes_per_engram']} B/eng, "
              f"{dt:.1f}s write) -> 1 GB holds ~{capacity:,} engrams")

def test_meta_gzip_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        src = build_jsonl(pathlib.Path(td), with_emb=False)
        st_gz = convert_jsonl_to_binary(src, pathlib.Path(td) / "gz.bpack", embed_mode="none", meta_gzip=True)
        st_raw = convert_jsonl_to_binary(src, pathlib.Path(td) / "raw.bpack", embed_mode="none", meta_gzip=False)
        assert st_gz["meta_bytes"] <= st_raw["meta_bytes"]
        with BinaryPack(st_gz["path"]) as bp:
            r = bp.get(0)
            assert r["keywords"], "gzip meta must decode"
        print(f"gzip ok: meta {st_raw['meta_bytes']} -> {st_gz['meta_bytes']} bytes")

def test_bad_magic_rejected():
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "fake.bpack"
        p.write_bytes(b"NOPE" + b"\x00" * 200)
        try:
            BinaryPack(p)
            assert False, "must reject non-bpack"
        except ValueError as e:
            assert "magic" in str(e)
        print("magic check ok")

if __name__ == "__main__":
    test_roundtrip_fp16_full_fidelity()
    test_int8_and_none_modes()
    test_nonstandard_id_fallback()
    test_retriever_loads_binary_pack()
    test_size_win_over_jsonl()
    test_streaming_scale_1gb_projection()
    test_meta_gzip_roundtrip()
    test_bad_magic_rejected()
    print("ALL BINARY PACK TESTS PASS")
