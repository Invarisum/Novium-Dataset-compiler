"""P-GGUF — .nengram shard container tests."""
import json, sys, pathlib, tempfile, gc
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.chunking.chunker import Chunk
from rag_engine.engram.compiler import compile_engram
from rag_engine.engram.shard import build_shard, read_shard, export_cvec_from_shard, fingerprint_dict, SHARD_SCHEMA

def mk(cid, text, idx=0):
    return Chunk(id=cid, text=text, source=f"{cid}.md", doc_type="text", title=f"{cid}.md",
                 chunk_index=idx, metadata={"ingested_at": "2026-12-21T00:00:00Z"})

DOCS = [
    mk("c1", "Neural networks train with gradient descent minimizing loss."),
    mk("c2", "Quantum computing uses qubits in superposition."),
    mk("c3", "The Novium Runtime ships with a Universal Package Manager."),
]

def build(td: pathlib.Path):
    compile_engram(DOCS, None, td, consolidate=False)
    return td / "engram_pack.jsonl", td / "brain.json"

def test_shard_roundtrip_no_text():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        fp = fingerprint_dict(model_family="qwen2.5", n_embd=1536, n_layer=28,
                              capture_layers=[14, 15, 16], tokenizer_hash="tok-bpe-a1")
        knn = [{"path": "knn/domains.qk", "pq": "PQ16", "n_keys": 3, "layer": 15}]
        stats = build_shard(pack, pathlib.Path(td) / "domain.nengram.gguf", brain_path=brain,
                            fingerprint=fp, knn_refs=knn, include_text=False)
        assert stats["n_engrams"] == 3 and stats["bytes"] > 0
        s = read_shard(stats["shard"])
        assert s["meta"]["schema"] == SHARD_SCHEMA
        assert s["meta"]["n_engrams"] == 3
        assert s["fingerprint"]["model_family"] == "qwen2.5"
        assert s["fingerprint"]["capture_layers"] == [14, 15, 16]
        assert s["knn_refs"] == knn
        assert len(s["engrams"]) == 3
        e0 = s["engrams"][0]
        for key in ("id", "type", "importance", "strength", "sources", "associations"):
            assert key in e0, f"compact record missing {key}"
        assert "text" not in e0, "text excluded in compact mode"
        assert s["meta"]["rl_state"]["total_accesses"] == 0
        gc.collect()
        print(f"roundtrip ok: {stats['bytes']} bytes, rl={s['meta']['rl_state']}")

def test_shard_with_text_and_cvec_extraction():
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        cvecs = {"quantum": np.random.default_rng(1).standard_normal((4, 32)).astype("float32"),
                 "gradient": np.random.default_rng(2).standard_normal((4, 32)).astype("float32")}
        stats = build_shard(pack, pathlib.Path(td) / "full.nengram.gguf", brain_path=brain,
                            cortex_vectors=cvecs, include_text=True,
                            fingerprint=fingerprint_dict(model_family="llama3.2", n_embd=32, n_layer=4))
        s = read_shard(stats["shard"])
        assert "text" in s["engrams"][0]
        assert set(s["cvec"]) == {"quantum", "gradient"}
        assert s["cvec"]["quantum"].shape == (4, 32)
        # extraction -> llama.cpp-native control-vector GGUFs
        outs = export_cvec_from_shard(stats["shard"], pathlib.Path(td) / "cvecs")
        assert len(outs) == 2 and all(pathlib.Path(p).exists() for p in outs)
        import gguf

        def peek(path):
            r = gguf.GGUFReader(str(path))
            dt = [t for t in r.tensors if "direction." in t.name]
            res = (len(dt), int(dt[0].shape[-1]))
            del r, dt
            gc.collect()
            return res

        n, dim = peek(outs[0])
        assert n == 4 and dim == 32, f"cvec extraction: {n} directions, dim {dim}"
        gc.collect()
        print(f"shard+cvec ok: concepts={sorted(s['cvec'])}, extracted={len(outs)}")

def test_shard_size_is_ssd_friendly():
    """Metadata-only shard for 3 engrams must be tiny; scale sanity for 1k records."""
    with tempfile.TemporaryDirectory() as td:
        pack, brain = build(pathlib.Path(td))
        stats = build_shard(pack, pathlib.Path(td) / "s.nengram.gguf")
        assert stats["bytes"] < 64 * 1024, f"tiny shard too big: {stats['bytes']} bytes"
        # 1k synthetic engrams -> still small without text
        big = [{"id": f"eng-{i:04d}", "type": "semantic", "importance": 0.5, "strength": 0.5,
                "r_ema": 0.1, "access_count": 0, "tags": ["text"],
                "sources": [{"source": f"f{i}.md", "title": f"f{i}", "chunk_id": f"c{i}", "doc_type": "text", "chunk_index": 0, "at": "2026-12"}],
                "associations": [], "text": "word " * 120} for i in range(1000)]
        import json as _j
        fake_pack = pathlib.Path(td) / "big.jsonl"
        fake_pack.write_text("\n".join(_j.dumps(e) for e in big), encoding="utf-8")
        st2 = build_shard(fake_pack, pathlib.Path(td) / "big.nengram.gguf", include_text=False)
        assert st2["bytes"] < 1024 * 1024, f"1k-engram metadata shard should be <1MB, got {st2['bytes']}"
        print(f"size ok: 3 engrams={stats['bytes']}B, 1k engrams={st2['bytes']}B")

if __name__ == "__main__":
    test_shard_roundtrip_no_text()
    test_shard_with_text_and_cvec_extraction()
    test_shard_size_is_ssd_friendly()
    print("ALL SHARD TESTS PASS")
