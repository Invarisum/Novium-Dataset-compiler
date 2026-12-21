"""Embedder alias routing (bge/minilm) — mocked ST so no torch needed."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rag_engine.embeddings.embedder import Embedder, ST_ALIASES, TARGET_DIM

class _FakeST:
    def __init__(self, name):
        self.name = name
        self.calls = []
    def encode(self, batch, show_progress_bar=False, normalize_embeddings=True):
        self.calls.append(list(batch))
        return [[1.0 / (i + 1)] * 4 for i in range(len(batch))]

def test_alias_uses_correct_model_and_query_prefix():
    fake = _FakeST("unused")
    real_ST = None
    import types
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = lambda name: (setattr(fake, "name", name), fake)[1]
    sys.modules["sentence_transformers"] = mod
    try:
        for alias, (expected_name, prefix) in ST_ALIASES.items():
            e = Embedder(model=alias, cache=False)
            assert e.model == alias, "alias preserved for cache keys"
            assert e.model_name == expected_name, f"{alias} -> {expected_name}"
            assert e._st_model is fake
            # document embed: no prefix
            e.embed(["some passage"])
            assert fake.calls[-1] == ["some passage"], f"{alias}: doc embed unprefixed"
            # query embed: prefix applied for bge only
            e.embed_query("what is rag?")
            if prefix:
                assert fake.calls[-1] == [prefix + "what is rag?"], f"{alias}: query prefix"
            else:
                assert fake.calls[-1] == ["what is rag?"]
        # validation accepts aliases
        from rag_engine.config import PipelineConfig
        cfg = PipelineConfig(embedding_model="bge").validate()
        assert cfg.embedding_model == "bge"
        print("alias routing ok:", ", ".join(f"{a}->{n}" for a, (n, _) in ST_ALIASES.items()))
    finally:
        sys.modules.pop("sentence_transformers", None)

def test_fallback_when_st_missing():
    import builtins
    real_import = builtins.__import__
    def blocked(name, *a, **kw):
        if name == "sentence_transformers":
            raise ImportError("blocked")
        return real_import(name, *a, **kw)
    builtins.__import__ = blocked
    try:
        e = Embedder(model="bge", cache=False)
        assert e.model == "tfidf", "falls back to tfidf when ST unavailable"
        vecs = e.embed(["hello world"])
        assert len(vecs) == 1 and len(vecs[0]) == TARGET_DIM
        print("fallback ok: bge -> tfidf, dim", len(vecs[0]))
    finally:
        builtins.__import__ = real_import

if __name__ == "__main__":
    test_alias_uses_correct_model_and_query_prefix()
    test_fallback_when_st_missing()
    print("EMBEDDER ALIAS TESTS PASS")
