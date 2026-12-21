import os, math, json, hashlib, pathlib, logging
from typing import List
from tqdm import tqdm

logger = logging.getLogger("rag_engine")
TARGET_DIM = 384

# local neural model aliases -> (hf model name, query prefix)
ST_ALIASES = {
    "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
}

class Embedder:
    def __init__(self, model: str = "tfidf", model_name: str = "sentence-transformers/all-MiniLM-L6-v2", openai_model: str = "text-embedding-3-small", batch_size: int = 64, cache: bool = True):
        self.model = model
        self.model_name = model_name
        self.openai_model = openai_model
        self.batch_size = batch_size
        self.cache = cache
        self._st_model = None
        self._st_query_prefix = ""
        self._tfidf = None
        self._cache_path = pathlib.Path(".emb_cache.json")
        self._cache_dict = {}
        if cache and self._cache_path.exists():
            try: self._cache_dict=json.loads(self._cache_path.read_text(encoding="utf-8"))
            except: pass
        if model in ST_ALIASES:
            alias_name, self._st_query_prefix = ST_ALIASES[model]
            self.model_name = alias_name
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer(alias_name)
                logger.info(f"Loaded ST {alias_name} (alias={model})")
            except Exception as e:
                logger.warning(f"ST failed {e}, fallback tfidf")
                self.model="tfidf"
        elif model == "sentence-transformers":
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer(model_name)
                logger.info(f"Loaded ST {model_name}")
            except Exception as e:
                logger.warning(f"ST failed {e}, fallback tfidf")
                self.model="tfidf"
        if model == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                logger.warning("OPENAI_API_KEY not set, fallback tfidf")
                self.model="tfidf"

    def _tfidf_fit(self, texts: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        n = len(texts)
        min_df = 1 if n < 10 else 2
        max_df = 1.0 if n < 10 else 0.95
        try:
            self._tfidf = TfidfVectorizer(max_features=TARGET_DIM, stop_words="english", min_df=min_df, max_df=max_df, ngram_range=(1,2))
            self._tfidf.fit(texts)
        except ValueError as e:
            # retry looser
            logger.debug(f"tfidf fit retry {e}")
            self._tfidf = TfidfVectorizer(max_features=TARGET_DIM, stop_words=None, min_df=1, max_df=1.0)
            self._tfidf.fit(texts)

    def _pad_to_dim(self, vecs: List[List[float]]) -> List[List[float]]:
        out=[]
        for v in vecs:
            if len(v) == TARGET_DIM: out.append(v)
            elif len(v) < TARGET_DIM: out.append(v + [0.0]*(TARGET_DIM - len(v)))
            else: out.append(v[:TARGET_DIM])
        return out

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(f"{self.model}:{text[:500]}".encode()).hexdigest()

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.model == "none":
            return [[0.0]*TARGET_DIM for _ in texts]
        # cache lookup
        if self.cache:
            cached=[None]*len(texts)
            to_compute=[]; idx_map=[]
            for i,t in enumerate(texts):
                k=self._cache_key(t)
                if k in self._cache_dict:
                    cached[i]=self._cache_dict[k]
                else:
                    to_compute.append(t); idx_map.append(i)
            if not to_compute:
                return cached
            computed = self._embed_uncached(to_compute)
            for idx, vec in zip(idx_map, computed):
                cached[idx]=vec
                self._cache_dict[self._cache_key(texts[idx])]=vec
            # save cache (limit 10k)
            if len(self._cache_dict)>10000:
                # trim
                keys=list(self._cache_dict.keys())[:5000]
                for k in keys: self._cache_dict.pop(k, None)
            try: self._cache_path.write_text(json.dumps(self._cache_dict), encoding="utf-8")
            except: pass
            return cached
        else:
            return self._embed_uncached(texts)

    def _embed_uncached(self, texts: List[str]) -> List[List[float]]:
        if self._st_model and (self.model in ST_ALIASES or self.model == "sentence-transformers"):
            vecs=[]
            for i in tqdm(range(0,len(texts), self.batch_size), desc="Embedding ST"):
                batch=texts[i:i+self.batch_size]
                v = self._st_model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
                vecs.extend([x.tolist() if hasattr(x, "tolist") else [float(t) for t in x] for x in v])
            return vecs
        if self.model == "openai":
            try:
                from openai import OpenAI
                client = OpenAI()
                out=[]
                for i in tqdm(range(0,len(texts), self.batch_size), desc="Embedding OpenAI"):
                    batch=texts[i:i+self.batch_size]
                    resp = client.embeddings.create(model=self.openai_model, input=batch)
                    out.extend([d.embedding for d in resp.data])
                return out
            except Exception as e:
                logger.warning(f"OpenAI failed {e}, fallback tfidf")
                self.model="tfidf"
        # tfidf
        if self._tfidf is None:
            try:
                self._tfidf_fit(texts)
            except ImportError:
                return [self._hash_embed(t) for t in texts]
            except Exception as e:
                logger.warning(f"tfidf fit failed {e}, hash fallback")
                return [self._hash_embed(t) for t in texts]
        try:
            import numpy as np
            vecs=[]
            for i in tqdm(range(0,len(texts), self.batch_size), desc="Embedding TFIDF"):
                batch=texts[i:i+self.batch_size]
                m = self._tfidf.transform(batch).toarray()
                norms = np.linalg.norm(m, axis=1, keepdims=True); norms[norms==0]=1
                m = m / norms
                vecs.extend(m.tolist())
            return self._pad_to_dim(vecs)
        except Exception as e:
            logger.warning(f"tfidf transform failed {e}")
            return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str, dim: int = TARGET_DIM) -> List[float]:
        vec=[0.0]*dim
        for w in text.lower().split():
            h=int(hashlib.md5(w.encode()).hexdigest(),16)
            idx=h % dim
            vec[idx]+=1.0
        n=math.sqrt(sum(x*x for x in vec)) or 1
        return [x/n for x in vec]

    def embed_query(self, texts: List[str] | str) -> List[List[float]]:
        """Query-side embedding — applies the model's retrieval prefix (BGE etc.).

        Use this for queries when the corpus was embedded with `bge`/`minilm`;
        document passages stay unprefixed.
        """
        if isinstance(texts, str):
            texts = [texts]
        if self.model in ST_ALIASES and self._st_query_prefix:
            texts = [self._st_query_prefix + t for t in texts]
        return self.embed(texts)
