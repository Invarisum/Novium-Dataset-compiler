"""Simple search over built RAG dataset (no vector DB needed)"""
import json, pathlib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

db = pathlib.Path("output/rag_dataset.jsonl")
chunks = [json.loads(l) for l in db.read_text(encoding="utf-8").splitlines()]
texts = [c["text"] for c in chunks]
vec = TfidfVectorizer(stop_words="english").fit(texts)
M = vec.transform(texts)

def search(q, k=3):
    qv = vec.transform([q])
    sims = cosine_similarity(qv, M)[0]
    idx = sims.argsort()[::-1][:k]
    for i in idx:
        c = chunks[int(i)]
        print(f"\n[{sims[i]:.3f}] {c['title']} ({c['doc_type']}) :: {c['source']}")
        print(c["text"][:500])

if __name__ == "__main__":
    while True:
        q = input("\nQuery (or 'exit'): ").strip()
        if q.lower() in ("exit","quit",""): break
        search(q)
